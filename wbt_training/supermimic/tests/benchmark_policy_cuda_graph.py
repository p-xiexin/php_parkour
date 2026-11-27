"""真实 Isaac 输入上的 CUDA Graph 实验；仅替换本进程的测试入口。"""
import json
import statistics
import time
from pathlib import Path

import hydra
import torch

from wbt_training.supermimic import train as training
from wbt_training.supermimic.utils.rng import restore_rng, rng_state
from wbt_training.supermimic.training.trainer import Trainer
from wbt_training.supermimic.tests import policy_update_reference as reference


def policy_batches(trainer):
    """与 Trainer.train_step 相同的真实回放、goal_frame 和标签有效性。"""
    n_ref = int(trainer.cfg.train.policy_batch * trainer.cfg.env.task.reference_fraction)
    batches = (trainer.sample_policy( n_ref, 0),
               trainer.sample_policy( trainer.cfg.train.policy_batch-n_ref, 1))
    allowed = ((trainer.replay.fields['branch'] == 1)
               & trainer.replay.fields['observation_valid'])
    examples = trainer.replay.sample_starts(trainer.cfg.train.alignment_batch, allowed,
        device=trainer.device, history_length=trainer.actor.history_length,
        fields=('state', 'command', 'depth', 'goal_frame', 'env_origin', 'com_offsets',
                'command_from_reference', 'reference_active'))
    examples['goal'], examples['reference_valid'] = trainer.task.alignment_targets(examples, trainer.policy_observations)
    return batches, examples


def learning_tensors(trainer):
    tensors = {}
    for name, module in (('actor', trainer.actor), ('critic', trainer.critic), ('world', trainer.model)):
        tensors.update({f'{name}/{key}': value for key, value in module.state_dict().items()})
    for group_name in ('actor_optimizers', 'critic_optimizers'):
        for i, group in enumerate(getattr(trainer, group_name)):
            for j, optimizer in enumerate(group):
                for k, state in enumerate(optimizer.state.values()):
                    for name, value in state.items():
                        if torch.is_tensor(value):
                            tensors[f'{group_name}/{i}/{j}/{k}/{name}'] = value
    return tensors


def restore_tensors(tensors, values):
    with torch.no_grad():
        for name, value in tensors.items():
            value.copy_(values[name])


def state_errors(tensors, expected):
    errors = {}
    for name, value in tensors.items():
        actual, target = value.detach().cpu().double(), expected[name].double()
        delta = actual-target
        errors[name] = dict(max_abs=float(delta.abs().max()),
            relative_l2=float(delta.norm()/target.norm().clamp_min(1e-12)))
    return errors


def measure(function, batches, examples, repeats):
    seconds, metrics = [], []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = function(batches, examples)
        # 包含正式路径的标量回读；没有在子阶段强制同步。
        metrics.append({key: float(value) for key, value in result.items()})
        torch.cuda.synchronize()
        seconds.append(time.perf_counter()-start)
    ordered = sorted(seconds)
    return dict(seconds=seconds, mean_seconds=statistics.mean(seconds),
                median_seconds=statistics.median(seconds),
                p90_seconds=ordered[min(len(ordered)-1, int(.9*len(ordered)))],
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                metrics=metrics)


def benchmark(trainer):
    output = trainer.output.parent / 'cuda-graph-benchmark.json'
    report = dict(scope='Policy updates on real Isaac replay; collection and WM updates excluded',
                  completed=False, stage='initializing', batch=int(trainer.cfg.train.policy_batch),
                  horizon=int(trainer.rollout.horizon), microbatch=int(trainer.cfg.learner.microbatch),
                  noise='PHP observation noise remains enabled')

    def save(stage, **values):
        report.update(stage=stage, **values)
        output.write_text(json.dumps(report, indent=2)+'\n')
        print('CUDA_GRAPH_BENCHMARK', stage, flush=True)

    with trainer.logger:
        trainer.collect(trainer.cfg.train.prefill_steps)
        batches, examples = policy_batches(trainer)
        save('real_inputs_ready', valid_fraction=float(examples['reference_valid'].float().mean()))
        graph = trainer.learner.captured
        graph.stream.wait_stream(torch.cuda.current_stream())
        # 首次前向/反向也使用捕获流，避免默认流残留的 autograd 依赖。
        with torch.cuda.stream(graph.stream):
            for _ in range(3):
                reference.update(trainer.learner, batches, examples)
            torch.cuda.synchronize()
            tensors = learning_tensors(trainer)
            initial = {name: value.detach().cpu().clone() for name, value in tensors.items()}
            random_state = rng_state()
            repeats = int(trainer.cfg.get('benchmark', {}).get('repeats', 12))
            save('baseline')
            report['baseline'] = measure(lambda batches, examples: reference.update(trainer.learner, batches, examples),
                                         batches, examples, repeats)
            expected = {name: value.detach().cpu().clone() for name, value in tensors.items()}
            restore_tensors(tensors, initial)
            restore_rng(random_state)
            # 单独测仅移出标量同步的版本，区分它与 CUDA Graph replay 的收益。
            use_alignment = bool(examples['reference_valid'].any())
            save('graph_safe_uncaptured')
            report['graph_safe_uncaptured'] = measure(
                lambda batches, examples: trainer.learner._update(batches, examples,
                    use_alignment=use_alignment), batches, examples, repeats)
            report['uncaptured_state_errors'] = state_errors(tensors, expected)
            restore_tensors(tensors, initial)
            restore_rng(random_state)
            save('preparing_capture')
            start = time.perf_counter()
            graph.prepare(batches, examples, use_alignment=bool(examples['reference_valid'].any()))
            torch.cuda.synchronize()
            report['capture_seconds'] = time.perf_counter()-start
            # 准备阶段不能暗中多执行参数更新。
            for name, value in learning_tensors(trainer).items():
                torch.testing.assert_close(value.detach().cpu(), initial[name], rtol=0., atol=0.)
            save('replay')
            report['captured'] = measure(trainer.learner.update, batches, examples, repeats)
            report['speedup'] = report['baseline']['mean_seconds']/report['captured']['mean_seconds']
            report['state_errors'] = state_errors(learning_tensors(trainer), expected)
            report['all_finite'] = all(torch.isfinite(value).all().item()
                                      for value in learning_tensors(trainer).values())
            # 随机数、参数和优化器等价性由独立测试给出；实际规模保留逐张量误差供核对。
            save('complete', completed=True)


@hydra.main(version_base='1.3', config_path=str(Path(__file__).resolve().parents[1]/'configs'),
            config_name='train')
def main(config):
    Trainer.train = benchmark
    training.main.__wrapped__(config)


if __name__ == '__main__':
    main()
