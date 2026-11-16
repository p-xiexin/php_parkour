"""解析终止概率与连续想象轨迹。"""

from types import SimpleNamespace

import torch

from wbt_training.supermimic.imagination import ImaginedRollout, TensorTask
from wbt_training.supermimic.learner import imagined_objective


def rollout_fixture(done):
    horizon, size = done.shape
    actor = torch.nn.Linear(1, 1, bias=False, dtype=done.dtype)
    with torch.no_grad():
        actor.weight.fill_(.2)
    task = SimpleNamespace(
        kinematics=lambda state, com: (state[:, None], 2 * state[:, None]),
        reference_sequence=lambda frames, origins, length: {
            "step": torch.arange(length + 1)[:, None].expand(-1, size)
        },
    )
    rollout = ImaginedRollout(actor, torch.nn.Identity(), task, horizon)
    state = torch.arange(1, size + 1, dtype=done.dtype)[:, None].requires_grad_()
    batch = {
        "state": state,
        "previous_action": torch.full_like(state, .1),
        "default_dof_pos": torch.zeros_like(state),
        "context": torch.zeros_like(state),
        "com_offsets": torch.zeros(size, 1, 3, dtype=done.dtype),
        "frame": torch.zeros(size, dtype=torch.long),
        "origins": torch.zeros(size, 3, dtype=done.dtype),
        "relative_target_pos": torch.zeros(size, 1, 3, dtype=done.dtype),
        "relative_target_quat": torch.zeros(size, 1, 4, dtype=done.dtype),
    }

    def step(state, previous, default, context, com, reference, relative, bodies):
        index = int(reference["step"][0])
        action = actor(state) + .1 * previous
        following = state + action
        body_state = task.kinematics(following, com)
        return following, action, body_state, state.detach(), following[:, 0], done[index]

    rollout.imagine_step = step
    rollout.terminal_critic_inputs = (
        lambda state, previous, default, reference, com, bodies: state + previous
    )
    return rollout, batch


def test_analytic_termination_preserves_all_php_thresholds_and_compiles():
    task = object.__new__(TensorTask)
    task.termination_thresholds = (.5, .8, .4)
    thresholds = torch.tensor(task.termination_thresholds, dtype=torch.float64)
    normalized = torch.tensor([
        [0., 0., 0.], [1., .2, .3], [.2, 1., .3], [.2, .3, 1.],
        [1.05, .3, .4], [.2, 1.10, .3], [.2, .3, 1.15],
    ], dtype=torch.float64)
    errors = (normalized * thresholds).requires_grad_()
    expected = torch.sigmoid((normalized.amax(-1) - 1.) / .05)
    actual = task.termination_probability(errors)
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)
    torch.testing.assert_close(actual[1:4], torch.full((3,), .5, dtype=torch.float64))
    gradient, = torch.autograd.grad(actual.sum(), errors)
    expected_gradient = torch.zeros_like(errors)
    # 唯一最大的归一化误差控制终止概率；三个 PHP 终止条件均保留梯度。
    for row in range(1, len(errors)):
        col = int(normalized[row].argmax())
        expected_gradient[row, col] = expected[row] * (1 - expected[row]) / (.05 * thresholds[col])
    torch.testing.assert_close(gradient[1:], expected_gradient[1:], rtol=1e-13, atol=1e-13)
    compiled = torch.compile(TensorTask.termination_probability, fullgraph=True, backend="aot_eager")
    compiled_value = compiled(task, errors)
    compiled_gradient, = torch.autograd.grad(compiled_value.sum(), errors)
    torch.testing.assert_close(compiled_value, actual, rtol=0, atol=0)
    torch.testing.assert_close(compiled_gradient, gradient, rtol=0, atol=0)


def test_rollout_continues_without_hard_reset_or_reward_mask_after_failure():
    done = torch.tensor([[1., 1. - 2. ** -23], [0., 0.], [0., 0.]])
    rollout, batch = rollout_fixture(done)
    observations, rewards, probabilities = rollout.imagine(batch)
    rewards = torch.stack(rewards)
    observations = torch.stack(observations)
    torch.testing.assert_close(torch.stack(probabilities), done, rtol=0, atol=0)
    assert rewards.gt(0).all()
    assert observations.gt(0).all()
    assert observations[1:, 0].gt(observations[0, 0]).all()
    # Actor仍只累计失败当步；继续展开供critic拟合的尾段不进入其回报。
    objective = imagined_objective.__wrapped__(rewards, done, observations[-1, :, 0], .99)
    torch.testing.assert_close(objective[0], rewards[0, 0])


def test_rollout_preserves_bptt_and_soft_done_gradients():
    done = torch.full((4, 2), .25, dtype=torch.float64, requires_grad=True)
    rollout, batch = rollout_fixture(done)
    actual = rollout.imagine(batch)
    state, previous = batch["state"], batch["previous_action"]
    bodies = rollout.task.kinematics(state, batch["com_offsets"])
    reference = rollout.task.reference_sequence(batch["frame"], batch["origins"], 4)
    relative = batch["relative_target_pos"], batch["relative_target_quat"]
    obs_seq, rewards, probabilities = [], [], []
    for step in range(4):
        ref = {name: value[step] for name, value in reference.items()}
        state, previous, bodies, obs, reward, probability = rollout.imagine_step(
            state, previous, batch["default_dof_pos"], batch["context"],
            batch["com_offsets"], ref, relative, bodies,
        )
        relative = None
        obs_seq.append(obs)
        rewards.append(reward)
        probabilities.append(probability)
    obs_seq.append(state + previous)
    expected = obs_seq, rewards, probabilities
    for a, b in zip(actual, expected):
        torch.testing.assert_close(torch.stack(a), torch.stack(b), rtol=0, atol=0)

    def objective(trajectory):
        observations, rewards, probabilities = trajectory
        return imagined_objective.__wrapped__(
            torch.stack(rewards), torch.stack(probabilities), observations[-1][:, 0], .99
        ).sum()

    inputs = batch["state"], rollout.actor.weight, done
    actual_grad = torch.autograd.grad(objective(actual), inputs)
    expected_grad = torch.autograd.grad(objective(expected), inputs)
    for a, b in zip(actual_grad, expected_grad):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert actual_grad[-1].abs().min() > 0
