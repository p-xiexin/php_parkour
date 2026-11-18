# PHP SuperMimic

SuperMimic training for the PHP IsaacSim tasks. Velocity prediction, empirical
input normalization, smooth termination and value bounds follow
`HybridRobotics/supermimic@abc124c1bd5976341034668af3d12c087f2f1f55`.
PHP observations, rewards, terrain inputs and state-regression scales are retained.
Source attribution and license texts are in [NOTICE](NOTICE).

## Layout

| Module | Responsibility |
| --- | --- |
| `trainer.py` | Module construction, training loop, single-step updates and saving |
| `schedule.py` | Collection frequency and learning-rate schedule |
| `wm_loss.py` | World-model sequence loss and validation |
| `train.py` | Hydra entry point and Isaac lifecycle |
| `learner.py` | Policy/value losses, gradient updates and value normalization |
| `world_model.py` | Velocity prediction, empirical input normalization and integration |
| `imagination.py` | TensorTask feedback and ImaginedRollout trajectory expansion |
| `environment.py` | PHP environment preset, real transitions and physical parameters |
| `reset_sampler.py` | Return-based reset sampling and curriculum statistics |
| `geometry.py` | Rotation math, level-batched FK, local heightmaps and ray queries |
| `data.py` | URDF tensors, paired motion/terrain preparation and temporary PHP inputs |
| `replay.py` | Replay storage, window/start sampling and boundary masks |
| `checkpoint.py` | Save, restore and teacher export |
| `logger.py` | Per-iteration local metrics, console progress and W&B curves |
| `timer.py` | Optional training-stage timing |

Formal training always compiles: learner calculations use `torch.compile`
decorators, and `WorldModelLoss` compiles its sequence loss. Numerical tests
use `.__wrapped__` for eager baselines; there is no training compile switch.

`configs/teachers.yaml` supplies defaults; each run's `recipe.json` records the
resolved configuration, model configuration and resume/transfer sources.
`tools/` contains only the teacher launcher and visualization:

- `train_teachers.py`: teacher order and world-model transfer.
- `viewer.py`: PPO/SuperMimic switching, predicted poses and reference poses.
- `mujoco.py`: the viewer's MuJoCo control, terrain and PHP observation adapter.

Numerical, gradient, checkpoint and teacher-loading checks live in `tests/`.
Training uses Hydra 1.3 (`hydra-core`), with `key=value` overrides and no working-directory change.
For example, `rollout.horizon=64` changes the imagined horizon;
`learner.gamma=0.99` sets the discount. `bash wbt_training/supermimic/run.sh train_teachers` trains all five teachers
in order using the same resolved configuration. The viewer uses the CLI shown below.
Training does not import these tools or the upstream test sources.

`environment.py` receives resolved settings rather than reading YAML. Training
and visualization reconstruct the same motion/box layout from the original dataset.
Robot descriptions come from PHP's robot configuration. PHP's file-based loaders
use temporary NPZ/OBJ inputs, cleaned up after use (at process exit for training).
No robot, terrain, scanner or motion assets are archived in the training directory.
Visualization uses the dataset reference and layout settings in the saved experiment
configuration; original datasets
must remain available. Existing training bundles are retained unchanged.
FK, terrain and checkpoint checks are tests, not training or viewer startup steps.

Replay collection stores eight dynamic inputs: state, previous action, reference
frame, episode ID/step, relative reference position/orientation, and observation
freshness. Origins, default joint positions, physical context and COM offsets are
copied once per environment; clip and terrain IDs are looked up by reference frame.
Actual PD targets, next states, termination/timeout and state-validity labels are
stored with the transition. Actor/critic observations remain available in the in-memory replay.
The replay schema is current-only: old replay and environment snapshots are not
migrated. Retained model weights and training artifacts are left untouched.

The reward callback captures the real next state and termination/timeout labels
before PHP resets the robot or applies a push. Every captured transition,
including failures, timeouts and motion ends, supervises physical state prediction. Termination is calculated analytically
from PHP tracking thresholds; it has no learned head or BCE. A reset or push breaks continuity into the next
transition; it does not discard the preceding physical target. Applied PD
targets are read from the controller after `env.step()`. Loss normalization
remains per valid transition.
Validation reports state errors over valid rollout steps with sample counts.


Real simulation uses PHP's environment directly. `TensorTask` in `imagination.py` computes imagined
observations, rewards and tracking errors directly from tensors, reusing PHP's
rotation math and configured scales, weights and noise. It reads reference arrays
without constructing environment or command objects. Tests compare outputs and
gradients against PHP's original functions; the environment facade remains only
in the MuJoCo adapter and numerical tests.
The task keeps motion arrays, indices and original term configs, not a live env
or command object. Actor/critic layouts are written explicitly in PHP order;
noise is still sampled per term before scaling and clipping. Callers use FK and
terrain modules directly, without task forwarding methods.

`environment.py` contains real-transition capture and physical parameter access.
`data.py` prepares the scene once, including box tensors and case/clip/variant frame maps.
`Trainer.__init__` consumes these maps and assembles reset sampling, geometry and the imagined task.
Return-based reset sampling lives in `reset_sampler.py`. `imagination.py` follows reference lookup, coordinate
alignment, observation construction, rewards, tracking errors and start masks. Local mathematical names follow [SYMBOLS.md](SYMBOLS.md);
function parameters, object attributes and serialized field names stay unchanged.

`work/` holds ignored outputs and caches. Historical experiments, development
reports, research checkouts and obsolete documents are under `work/archive/`.
Use `work/runs/` and `work/evaluations/` for new outputs. Retained results keep
these original paths relative to this directory:

| Result | Path |
| --- | --- |
| Complete 32k low-climb training bundle | `work/teachers-v5-reference-world-32000/low-climb-76/` |
| 32k Isaac and MuJoCo acceptance | `work/acceptance-v5-reference-world-32000/low-climb-76/` |
| Teacher comparison viewer outputs | `work/teacher-comparison-32000-reference/` |
| 16k comparison weights/assets; no replay for full resume | `work/teachers-v5-reference-world/` |

PPO teacher/student weights remain in their original repository locations.

## Commands

Run from the repository root. `run.sh` uses the existing `embodied` setup and
`supermimic/.venv` for training and tools. `viewer` uses the repository's
`.venv-mjviser` without loading Isaac. The launcher does not install dependencies.

```bash
bash wbt_training/supermimic/run.sh --cfg job --resolve

# New training, using the configured 32,000 update groups.
bash wbt_training/supermimic/run.sh teacher=low-climb-76 \
  output=wbt_training/supermimic/work/runs/low-climb-76

# Resume a run written with the current replay schema.
bash wbt_training/supermimic/run.sh teacher=low-climb-76 train.iterations=48000 \
  checkpoint.resume=wbt_training/supermimic/work/runs/low-climb-76/last.pt \
  output=wbt_training/supermimic/work/runs/low-climb-76-48000

bash wbt_training/supermimic/run.sh viewer \
  --run /path/to/supermimic-run \
  --ppo-checkpoint /path/to/matching-ppo-teacher.pt \
  --policy SuperMimic --case 0 --host 0.0.0.0 --port 8080

wbt_training/supermimic/.venv/bin/python -m pytest wbt_training/supermimic/tests -q
```

## Training curves

Training directly uses PHP's `holosoma.agents.modules.logging_utils.LoggingHelper`
for episode history, reward aggregation, tracking errors, console output and
collection/learning timing. `logger.py` is its scalar writer: it selects the
requested W&B groups, labels units, records local JSONL and adds SuperMimic metrics.
There is no second episode accumulator or smoothing implementation.

| Group | Metrics | Count |
| --- | --- | --- |
| `Train` | PHP mean reward and mean episode duration (seconds), latest 100 completed episodes | 2 |
| `Reward` | Eight original PHP reward terms, preserving their names and aggregation | 8 |
| `Tracking` | PHP's ten real anchor/body/joint errors, with m, rad, m/s and rad/s labels | 10 |
| `Loss` | SuperMimic actor and critic losses | 2 |
| `WorldModel` | Model loss, six prediction RMSEs, analytical termination probability, imagined trajectory reward | 9 |
| `Runtime` | PHP FPS, collection/learning times, GPU utilization and GPU memory used | 5 |

Reward terms use PHP's ended-episode sums divided by the fixed maximum episode
seconds, then averaged over completed environments. They are not per-step reward
contributions. Tracking uses PHP's `infos["to_log"]` errors, not world-model errors:
body terms average individual body errors, while joint terms use the joint-vector
L2 norm. The writer only changes grouping/unit labels, never recomputes these values.
Episode duration is PHP's mean step count multiplied by the environment control dt.

The imagined trajectory reward is the reward formula evaluated on model-predicted
states. It is not a learned reward output. Termination uses the current analytical
PHP threshold formula: there is no learned termination head or BCE.

The default x axis is `iteration`; `environment_steps` remains selectable. Both
are hidden as curves. Teacher, completed iteration and warmup/joint phase live in
the W&B summary. PHP's duplicate time-axis curves and PPO-only losses are not sent.
Training logs alone do not establish obstacle completion or motion quality.

W&B initializes before training seeds are set, with `reinit="create_new"` so PHP's
optional global W&B shortcut stays inactive. The writer sends one selected batch
per iteration. `x_disable_stats` and `x_disable_meta` stop SDK system collection;
NVML samples only utilization and used memory every 10 seconds on the training
GPU. These are whole-device readings, including other processes on the same GPU.
No CPU, disk, network, temperature or power curves are collected.

The SuperMimic environment needs `wandb` and `nvidia-ml-py` (Python import `pynvml`):

```bash
wbt_training/supermimic/.venv/bin/python -m pip install nvidia-ml-py
```

Authenticate with `wbt_training/supermimic/.venv/bin/wandb login`; credentials stay
outside Hydra and source files. Each teacher has a separate `php-supermimic` run.
Set `log.wandb.run_id` explicitly to resume a run. `log.wandb.mode=disabled` uses
local logging without initializing the SDK; `offline` writes local W&B records.
Numeric configuration and `training-config.yaml` are uploaded; model weights,
datasets and source remain local. SDK failures disable telemetry while local
records continue, with status in `reports/wandb-status.json`.

Historical runs are not rewritten. Model validation still writes
`world-diagnostic.json` locally without adding W&B curves.

The viewer switches between PPO and SuperMimic on one page, with blue reference
poses and orange world-model forecasts. Select a PPO checkpoint for the same
teacher task. The viewer reads original robot/data assets and does not write
reports, prediction snapshots or periodic status files.

## Model and training contract

Read `WorldModel` for input encoding, prediction, state integration and error
scaling, and `WorldModelLoss.loss_terms` for multi-step fitting. `forward` receives PHP state and physical `applied_targets`;
`encode_inputs` receives the converted internal state. Replay field names are
unpacked in `WorldModelLoss.prepare_batch`, and checkpoint metadata is assembled
by `checkpoint.world_model_config`. Neither is part of the model's tensor path.

- The dynamics MLP uses Linear → LayerNorm → GELU with 2048/2048/2048 hidden
  widths and 35 outputs: body-frame linear/angular velocity and joint velocity
  increments. Positions, rotations and joint angles follow integration with
  `c = (decimation + 1) / (2 * decimation)`; there are no direct pose residuals.
- World-model MLP input: 162 values = state68 + physical PD targets29 + context33 +
  terrain latent32. State68 contains height, body-frame gravity/velocities and joint
  positions/velocities. State and target normalizers update only from newly
  collected real transitions, never from sampled or imagined data.
- Context contains friction, 29 joint calibration offsets and torso COM xyz.
  Terrain is a heading-aligned 15×23 heightmap at 5 cm resolution around the root
  (x ±0.55 m, y ±0.35 m), with relative height and validity channels. Two stride-2
  convolutions (8/16 channels) and a 64→32 MLP encode it inside the world model;
  the encoder trains jointly with dynamics. Every imagined step queries the map
  again at the predicted pose, retaining position and yaw gradients through bilinear
  interpolation. Static maps come from the unchanged physical mesh, rasterized once
  per case over the reference trajectory bounds plus a 2 m margin. Outside these
  bounds the validity channel is zero. Original box data is used only to build the
  physical scene, never as world-model input.
  PHP's boundary state remains 71 values, with xyzw and world-frame velocities.
  Actor/critic architectures and single-frame observations remain unchanged,
  including PHP's 17×17 height scan. Only the world model uses the new CNN.
- Smooth termination is `sigmoid((max(error / threshold) - 1) / 0.05)`, using
  PHP's anchor-position, tilt and end-effector errors. No termination head or BCE
  is trained. The dynamics loss averages 70 channels over valid targets: root
  position / .01 m, nine rotation-matrix differences × sqrt(.5) / .02,
  joint position / .1 rad and joint velocity / 3.14 rad/s. Root linear/angular
  velocity RMSEs are diagnostics, not extra supervised loss terms.
- Each MLP's intermediate Linear weights use Muon; first/last Linear weights,
  biases and normalization parameters use Adam. All keep a fixed 2e-4 learning
  rate. Muon follows PyTorch 2.10's defaults and `match_rms_adamw`; the local
  implementation supports the installed PyTorch 2.7 without upgrading it.
- Model sequences and policy seeds share the full replay coverage, without clip
  or terrain holdout partitions. Model sampling first chooses an eligible environment
  uniformly, then a complete legal window within it; windows do not cross resets,
  pushes or reference discontinuities. A terminal transition may end a window.
- Reset sampling updates every 20 real steps. Returns bootstrap from next-bin
  values (zero on failure, global mean at motion end); each environment/episode/bin
  contributes one mean return. Count-weighted updates cap old counts at 256.
  Focus uses softmax(-25 × value / maximum return); the distribution mixes 50%
  uniform exploration, 40% current focus and 10% accumulated squared focus.
- Critic fitting uses unweighted MSE over every imagined step. Actor bootstrap
  and lambda-return targets are upper-capped at `max_step_reward / (1 - gamma)`.
  Lambda targets are computed from raw critic values before applying that cap.
  Actor returns retain cumulative soft survival; negative values are not clipped.
- Defaults: 4096 environments, world/policy batches 2048/4096, supervision horizon
  8, imagination horizon 32, ten world updates per group, UTD 0.4, 500 world-only
  groups and 32,000 total groups per teacher. Replay holds 1000 ticks per
  environment on CPU (about 20.3 GiB), transferring only required sampled fields
  to the GPU. The 64-step prefill remains unchanged.
- PHP tracking, action and joint-limit rewards are retained. The undesired-contact
  penalty remains omitted from real and imagined rewards. There is no contact head.

The new world-model architecture requires fresh training. Previous 70-output
checkpoints cannot be loaded
into this 35-output model. New checkpoints include empirical normalization
statistics; teacher-to-teacher world-model transfer includes those statistics.

## Saving and verification

`train.iterations` is the total target, not an additional budget. `checkpoint.resume=...`
restores networks, optimizers, value statistics, counters and long-term
reset-sampling statistics. Every 1000 iterations and at the final iteration,
training writes lightweight `last.pt` and exported `teacher.pt`; the complete
replay is not saved. On resume, fresh replay is collected before updates.
The environment resets into new episodes; partial
episode returns, robot poses, contact history and sensor caches are not restored.
`ReplayBuffer` preallocates fixed transition fields; parameter groups are stored
separately, so samples retain their physical context and COM labels while in memory.
Collection supplies `state_valid` and `continuous`; replay never
compares physical states or interprets reference motions. `sample_sequences`
selects complete valid windows, retaining a possible terminal final step.
`sample_starts` consumes a task-supplied eligibility mask.
Old replay layouts are not migrated.
Current envelopes are `php-supermimic-training-v8` / `php-supermimic-world-v8`.
World-model loading uses the current model configuration and strict state-dict keys;
legacy key migration is not performed. v7 weights have a different terrain input
and no CNN, so this experiment starts from scratch. Archived results are preserved. Subsequent
teachers can reuse compatible world-model parameters; actor, critic and optimizer start fresh.
Checkpoints contain no environment or replay snapshot. During migration, an old
checkpoint with `replay_snapshot` can still restore its paired replay once.
Training resume requires the current configuration and schedule schemas. Export
consistency and teacher loading are covered by checkpoint tests.

Tests execute the fixed upstream world model and original state/BCE objective
from `tests/upstream/`, comparing outputs and input gradients after adaptation.
These checks verify implementation consistency; policy quality requires complete
training and full real trajectories. The viewer uses the same PHP reference-frame
ordering and stops on tracking failure or the end of the selected clip.
World-model context comes from the live MuJoCo parameters and original robot
configuration; it does not require archived physical metadata in the checkpoint.

Hydra groups settings by purpose: `env`, `data`, `model`, `train`, `optimizer`,
`schedule`, `log`, `checkpoint` and `curriculum`. Module nodes such as
`model.world`, `replay`, `rollout`, `learner` and `loss` are instantiated directly.
`data.max_boxes` limits the physical scene's source data; `data.heightmap_resolution`
and `data.heightmap_margin` set map sampling and coverage. `model.world.heightmap_shape`
sets the local image size, `terrain_dim` its CNN latent width, and `hidden` the dynamics width.
The trainer stores one `cfg`; PHP dataclasses are retained only for environment
integration and its checkpoint metadata.

`Trainer` directly owns actor, critic, world model and their optimizers; it does not construct a PPO trainer.
Network initialization retains the original reset, actor/critic construction and four-step warmup order.
`Trainer.__init__` constructs task geometry, applies exploration noise and instantiates optimizers and
`ImaginedRollout(actor, model, task, horizon)`, then injects them into
`ImaginedLearner`. The rollout owns dynamics expansion and terminal-observation
chunking; the learner owns policy/value updates. Per-step compilation boundaries
and differentiable state/action propagation remain unchanged. Exploration noise
is stored in actor weights; initial learning rates are stored in optimizer groups.

`Trainer.state_dict()` / `load_state_dict()` own networks, optimizers, value statistics,
reset sampling, schedule, counters and RNG. Checkpoint I/O writes this lightweight state
as `last.pt`, without reading or writing replay during normal saving. The resolved
`training_config` and PHP `experiment_config` stay in the training checkpoint.
Resume restores learning state without comparing configuration dictionaries. Value
normalization statistics are saved and restored explicitly. Existing archived runs
are untouched, but old world-model schemas are no longer migrated on load.

Geometry receives prepared tensors: `Kinematics(**prepare_kinematics(...))` and
`HeightMap(*prepare_heightmap(...), frame_layout)`. `data.reference_scene` returns motion arrays,
the mesh, box tensors and the frame-to-layout tensor directly; no runtime metadata
serialization is involved. Production FK uses only the level-batched algorithm.
The serial oracle lives in `tests/fk_reference.py`. `data.prepare_reference_box_terrain`
creates PHP temporary inputs; geometry does not read datasets, URDF files or XML.

`WorldModelLoss` prepares reference batches outside the compiled loss, and owns
validation metrics. `ImaginedRollout.sample_starts` prepares legal imagination
seeds. `TrainingSchedule.step` returns the collection length at the configured UTD;
learning rates remain fixed. Its fractional remainder is saved in checkpoint `schedule`.

Validation runs at the existing checkpoint cadence before saving. Saving itself only writes learning state
and teacher weights; the saved RNG therefore includes validation sampling.
Tests exercise the Trainer save/restore path and exported model weights.

Training passes the prepared scene to the PHP temporary-input writer and reuses its boxes and frame maps.
`case_ids` select full scene cases; `clip_ids` and `variant_ids` identify reference discontinuities, not sampling partitions.
The removed second mesh build consumed NumPy random samples for rotated boxes. Its draw order remains
at the same initialization point so removing the repeated data work does not shift subsequent RNG.
