# PHP SuperMimic

The current experiment ports the complete world model from
[yhx1203/supermimic_parkour](https://github.com/yhx1203/supermimic_parkour), pinned to
`f398519453a25b3f10722626b7356266d8b7f875`, with the existing PHP IsaacSim task and
449/575-input teacher networks. The world model includes explicit dynamics and
the original learned termination head. The policy, goal encoder, task and full
training recipe are not a complete reproduction of that repository.

The public upstream `last.pt` contains policy weights only. Its world model is
not available in that artifact: dynamics, actor and critic start fresh here.
Earlier v1–v4 experiments retain their configuration, logs and reports; their
large weights, replay snapshots and duplicate assets have been removed. The
v1–v3 runs failed the posture/climbing acceptance review.

The completed low-climb result reviewed by the user used **32,000 update groups**
and is preserved at `work/teachers-v5-reference-world-32000/low-climb-76/`.
This result and all PPO teacher/student weights are retained during cleanup.
The v5 16k run remains a comparison archive with its actor, world model, final
checkpoint and assets. Its replay snapshot was removed, so it is not a complete
resume bundle and cannot provide strict training continuation.

## Runtime and configuration

There are eight runtime modules: `train.py`, `learner.py`, `world_model.py`,
`environment.py`, `geometry.py`, `replay.py`, `checkpoint.py`, `acceleration.py`.
`run.sh` is the training/tool launcher and `configs/teachers.json` supplies defaults.
Development tools remain in `tools/`; retained reference sources are test or
provenance material and are never imported by production.

`recipe.json` records the resolved configuration, source hashes and adaptations.
The launcher reuses `embodied` and the existing isolated environment; it does
not install dependencies into the shared environment. Logs and models are local.

```bash
bash wbt_training/supermimic/run.sh --dump-config

# A new run uses the unchanged 16,000-group default and its own output directory.
bash wbt_training/supermimic/run.sh --teacher low-climb-76 \
  --output wbt_training/supermimic/work/new-runs/low-climb-76

# Continue the completed 32k checkpoint to 48k in a NEW directory, preserving 32k.
bash wbt_training/supermimic/run.sh --teacher low-climb-76 \
  --iterations 48000 \
  --resume wbt_training/supermimic/work/teachers-v5-reference-world-32000/low-climb-76/last.pt \
  --output wbt_training/supermimic/work/continued-runs/low-climb-76-48000
```

`--iterations` is the total target, not an additional number of groups. Resuming
the completed 32k checkpoint with the 16k default does not continue training;
choose an explicit target greater than 32,000. Old world-model formats cannot
initialize the current model.

Defaults retain 4096 environments, model batch 2048, policy batch 4096, 8-step
model supervision, 32-step imagination, ten model updates per group, UTD 0.4,
500 world-only groups and 16,000 total groups. An iteration here is an update
group, unlike the reference's vectorized simulation-step counter. The replay
retains 64 ticks as a 24 GB memory adaptation. The learning-rate schedule,
return-quality sampler and PHP tracking/action/joint-limit reward weights are
retained. The undesired-contact penalty is removed from both real and imagined
reward, matching the reference's omission of that term. Survival in imagination
comes from the learned termination head, not the old analytic soft termination.
These remaining adaptations are recorded rather than claimed to reproduce the
reference's complete training method.

## Reference dynamics and terrain

The dynamics MLP is SiLU with hidden sizes 2048/2048/2048, no LayerNorm and a
zero-initialized 70-value output. Fixed input, output and state-error scales
match the pinned StateSpec. Velocity increments are applied first; position,
orientation and joint position then advance using the new velocities and
learned residual corrections. Zero network output therefore extrapolates at
constant velocity rather than freezing the robot.

The external PHP state remains `[position, quaternion_xyzw, world_linear_velocity,
world_angular_velocity, joint_position, joint_velocity]`. Explicit adapters map
to the reference's wxyz quaternion, body angular velocity and state ordering.
The actual applied PD position target is converted back to a clipped raw action
using the saved nominal pose, 29 calibration offsets and action scales. The
reference encoder bias has the opposite sign to PHP's default-pose offset.

Physical context remains 33 values: friction, 29 calibration offsets and torso
COM xyz offset. Unrepresented mass, inertia, gains and delay remain fixed in
the SuperMimic preset. The original PHP presets are untouched.

World-model terrain is now the original paired PHP oriented boxes. Their
center, heading-local 6D orientation, full dimensions and validity provide
13 values per slot. K=15 is fixed across teachers, accommodating the largest
locomotion bundle; low-climb uses at most three valid slots. Total dynamics
input is **328** = canonical71 + action29 + context33 + boxes195.
Features are recomputed at every predicted state. The actor and critic still
use their original height scans and one-frame observations.

All ten original variants are preserved. Motion and box geometry are translated
together into distinct tiles, and `world-terrain.pt` explicitly maps reference
frames to box rows. The physical mesh is generated from those exact boxes.
The old per-vertex deformation, obstacle mixing and terrain CNN are not used in
this experiment. The ground top is z=0 and does not occupy an obstacle slot.
Prepared assets and their hashes persist in the run directory.

## Learned termination

The original termination head maps three tracking errors, divided by their
termination thresholds and concatenated with their absolute values, through a
6/64/64/1 MLP. Its sigmoid supplies imagined failure probability. The errors are
anchor position, anchor tilt and maximum selected end-effector position error.
Thresholds come from the PHP task and are saved in `model_config`.

World fitting adds the original binary cross-entropy to the sum of 70 normalized
state errors. Labels are actual pre-reset `terminated` flags, excluding timeout
and clip truncation. The head consumes errors of predicted states, and the BCE
gradient also flows through those states into dynamics. All world parameters
share the original gradient clipping rule. Reference frames and cached relative
targets follow PHP's reward/termination clock rather than blindly shifting the
reference repository's frame indices by one.

There is no force-prediction head, custom limb-strength output, collision proxy
or contact normalization. Training replay contains physical state and hard
termination labels. Actual contact forces remain in physical checkpoint
snapshots and trajectory evaluation for foot-support and collision diagnostics.

## Checkpoints, tests and evaluation

New envelopes are `php-supermimic-training-v5` and `php-supermimic-world-v5`,
requiring world-model format11 and the strict `full-world-model` backend.
Exports include complete model configuration, termination thresholds, fixed
scales and control semantics. Old world models are
rejected; old teacher actor exports remain available for MuJoCo evaluation.
A later teacher may reuse only compatible dynamics/termination parameters; its
actor, critic and model optimizer start fresh. PhysX solver caches are not
portable, so restoration is logical rather than bitwise physical replay.

Replay restoration requires the recorded physical-continuity labels and explicit
`immutable_fields` storage schema. The complete 32k replay satisfies this contract;
legacy replay migration and boundary reconstruction have been removed. Dense
storage with an explicit empty `immutable_fields` list remains supported.

Independent tests execute the pinned complete upstream WorldModel and its
original state/BCE loss, comparing state values, termination logits and
state/action/context/terrain derivatives after the adapters.
These numerical checks and short engineering probes do not certify RL quality.
Acceptance requires the full training budget and complete real trajectories.

```bash
wbt_training/supermimic/.venv/bin/python -m pytest wbt_training/supermimic/tests -q

bash wbt_training/supermimic/run.sh audit world \
  --run wbt_training/supermimic/work/teachers-v5-reference-world-32000/low-climb-76 \
  --output wbt_training/supermimic/work/new-review-32000/world.json

bash wbt_training/supermimic/run.sh evaluate --teacher low-climb-76 \
  --checkpoint /path/to/teacher.pt --output /path/to/new/isaac-report

bash wbt_training/supermimic/run.sh evaluate --simulator mujoco --all-cases \
  --teacher low-climb-76 --checkpoint /path/to/teacher.pt \
  --output /path/to/new/mujoco-report

.venv-mjviser/bin/python scripts/view_ppo_world_ghosts.py \
  --run wbt_training/supermimic/work/teachers-v5-reference-world-32000/low-climb-76 \
  --policy SuperMimic --case 0 --output /path/to/new/viewer \
  --host 0.0.0.0 --port 8080
```

The single teacher comparison viewer switches between PPO and SuperMimic and
shows blue reference poses alongside orange world-model forecasts. Headless
evaluation remains in `tools/evaluate.py`; its old `--visualize` flag now prints
a migration error instead of starting a second viewer implementation.

Each full low-climb evaluation covers 40 source clips × 10 original variants.
Reports include completion, reference tracking, joint/posture errors and actual
top-foot support. No PPO update, initialization or PPO data collection is used.

Source, revision, Apache/MIT licenses and retained exact upstream core files are
in `reference/yhx1203-supermimic-parkour/`. Earlier algorithm references and their
licenses remain in `reference/` for attribution. Runtime imports do not depend
on any reference checkout.

The earlier implementation proposal is archived at
[`docs/archive/php_supermimic_implementation_plan.md`](../../docs/archive/php_supermimic_implementation_plan.md).
It records superseded design choices and is not the current training specification.
