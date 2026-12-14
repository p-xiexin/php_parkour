#!/usr/bin/env bash
# 直接训练：bash train.sh；使用已有六教师，从头训练学生蒸馏 + PPO。
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$repo_root"

afa=/hdfs/users/pxx/afa
hfa=/hdfs/users/pxx/hfa
export ROBOT=t2
export T2_LOCK_WRISTS=0
export NGPUS=${NGPUS:-4}
job_name=${PHP_JOB_NAME:-pxx-${NGPUS}xpro6000-t2student-32k-20261211}
export HSSIM_PYTHON=${HSSIM_PYTHON:-$afa/envs/php-training/bin/python}
export PHP_T2_ASSET_DIR=${PHP_T2_ASSET_DIR:-$hfa/models/php_parkour/t2_booster_aligned/assets}

# 本次训练的数据和已有教师：直接修改这里。
data_root="$hfa/data/php_parkour/t2_motion_matching_training_holosoma"
new_data="$hfa/data/php_parkour/multypleaction_motion_matching_20261207_v2/training"
existing_teacher_root="$hfa/outputs/php_parkour/t2_booster_aligned/pxx-4xpro6000-t2train/teachers"
datasets=(
    random_locomotion
    low_speed_step
    high_speed_step
    low_speed_climb_76
    high_speed_climb_76
)
teacher_runs=(
    20261124_041518-t2_terrain_teacher-locomotion
    20261124_131759-t2_terrain_teacher-locomotion
    20261125_004328-t2_terrain_teacher-locomotion
    20261125_121142-t2_terrain_teacher-locomotion
    20261126_012959-t2_terrain_teacher-locomotion
)
new_teacher="$hfa/outputs/php_parkour/t2_booster_aligned/pxx-4xpro6000-t2-multypleaction-20261207/teacher/WBT-Holosoma/20261207_074015-t2_terrain_teacher-locomotion/model_19999.pt"
output_dir="$hfa/outputs/php_parkour/t2_booster_aligned/$job_name"
log_dir="/output/training_logs/$job_name/$(date -u +%Y%m%d_%H%M%S)"

source "$(dirname "$HSSIM_PYTHON")/activate"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_root:$repo_root/thirdparty/holosoma/src/holosoma${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$afa/cache/php-glu/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# 按原顺序匹配六个教师与数据集。
registry=""
teacher_checkpoints=""
for i in "${!datasets[@]}"; do
    dataset=${datasets[$i]}
    checkpoint="$existing_teacher_root/$dataset/WBT-Holosoma/${teacher_runs[$i]}/model_19999.pt"
    [[ -d "$data_root/$dataset" && -s "$checkpoint" ]] || {
        echo "Missing existing teacher/data: $dataset" >&2; exit 1;
    }
    registry="${registry:+$registry,}file://$data_root/$dataset"
    teacher_checkpoints="${teacher_checkpoints:+$teacher_checkpoints,}$checkpoint"
done
for input in "$new_teacher" "$new_data/multypleaction_motion.npz" "$new_data/multypleaction_terrain.npy"; do
    [[ -s "$input" ]] || { echo "Missing training input: $input" >&2; exit 1; }
done
mkdir -p "$output_dir"

registry+=",file://$new_data"
teacher_checkpoints+=",$new_teacher"

# 学生权重、优化器和课程从头开始，默认 30000 轮；不传 training.checkpoint。
REGISTRY="$registry" \
TEACHER_CHECKPOINT="$teacher_checkpoints" \
FINETUNE=1 WARMUP_STEPS=0 \
TENSORBOARD_LOG_DIR="$log_dir/student" \
    bash wbt_training/training_runs/run_terrain_warp_distill.sh \
        --training.headless True \
        --training.num-envs 32768 \
        --logger.mode offline \
        --logger.base-dir "$output_dir/student" "$@"
