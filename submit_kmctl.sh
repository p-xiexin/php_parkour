#!/bin/bash
# 提交：bash submit_kmctl.sh；仅预检：bash submit_kmctl.sh --dry-run
set -euo pipefail

# 本次训练：直接修改这里。
ngpus=4
# 命名：人名-卡数x卡型号-任务标识。
job_name="pxx-${ngpus}xpro6000-t2train"
data_root="/hdfs/users/pxx/hfa/data/php_parkour/t2_motion_matching_training_holosoma"
datasets=(
    random_locomotion
    low_speed_step
    high_speed_step
    low_speed_climb_76
    high_speed_climb_76
)

# 集群和存储配置。
KM_PROJECT=${KM_PROJECT:-deepcybo-gpu}
KM_CLUSTER=${KM_CLUSTER:-default}
KM_NODE_GROUP=${KM_NODE_GROUP:-pro6000-research}
KM_GPU_MODEL=${KM_GPU_MODEL:-NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition}
KM_IMAGE=${KM_IMAGE:-harbor.kongming.cn:30003/library/prj-d9o3umqgbivc7384cdt0/pxx-t2-training:20261117}
KM_AFA_PVC=${KM_AFA_PVC:-pvc-dbcppgjhq4us739nvp90}
KM_HFA_PVC=${KM_HFA_PVC:-pvc-dbcppejhq4us739nvp80}
AFA_ROOT="/hdfs/users/pxx/afa"
HFA_ROOT="/hdfs/users/pxx/hfa"

# Python 环境、模型、训练产物和 TensorBoard 日志目录。
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
HSSIM_PYTHON="$AFA_ROOT/envs/php-training/bin/python"
PHP_T2_ASSET_DIR="$HFA_ROOT/models/php_parkour/t2_booster_aligned/assets"
PHP_OUTPUT_ROOT="$HFA_ROOT/outputs/php_parkour/t2_booster_aligned"
output_dir="$PHP_OUTPUT_ROOT/$job_name"
log_dir="/output/training_logs"

# 本机提交任务, 集群通过 --run 执行下方的训练代码.
if [[ "${1:-}" != --run ]]; then
    # 单节点资源，两阶段依次使用同一组 GPU。
    exec kmctl create training-job "$job_name" \
        --project "$KM_PROJECT" --cluster "$KM_CLUSTER" \
        --node-group "$KM_NODE_GROUP" \
        --image-type url --image "$KM_IMAGE" \
        --type pytorch --workers 1 --tensorboard \
        --gpu-model "$KM_GPU_MODEL" --gpu-count "$ngpus" \
        --cpu 64 --memory 256 --shm-mb 32768 \
        --backoff-limit 0 --workdir "$repo_root" \
        --mount "$KM_AFA_PVC:$AFA_ROOT" \
        --mount "$KM_HFA_PVC:$HFA_ROOT" \
        --env ROBOT=t2 --env "NGPUS=$ngpus" \
        --env "HSSIM_PYTHON=$HSSIM_PYTHON" \
        --env "PHP_T2_ASSET_DIR=$PHP_T2_ASSET_DIR" \
        --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
        --command "bash \"$repo_root/submit_kmctl.sh\" --run" "$@"
fi

# 训练环境
cd "$repo_root"
source "$(dirname "$HSSIM_PYTHON")/activate"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$repo_root:$repo_root/thirdparty/holosoma/src/holosoma${PYTHONPATH:+:$PYTHONPATH}"
# GLU 及 OpenGL 依赖使用本机缓存；NVIDIA/Vulkan 驱动由容器 runtime 挂载。
export LD_LIBRARY_PATH="$AFA_ROOT/cache/php-glu/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# TensorBoard 直接写入平台共享目录，每次启动单独分组。
log_dir="$log_dir/$job_name/$(date -u +%Y%m%d_%H%M%S)"
mkdir -p "$output_dir"

# 只训学生时改为已有教师的输出目录, 并注释下面的教师段
teacher_root="$output_dir/teachers"

# 1. 多教师训练：环境数为四卡合计。
for dataset in "${datasets[@]}"; do
    num_envs=8192
    if [[ "$dataset" == random_locomotion ]]; then
        num_envs=4096
    fi
    REGISTRY="file://$data_root/$dataset" \
    TENSORBOARD_LOG_DIR="$log_dir/teachers/$dataset" \
        bash wbt_training/training_runs/run_terrain_teacher.sh \
            --training.headless True \
            --training.num-envs "$num_envs" \
            --logger.mode offline \
            --logger.base-dir "$teacher_root/$dataset"
done

# 2. 学生训练
# 从教师输出目录读取检查点, 按数据顺序进行多教师蒸馏 + PPO
registry=""
teacher_checkpoints=""
for dataset in "${datasets[@]}"; do
    registry="${registry:+$registry,}file://$data_root/$dataset"
    checkpoint=$(
        find "$teacher_root/$dataset" -type f -name 'model_*.pt' |
            sort -V |
            tail -n 1
    )
    teacher_checkpoints="${teacher_checkpoints:+$teacher_checkpoints,}$checkpoint"
done
REGISTRY="$registry" \
TEACHER_CHECKPOINT="$teacher_checkpoints" \
TENSORBOARD_LOG_DIR="$log_dir/student" \
    bash wbt_training/training_runs/run_terrain_warp_distill.sh \
        --training.headless True \
        --training.num-envs 8192 \
        --logger.mode offline \
        --logger.base-dir "$output_dir/student"
