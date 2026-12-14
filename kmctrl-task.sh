#!/usr/bin/env bash
# 提交：bash kmctrl-task.sh；仅预检：bash kmctrl-task.sh --dry-run
set -euo pipefail

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
afa=/hdfs/users/pxx/afa
hfa=/hdfs/users/pxx/hfa
ngpus=${NGPUS:-4}
job_name=${PHP_JOB_NAME:-pxx-${ngpus}xpro6000-t2student-32k-20261211}
cpu=64
memory=256

if [[ ! "$ngpus" =~ ^[1-8]$ ]]; then
    echo 'NGPUS must be an integer from 1 to 8.' >&2
    exit 2
fi

KM_PROJECT=${KM_PROJECT:-deepcybo-gpu}
KM_CLUSTER=${KM_CLUSTER:-default}
KM_NODE_GROUP=${KM_NODE_GROUP:-pro6000-dexterous}
KM_GPU_MODEL=${KM_GPU_MODEL:-NVIDIA-RTX-PRO-6000-Blackwell-Server-Edition}
KM_IMAGE=${KM_IMAGE:-harbor.kongming.cn:30003/library/prj-d9o3umqgbivc7384cdt0/pxx-t2-training:20261117}
KM_AFA_PVC=${KM_AFA_PVC:-pvc-dbcppgjhq4us739nvp90}
KM_HFA_PVC=${KM_HFA_PVC:-pvc-dbcppejhq4us739nvp80}

printf -v worker_command '%q ' bash "$repo_root/train.sh"
exec kmctl create training-job "$job_name" \
    --project "$KM_PROJECT" --cluster "$KM_CLUSTER" \
    --node-group "$KM_NODE_GROUP" \
    --image-type url --image "$KM_IMAGE" \
    --type pytorch --workers 1 --tensorboard \
    --gpu-model "$KM_GPU_MODEL" --gpu-count "$ngpus" \
    --cpu "$cpu" --memory "$memory" --shm-mb 32768 \
    --backoff-limit 0 --workdir "$repo_root" \
    --mount "$KM_AFA_PVC:$afa" --mount "$KM_HFA_PVC:$hfa" \
    --env "NGPUS=$ngpus" --env "PHP_JOB_NAME=$job_name" \
    --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    --command "$worker_command" "$@"
