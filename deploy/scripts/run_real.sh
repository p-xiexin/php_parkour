#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
if [[ -f .local/t2-real.env ]]; then
    source .local/t2-real.env
fi

mode=${1:-}
case "$mode" in
    camera|web|infer) shift ;;
    *) echo "Usage: bash deploy/scripts/run_real.sh {camera|web|infer} [options]" >&2; exit 2 ;;
esac

if [[ "$mode" == camera ]]; then
    camera=(--source booster-ros --host "${T2_SSH_HOST:?Set T2_SSH_HOST in .local/t2-real.env}")
    if [[ -n ${T2_SSH_CONTROL:-} && -S $T2_SSH_CONTROL ]]; then
        camera+=(--ssh-control "$T2_SSH_CONTROL")
    fi
    exec bash deploy/scripts/run_camera.sh "${camera[@]}" "$@"
fi

profile=${T2_DDS_PROFILE:?Set T2_DDS_PROFILE in .local/t2-real.env}
T2_DDS_BIND_IFACE=${T2_DDS_BIND_IFACE:?Set T2_DDS_BIND_IFACE in .local/t2-real.env}
test -r "$profile"
ip link show dev "$T2_DDS_BIND_IFACE" >/dev/null
export T2_DDS_BIND_IFACE
export FASTRTPS_DEFAULT_PROFILES_FILE="$profile"
export BOOSTER_FASTRTPS_DEFAULT_PROFILES_FILE="$profile"

binder_src="$ROOT/deploy/bridges/bind_dds_udp.c"
binder="$ROOT/.local/build/t2-dds-bind.so"
if [[ ! -f $binder || $binder_src -nt $binder ]]; then
    mkdir -p "$ROOT/.local/build"
    pending=$(mktemp "$ROOT/.local/build/t2-dds-bind.XXXXXXXX")
    trap 'rm -f -- "$pending"' EXIT
    cc -O2 -shared -fPIC -Wall -Wextra -Werror -o "$pending" "$binder_src"
    mv -f -- "$pending" "$binder"
    trap - EXIT
fi
export LD_PRELOAD="$binder${LD_PRELOAD:+:$LD_PRELOAD}"

case "$mode" in
    web) exec bash deploy/scripts/run_web.sh --source robot --host 127.0.0.1 "$@" ;;
    infer) exec bash deploy/scripts/run_inference.sh --source robot "$@" ;;
esac
