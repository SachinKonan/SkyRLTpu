#!/usr/bin/env bash
# Inkling host sync loop (moved off della-vis1 2026-11-29: vis1 rebooted 4x and took fork-watch's syncs down with it).
# Runs on della-vis2 as the persistent user unit tinker-host-sync (~/.config/systemd/user, enabled, linger on).
# Every 2 min, light (vis2 user slice is capped at 2 CPUs):
#  1. host_sync.py: per-problem internal-URL grading registries -> the OD hosts in ops/host_runs.txt (push only on a
#     farm-set change) + mirror of each host run dir back to della (read-only copy; the live run dir is on the host).
#  2. MOMO-train shims on OD w-3 (~/inkling-momo): static internal registries from train-faster's tvg lists.
O=/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops
TVG=/scratch/gpfs/ZHUANGL/sk7524/rq4-local/tvg
W3=173.255.121.170
ts() { date -u +%FT%TZ; }
while true; do
  [[ -s "$O/host_runs.txt" ]] && timeout 900 nice python3 "$O/host_sync.py" 2>&1 | sed "s/^/$(ts) host_sync: /"
  timeout 120 nice python3 "$O/push_host_registry.py" "$TVG/farms-pub.json" \
      /home/gcpuser/inkling-momo/run/registry-circuit-internal.json "$W3" 2>&1 | sed "s/^/$(ts) momo_sync: /"
  timeout 120 nice python3 "$O/push_host_registry.py" "$TVG/farms-v6emath.json" \
      /home/gcpuser/inkling-momo/run/registry-erdos-internal.json "$W3" 2>&1 | sed "s/^/$(ts) momo_sync: /"
  # 12-03 Kakeya MOMO-gen Inkling shims (8823/8825): train-faster's auto-refreshed Kakeya kkfarm list (grader 9bcc360b)
  [[ -s "$TVG/inkling/ink-kakeya-momo-farms.json" ]] && timeout 120 nice python3 "$O/push_host_registry.py" \
      "$TVG/inkling/ink-kakeya-momo-farms.json" /home/gcpuser/inkling-momo/run/registry-kakeya-internal.json "$W3" 2>&1 \
      | sed "s/^/$(ts) momo_sync: /"
  echo "$(ts) loop ok" > "$O/host_sync_loop.heartbeat"
  sleep 120
done
