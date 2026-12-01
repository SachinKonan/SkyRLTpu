# ON w-3: for every LIVE MOMO store, move stream/vNNNN dirs older than (current update - 1) to GCS, verify by summed file
# bytes + count, then delete locally. The shim only reads the CURRENT version's dir (rebuild/re-stream); older versions are
# history of already-trained updates. The current and the previous version stay on disk.
set -u
cd /home/gcpuser/inkling-momo/momo_train
G=gs://sk7524-tinker-tpu-us-central2/momo-train-stores
for port in 8807 8817 8819 8821; do
  st=$(curl -s -m 8 127.0.0.1:$port/status) || continue
  tag=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['tag'])" "$st"); u=$(python3 -c "import json,sys;print(json.loads(sys.argv[1])['update'])" "$st")
  for v in $tag/stream/v*; do
    n=$((10#${v##*/v}))
    (( n < u - 1 )) || continue
    loc=$(find "$v" -type f -printf '%s\n' | awk '{s+=$1} END {print s+0}'); c=$(find "$v" -type f | wc -l)
    (( c > 0 )) || { rmdir "$v" 2>/dev/null; continue; }
    gcloud storage cp -r -q "$v" "$G/$tag/stream/" > /dev/null 2>&1 || { echo "UPLOAD FAILED $v"; continue; }
    read rem rn < <(gcloud storage ls -l -r "$G/$v/**" 2>/dev/null | awk '$1 ~ /^[0-9]+$/ && $3 ~ /^gs:/ {s+=$1; k++} END {print s+0, k+0}')
    if [[ "$rem" == "$loc" && "$rn" == "$c" ]]; then rm -rf "$v" && echo "moved $v ($((loc / 1000000)) MB, $c files; current update $u)"; else echo "MISMATCH $v local=$loc/$c gcs=$rem/$rn (kept)"; fi
  done
done
df -h / | tail -1
