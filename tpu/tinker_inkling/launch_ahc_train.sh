# ON w-3. AHC MOMO-train block (user decision 12-01 via ana: current keys only). STAGED: run only when that block's
# training key is free and ana says go. usage: bash launch_ahc_train.sh BLOCK TRAIN_KEY "SAMPLE_KEYS"
#   b1: seed s2 (0a9a0b8c, owner 3)   port 8817, train TONY   (~10:30Z, with the TPU side)
#   b2: seed s4 (2540c26b, owner TONY) port 8819, train 2      (when AHC s4 ends)
#   b3: seed s1 (64e3020a, owner 2)   port 8821, train 1 or 3 (when JS s1 / AHC s5 ends)
# Same shim + recipe as circuit/Erdős b1/b3 (train v6 = inkling_momo_train_stream.py); AHC recipe = ahc024-s5.env.txt
# (seed envs differ only in seed + run paths), code tree f408a6e8, AHC internal grading registry.
set -eu
B=$1; TK=$2; SK=$3
M=/home/gcpuser/inkling-momo; R=/home/gcpuser/inkling-runs
case $B in
  b1) S=s2; U=0a9a0b8c-050e-50f3-ad8b-341402a7f55a; P=8817;;
  b2) S=s4; U=2540c26b-6e43-504e-a842-62a389c9193a; P=8819;;
  b3) S=s1; U=64e3020a-5941-58fd-b01f-5149dda767b8; P=8821;;
  *) echo "unknown block $B"; exit 2;;
esac
T=ahc-$B-mtrain5; RF=$M/ops/published_adapters-$T.json
python3 - "$RF" "$SK" "$T" <<'PY'
import json, sys
rf, keys, tag = sys.argv[1], sys.argv[2].split(), sys.argv[3]
d = json.load(open('/home/gcpuser/inkling-momo/ops/published_adapters-circuit-b1-mtrain5.json'))
base = json.load(open('/home/gcpuser/inkling-momo/ops/published_adapters-ahc-gen-b1.json'))   # holds ahc-s* paths
d['paths'] = dict(base['paths'])
for k in ('ahc-s1', 'ahc-s3'):
    d['paths'].setdefault(k, json.load(open('/home/gcpuser/inkling-momo/ops/published_adapters-ahc-gen-b2.json'))['paths'][k])
d['keys'] = keys; d['note_keys'] = f'2026-12-01: per-shim rotation for {tag} (AHC MOMO-train)'
json.dump(d, open(rf, 'w'), indent=1); print(rf, keys, sorted(k for k in d['paths'] if k.startswith('ahc')))
PY
u=inkling-momo-train-ahc-$B
sudo systemctl is-active -q $u && { echo "$u already active"; exit 3; }
sudo systemctl reset-failed $u 2>/dev/null || true
sudo systemd-run --unit=$u -p Restart=always -p RestartSec=30s -p WorkingDirectory=$M/run -p User=gcpuser -p Group=gcpuser \
  --setenv=HOME=/home/gcpuser --setenv=INKLING_MOMO_TRAIN_STORE=$M/momo_train --setenv=INKLING_PUBLISHED_ADAPTERS=$RF \
  --setenv=HF_HOME=$M/hf --setenv=PYTHONUNBUFFERED=1 \
  /bin/bash -c "exec $M/venv/bin/python -u -W ignore $M/ops/inkling_momo_train_stream.py serve ahc $P --env-txt $M/run/ahc024-s5.env.txt --state tinker://$U:train:0/weights/000012 --base-sampler tinker://$U:train:0/sampler_weights/000012 --key $TK --tag $T --adapter-name ahc-inkling-$S-a12 --publish --set CODE_SKYRL=$R/code/SkyRL-newenvs-phase1-f408a6e8 --set CODE_DISCOVER=$R/code/SkyRL-newenvs-phase1-f408a6e8/third_party/discover --set SKYRL_GRADING_REGISTRY=$R/run/registry-newenvs-ahc.json >> $M/run/shim_ahc-${B}_mtrain5.log 2>&1"
sleep 45
curl -s -m 10 127.0.0.1:$P/status | head -c 300; echo
