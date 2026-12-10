"""Build the host env JSON for an Inkling newenvs client moved off della: della paths -> host paths; refuses any remaining
/scratch or /home/sk7524 path and any secret-looking key. The code tree is the run's pinned PIN_SKYRL (code.pin).
usage: mk_host_env.py RUN_NAME KEYNAME OUT.json [HOST_BASE=/home/gcpuser/inkling]"""
import json, os, re, sys
name, key, out = sys.argv[1:4]
H = sys.argv[4] if len(sys.argv) > 4 else '/home/gcpuser/inkling'
D_RUN = f'/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs/{name}'
pin = dict(l.strip().split('=', 1) for l in open(f'{D_RUN}/code.pin') if '=' in l)
D_CODE = pin['PIN_SKYRL'].rstrip('/')
tree = os.path.basename(D_CODE)
prob = ('qubit' if '-qubit-' in name else 'kakeya' if '-kakeya-' in name else
        'janestreet' if 'janestreet' in name else 'ahc')
reg = 'registry-qubit.json' if prob == 'qubit' else f'registry-newenvs-{prob}.json'
MAP = [(D_RUN, f'{H}/runs/{name}'), (D_CODE, f'{H}/code/{tree}'),
       (f'/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling/ops/{reg}', f'{H}/run/{reg}')]
env = {}
for l in open(f'{D_RUN}/env.txt'):
    l = l.rstrip('\n')
    if '=' not in l:
        continue
    k, v = l.split('=', 1)
    if re.search(r'API_KEY|_TOKEN$|SECRET|PASSWORD|HF_TOKEN|KAGGLE|OPENREVIEW|TYPESAFE|^CLAUDE', k):
        sys.exit(f'refusing secret-looking key {k}')
    for a, b in MAP:
        v = v.replace(a, b)
    env[k] = v
env.pop('CODE_SKYRL', None); env.pop('CODE_DISCOVER', None)   # informational in env.txt; the runner pins the code tree
bad = {k: v for k, v in env.items() if '/scratch/' in v or '/home/sk7524' in v}
if bad:
    sys.exit(f'refusing: della paths left: {bad}')
# The launch records the run's key NAME (launch_run.sh, since 2026-12-10); the host must run it on that same org.
if env.get('TINKER_KEY_NAME', key) != key:
    sys.exit(f'refusing: run was launched for key {env["TINKER_KEY_NAME"]}, not {key}')
env['TINKER_KEY_NAME'] = key
env.update(SAVE_EVERY='1', EXPERIMENT_NAME=name, WANDB_MODE='offline',
           WANDB_PROJECT='tinker-inkling-qubit' if prob == 'qubit' else 'tinker-inkling-newenvs',
           WANDB_CACHE_DIR=f'{H}/wandb', HF_HOME=f'{H}/hf', PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1',
           DIAG_DIR=f'{H}/runs/{name}/diag')
json.dump(dict(name=name, key=key, code=f'{H}/code/{tree}', problem=prob, env=env), open(out, 'w'), indent=1)
print(f'{out}: {len(env)} vars; tree {tree}; run dir {env["TTD_RUN_DIR"]}; registry {env["SKYRL_GRADING_REGISTRY"]}')
