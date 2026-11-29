"""Write an INTERNAL-URL grading registry from a farm list and push it to the eftt hosts that run moved Inkling clients
(they reach farms directly; no tunnels). Pushes only when the farm set changed. Run from della (fork_watch loop).
usage: push_host_registry.py FARM_LIST.json HOST_PATH IP [IP...]"""
import json, os, subprocess, sys, time
src, dest, ips = sys.argv[1], sys.argv[2], sys.argv[3:]
K = '/scratch/gpfs/ZHUANGL/sk7524/tpuswarm-state/sky-home-v6e32/.sky/clients/7bfcb694/ssh/sky-key'
SSH = ['-i', K, '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=no',
       '-o', 'UserKnownHostsFile=/dev/null', '-o', 'LogLevel=ERROR', '-o', 'ConnectTimeout=15']
d = json.load(open(src))
fs = d.get('farms', d) if isinstance(d, dict) else d
farms = [dict(name=f['name'], url=(f.get('internal_url') or f['url']).rstrip('/'), ok=True, tunnel_ok=True, health='healthy')
         for f in sorted(fs, key=lambda f: f['name']) if (f.get('internal_url') or f.get('url'))]
if not farms:
    sys.exit(0)
import hashlib
_who = hashlib.sha1(json.dumps([dest, sorted(ips)]).encode()).hexdigest()[:10]   # one state per destination + host set
state = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'.push_{os.path.basename(dest)}.{_who}.last')
sig = json.dumps(farms, sort_keys=True)
if os.path.exists(state) and open(state).read() == sig:
    sys.exit(0)
tmp = f'/tmp/push_registry_{os.getpid()}.json'
json.dump(dict(time=time.time(), farms=farms), open(tmp, 'w'))
ok = True
for ip in ips:
    r = subprocess.run(['scp', *SSH, tmp, f'gcpuser@{ip}:{dest}.tmp'], capture_output=True, text=True)
    r2 = subprocess.run(['ssh', *SSH, f'gcpuser@{ip}', f'mv {dest}.tmp {dest}'], capture_output=True, text=True) if r.returncode == 0 else r
    ok &= r2.returncode == 0
os.unlink(tmp)
if ok:
    open(state, 'w').write(sig)
print(f'{time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())} pushed {dest}: {len(farms)} farms to {ips} ok={ok}')
