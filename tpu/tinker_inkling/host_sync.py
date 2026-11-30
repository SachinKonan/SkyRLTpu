"""fork-watch helper for Inkling clients moved off della (host_runs.txt lines "RUN IP [BASE]", BASE default
/home/gcpuser/inkling): push each problem's internal-URL grading registry to the hosts that run it (only when the farm set
changed), then mirror every host run dir back to della (read-only copy for analysis/archiving; the live run is on the host).
usage: host_sync.py"""
import collections, os, subprocess, sys
O = os.path.dirname(os.path.abspath(__file__))
K = '/scratch/gpfs/ZHUANGL/sk7524/tpuswarm-state/sky-home-v6e32/.sky/clients/7bfcb694/ssh/sky-key'
E = (f'ssh -i {K} -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null '
     '-o LogLevel=ERROR -o ConnectTimeout=15')
D = '/scratch/gpfs/ZHUANGL/sk7524/rq4-local/newproblems/launch/discovery'
LISTS = {'kakeya': f'{D}/ink-kakeya-farms.json', 'ahc': f'{D}/farms-newenvs-ahc.json', 'janestreet': f'{D}/js-farms-inkling.json'}  # 2026-11-30 train-faster: 6 jsfarms reserved for Inkling
RUNS = '/scratch/gpfs/ZHUANGL/sk7524/tinker-inkling-runs'
f = f'{O}/host_runs.txt'
if not os.path.exists(f):
    sys.exit(0)
rows = []
for l in open(f):
    p = l.split()
    if len(p) >= 2:
        rows.append((p[0], p[1], p[2] if len(p) > 2 else '/home/gcpuser/inkling'))


def prob(run):
    return 'kakeya' if '-kakeya-' in run else ('janestreet' if 'janestreet' in run else 'ahc')


groups = collections.defaultdict(set)
for run, ip, base in rows:
    groups[(prob(run), base)].add(ip)
for (pr, base), ips in sorted(groups.items()):
    r = subprocess.run([sys.executable, f'{O}/push_host_registry.py', LISTS[pr], f'{base}/run/registry-newenvs-{pr}.json',
                        *sorted(ips)], capture_output=True, text=True)
    if r.stdout.strip() or r.returncode:
        print((r.stdout + r.stderr).strip().splitlines()[-1])
for run, ip, base in rows:
    r = subprocess.run(['timeout', '300', 'rsync', '-a', '-e', E, f'gcpuser@{ip}:{base}/runs/{run}/', f'{RUNS}/{run}/'],
                       capture_output=True, text=True)
    if r.returncode:
        print(f'mirror {run} from {ip} failed rc={r.returncode}: {r.stderr.strip()[-200:]}')
