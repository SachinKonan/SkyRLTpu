"""Self-optimization: a candidate program replaces the PUCT parent pick and adds a prompt suffix (client side only).

A candidate is one Python file that defines

    get_states(G, n) -> list of node ids          # required; the n states to expand this step (repeats allowed)
    get_suffix(G, state_id) -> str                # optional; guidance appended to that state's prompt

``G`` is a ``networkx.DiGraph`` of the state tree, edges parent -> child. Node attributes: ``value`` (float, higher
is better; Kakeya = -area), ``step`` (step that created it, -1 for start states), ``order`` (position in the archive),
``initial`` (bool), ``visits`` (PUCT n), ``best_child`` (PUCT m: best child value seen, or None), ``code``,
``feedback`` (the grader text shown with it), ``ancestors`` (ids, nearest first; may name pruned states).
Graph attributes: ``T`` (PUCT total visits), ``step`` (current step).

``SELFOPT_POLICY=<file>`` turns it on (``install()`` is called by the env module). The candidate runs in its own
``python -I`` child with a time limit, because it is model-written code: a crash, a timeout or a bad answer falls back
to the stock PUCT pick for that step and is logged as a failure, so the scorer can fail the candidate.
Settings: SELFOPT_POLICY_TIMEOUT_S (60), SELFOPT_SUFFIX_CHARS (1200), SELFOPT_POLICY_LOG (jsonl path, optional).
"""
import json
import os
import subprocess
import sys
import time

SUFFIX_CHARS = 1200
_suffix = {}
_installed = False


def policy_path():
    return os.environ.get('SELFOPT_POLICY', '').strip()


def tree_payload(states, initial_ids, n, m, T, step):
    """The state archive as plain data (what the child turns into the graph)."""
    nodes = []
    for order, s in enumerate(states):
        nodes.append(dict(
            id=s.id, order=order, value=None if s.value is None else float(s.value), step=int(s.timestep),
            initial=s.id in initial_ids, visits=int(n.get(s.id, 0)), best_child=m.get(s.id),
            code=s.code or '', feedback=getattr(s, 'observation', '') or '',
            ancestors=[str(p['id']) for p in (s.parents or []) if p.get('id')]))
    return dict(nodes=nodes, T=int(T), step=int(step))


def payload_from_store(store):
    """The same plain-data tree, from a saved puct_sampler_step_*.json (offline dry runs and prompts)."""
    initial = {s['id'] for s in store.get('initial_states', [])}
    n, m = store.get('puct_n') or {}, store.get('puct_m') or {}
    nodes = [dict(id=s['id'], order=order, value=None if s.get('value') is None else float(s['value']),
                  step=int(s['timestep']), initial=s['id'] in initial, visits=int(n.get(s['id'], 0)),
                  best_child=m.get(s['id']), code=s.get('code') or '', feedback=s.get('observation') or '',
                  ancestors=[str(p['id']) for p in (s.get('parents') or []) if p.get('id')])
             for order, s in enumerate(store['states'])]
    return dict(nodes=nodes, T=int(store.get('puct_T') or 0), step=int(store.get('step') or 0))


def build_graph(payload):
    import networkx as nx
    G = nx.DiGraph(T=payload['T'], step=payload['step'])
    for node in payload['nodes']:
        G.add_node(node['id'], **{k: v for k, v in node.items() if k != 'id'})
    for node in payload['nodes']:
        parent = next((a for a in node['ancestors'] if a in G), None)   # nearest ancestor still in the archive
        if parent is not None:
            G.add_edge(parent, node['id'])
    return G


def run_candidate(source, payload, n):
    """Child side: returns dict(ids=[...], suffixes={id: text}). Raises on any contract violation."""
    G = build_graph(payload)
    scope = {'__name__': 'candidate'}
    exec(compile(source, 'candidate.py', 'exec'), scope)
    ids = list(scope['get_states'](G, n))
    if len(ids) != n or any(i not in G for i in ids):
        raise ValueError(f'get_states must return {n} ids of graph nodes, got {len(ids)}')
    suffixes = {}
    get_suffix = scope.get('get_suffix')
    if get_suffix is not None:
        for i in dict.fromkeys(ids):
            text = get_suffix(G, i)
            if text:
                suffixes[i] = str(text)[:int(os.environ.get('SELFOPT_SUFFIX_CHARS', SUFFIX_CHARS))]
    return dict(ids=ids, suffixes=suffixes)


def call_candidate(path, payload, n, timeout=None):
    """Parent side: run the candidate file in an isolated child. Returns (result or None, error text)."""
    timeout = float(timeout or os.environ.get('SELFOPT_POLICY_TIMEOUT_S', 60))
    request = json.dumps(dict(source=open(path).read(), payload=payload, n=n))
    env = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'SELFOPT_SUFFIX_CHARS')}
    try:
        done = subprocess.run([sys.executable, '-I', os.path.abspath(__file__)], input=request, capture_output=True,
                              text=True, timeout=timeout, env=env, cwd='/')
    except subprocess.TimeoutExpired:
        return None, f'timeout after {timeout:.0f}s'
    if done.returncode != 0:
        return None, (done.stderr or '').strip()[-800:] or f'exit {done.returncode}'
    try:
        return json.loads(done.stdout.splitlines()[-1]), ''
    except Exception as e:
        return None, f'bad output: {e}'


def _log(row):
    path = os.environ.get('SELFOPT_POLICY_LOG', '').strip()
    print(f'selfopt_policy {json.dumps(row)}', flush=True)
    if path:
        with open(path, 'a') as f:
            f.write(json.dumps(row) + '\n')


def policy_sample(sampler, num_states):
    """Pick with the candidate. Returns the picked states, or None (caller falls back to PUCT)."""
    states = list(sampler._states)
    if not states:
        return None
    initial_ids = {s.id for s in sampler._initial_states}
    payload = tree_payload(states, initial_ids, sampler._n, sampler._m, sampler._T, sampler._current_step)
    started = time.time()
    result, error = call_candidate(policy_path(), payload, num_states)
    row = dict(step=sampler._current_step, n=num_states, states=len(states), seconds=round(time.time() - started, 2),
               ok=result is not None, error=error)
    if result is None:
        _log(row)
        return None
    by_id = {s.id: s for s in states}
    index = {s.id: i for i, s in enumerate(states)}
    picked = [by_id[i] for i in result['ids']]
    _suffix.clear()
    _suffix.update(result['suffixes'])
    sampler._last_sampled_states = picked
    sampler._last_sampled_indices = [index[s.id] for s in picked]
    sampler._last_puct_stats = [(int(sampler._n.get(s.id, 0)), float(s.value), 0.0, 0.0, float(s.value)) for s in picked]
    for s in picked:
        if s.id in initial_ids:
            sampler._refresh_random_construction(s)
    row.update(distinct=len(set(result['ids'])), suffixes=len(result['suffixes']))
    _log(row)
    return picked


def suffix_for(state_id):
    return _suffix.get(state_id, '')


def with_suffix(prompt, state_id):
    text = suffix_for(state_id)
    return f'{prompt}\n\n{text}' if text else prompt


def install():
    """Route PUCTSampler.sample_states through the candidate (SELFOPT_POLICY) and/or the per-step advisor
    (SELFOPT_ADVISOR_URL). Idempotent."""
    global _installed
    if _installed or not (policy_path() or advisor_url()):
        return False
    from ttt_discover.tinker_utils.sampler import PUCTSampler
    stock = PUCTSampler.sample_states

    def sample_states(self, num_states):
        picked = policy_sample(self, num_states) if policy_path() else None
        if picked is None:
            _suffix.clear()
            picked = stock(self, num_states)
        if advisor_url():
            advise(self, picked)
        return picked

    PUCTSampler.sample_states = sample_states
    _installed = True
    return True


# ---- per-step advisor: a model reads a parent's lineage and writes the guidance for its next children -----------------
ADVISOR_PROMPT = """You are advising a smaller model that is improving a program step by step. The task is Kakeya-128:
choose 128 intercepts so the union of 128 thin triangles has the smallest area. Lower area is better.

Below are the last {count} versions of one lineage, oldest first. Each newer version was written by the small model
from the one before it. For each you see the area it reached, the grader's feedback, and the program.

{versions}

The small model will now write 32 new programs starting from the NEWEST version. Write the guidance it should read
first. Base it on what actually changed between these versions and what that did to the area: say what helped, what
stopped helping, and the one or two most promising concrete changes to try next. Be specific to this program; do not
give general optimisation advice. At most 150 words, plain text, no code."""


ADVISOR_PROMPT_V2 = """You are advising a smaller model that is improving a program step by step. The task is Kakeya-128:
choose 128 intercepts so the union of 128 thin triangles has the smallest area. Lower area is better. Each program
gets 300 seconds on one CPU core; a program that crashes, does not compile or runs out of time scores nothing.

Below are the last {count} versions of one lineage, oldest first. Each newer version was written by the small model
from the one before it. For each you see the area it reached, the grader's feedback, and the program.

{versions}

{failures}

The small model will now write 32 new programs starting from the NEWEST version. More than half of its programs
usually fail to run, so your guidance has two jobs. First, say exactly what to avoid so the next program compiles,
does not crash and finishes in time, based on the failures listed above. Second, say what changed between these
versions, what helped, and the one or two most promising concrete changes to try next. Be specific to this program;
do not give general optimisation advice. At most 180 words, plain text, no code."""

_traj_cache = {}


def _trajectory_rows(sampler):
    """Per-child rows (parent_id, message, correctness, step) from this run's trajectory files and any extra dirs in
    SELFOPT_TRAJ_DIRS (for a forked run: the source run's files). Cached per file."""
    import glob
    import gzip
    roots = [os.path.join(os.path.dirname(sampler.file_path), 'member_*', 'trajectories')]
    roots += [d for d in os.environ.get('SELFOPT_TRAJ_DIRS', '').split(':') if d]
    rows = []
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, '*_step_*.jsonl.gz'))):
            key = (path, os.path.getsize(path))
            if key not in _traj_cache:
                try:
                    with gzip.open(path, 'rt') as f:
                        _traj_cache[key] = [dict(parent_id=r.get('parent_id'), step=r.get('step'),
                                                 ok=bool(r.get('correctness')), message=str(r.get('message') or ''))
                                            for r in map(json.loads, f)]
                except Exception:
                    _traj_cache[key] = []
            rows += _traj_cache[key]
    return rows


def failure_report(rows, label):
    """One paragraph: how a batch of children ended and its most common error texts."""
    import collections
    import re
    if not rows:
        return ''
    kinds = collections.Counter('valid' if r['ok'] else r['message'].split(':', 1)[0].strip()[:20] for r in rows)
    errors = collections.Counter()
    for r in rows:
        if not r['ok'] and ':' in r['message'] and not r['message'].startswith('timeout'):
            text = re.sub(r'\s+', ' ', r['message'].split(':', 1)[1]).strip()
            text = re.sub(r'line \d+', 'line N', text)[:160]
            errors[r['message'].split(':', 1)[0].strip() + ': ' + text] += 1
    counts = ', '.join(f'{n} {k}' for k, n in kinds.most_common())
    lines = [f'{label} ({len(rows)} programs): {counts}.']
    lines += [f'  {n}x {text}' for text, n in errors.most_common(5)]
    return '\n'.join(lines)


def failures_for(state, rows):
    """What happened to the batch that produced this state, and to its own children if it was expanded before."""
    parent_id = state.parents[0]['id'] if state.parents else None
    batch = [r for r in rows if parent_id and r['parent_id'] == parent_id and r['step'] == state.timestep]
    own = [r for r in rows if r['parent_id'] == state.id]
    parts = [failure_report(batch, 'The batch written from the previous version, which produced the NEWEST version'),
             failure_report(own, 'Programs already written from the NEWEST version in earlier steps')]
    return '\n\n'.join(p for p in parts if p) or 'No record of earlier batches for this lineage.'


def advisor_url():
    return os.environ.get('SELFOPT_ADVISOR_URL', '').strip().rstrip('/')


def lineage(state, by_id, k):
    """The state and up to k-1 of its nearest ancestors still in the archive, oldest first."""
    chain = [state]
    for p in (state.parents or []):
        if len(chain) >= k:
            break
        parent = by_id.get(str(p.get('id')))
        if parent is not None:
            chain.append(parent)
    return chain[::-1]


def advisor_prompt(chain, template=None, budget=None, failures=None):
    """Whole programs when they fit the character budget; otherwise older versions are cut from the end first."""
    budget = int(budget or os.environ.get('SELFOPT_ADVISOR_BUDGET_CHARS', 60000))
    per = max(2000, budget // max(len(chain), 1))
    parts = []
    for j, s in enumerate(chain):
        newest = j == len(chain) - 1
        code = s.code or ''
        if not newest and len(code) > per:
            code = code[:per] + '\n# ... (cut)'
        feedback = (getattr(s, 'observation', '') or '')[:1500]
        value = 'unknown' if s.value is None else f'{-float(s.value):.7f}'
        label = 'NEWEST version' if newest else f'Version {j + 1}'
        parts.append(f'### {label}: area {value} (created at step {s.timestep})\nGrader feedback:\n{feedback}\n'
                     f'Program:\n```python\n{code}\n```')
    if template is None:
        template = ADVISOR_PROMPT if failures is None else ADVISOR_PROMPT_V2
    return template.format(count=len(chain), versions='\n\n'.join(parts), failures=failures or '')


def ask_advisor(prompt, timeout=None):
    """One chat completion. Returns (text, error)."""
    import urllib.request
    body = dict(model=os.environ.get('SELFOPT_ADVISOR_MODEL', ''), messages=[dict(role='user', content=prompt)],
                max_tokens=int(os.environ.get('SELFOPT_ADVISOR_MAX_TOKENS', 600)))
    extra = os.environ.get('SELFOPT_ADVISOR_EXTRA', '').strip()
    if extra:
        body.update(json.loads(extra))
    request = urllib.request.Request(advisor_url() + '/chat/completions', data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(request, timeout=float(timeout or os.environ.get('SELFOPT_ADVISOR_TIMEOUT_S', 300))) as r:
            text = json.loads(r.read())['choices'][0]['message'].get('content') or ''
    except Exception as e:
        return '', repr(e)[:300]
    if '</think>' in text:
        text = text.split('</think>', 1)[1]
    return text.strip(), ''


def advise(sampler, picked):
    """Fill the suffix for each picked parent from the advisor (parallel calls). A failed call leaves that parent
    without guidance and is logged; it never blocks the step."""
    from concurrent.futures import ThreadPoolExecutor
    by_id = {s.id: s for s in sampler._states}
    k = int(os.environ.get('SELFOPT_ADVISOR_K', 3))
    limit = int(os.environ.get('SELFOPT_SUFFIX_CHARS', SUFFIX_CHARS))
    path = os.environ.get('SELFOPT_ADVISOR_PROMPT', '').strip()
    template = open(path).read() if path else None
    parents = list({s.id: s for s in picked}.values())
    rows = _trajectory_rows(sampler) if os.environ.get('SELFOPT_ADVISOR_FAILURES', '').strip() == '1' else None

    def one(state):
        started = time.time()
        chain = lineage(state, by_id, k)
        prompt = advisor_prompt(chain, template, failures=None if rows is None else failures_for(state, rows))
        text, error = ask_advisor(prompt)
        return state, dict(step=sampler._current_step, state=state.id, versions=len(chain), prompt_chars=len(prompt),
                           seconds=round(time.time() - started, 1), ok=bool(text), error=error, guidance=text[:limit])

    with ThreadPoolExecutor(max(1, len(parents))) as pool:
        results = list(pool.map(one, parents))
    log_path = os.environ.get('SELFOPT_ADVISOR_LOG', '').strip()
    for state, row in results:
        if row['ok']:
            _suffix[state.id] = 'Guidance from a reviewer who read the last versions of this program:\n' + row['guidance']
        else:
            _suffix.pop(state.id, None)
        print(f'selfopt_advisor {json.dumps({k: v for k, v in row.items() if k != "guidance"})}', flush=True)
        if log_path:
            with open(log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')
    return results


def summarize(G, top=12, max_chars=6000):
    """Compact text view of the tree for the meta-model's prompt (no program text)."""
    import networkx as nx
    nodes = [(i, d) for i, d in G.nodes(data=True) if d['value'] is not None]
    if not nodes:
        return 'empty tree'
    short = {i: f's{d["order"]}' for i, d in G.nodes(data=True)}
    best_so_far, lines = float('-inf'), []
    steps = sorted({d['step'] for _, d in nodes})
    lines.append(f'{len(nodes)} states, current step {G.graph["step"]}, total expansions {G.graph["T"]}')
    lines.append('step: new states, best value so far, states that beat their parent')
    for step in steps:
        here = [(i, d) for i, d in nodes if d['step'] == step]
        best_so_far = max(best_so_far, max(d['value'] for _, d in here))
        beat = sum(1 for i, d in here for p in G.predecessors(i)
                   if G.nodes[p]['value'] is not None and d['value'] > G.nodes[p]['value'])
        lines.append(f'  {step}: {len(here)}, {best_so_far:.8f}, {beat}')
    lines.append(f'top {top} states: id value step depth visits children best_child children_that_beat_it')
    depth = {}
    for i in nx.topological_sort(G):
        depth[i] = 1 + max((depth[p] for p in G.predecessors(i)), default=-1)
    ranked = sorted(nodes, key=lambda x: x[1]['value'], reverse=True)
    for i, d in ranked[:top]:
        kids = [G.nodes[c]['value'] for c in G.successors(i) if G.nodes[c]['value'] is not None]
        best_child = 'none' if d['best_child'] is None else f'{d["best_child"]:.8f}'
        lines.append(f'  {short[i]} {d["value"]:.8f} {d["step"]} {depth[i]} {d["visits"]} {len(kids)} '
                     f'{best_child} {sum(k > d["value"] for k in kids)}')
    best = ranked[0][0]
    chain = [best] + [a for a in G.nodes[best]['ancestors'] if a in G]
    lines.append('lineage of the best state (newest first): ' +
                 ' <- '.join(f'{short[i]}({G.nodes[i]["value"]:.6f}@{G.nodes[i]["step"]})' for i in chain))
    roots = [i for i in G if G.in_degree(i) == 0]
    family = sorted(((len(nx.descendants(G, r)) + 1, max(G.nodes[x]['value'] for x in nx.descendants(G, r) | {r}
                                                           if G.nodes[x]['value'] is not None), r) for r in roots),
                    reverse=True)
    lines.append('families (root: size, best value): ' +
                 '; '.join(f'{short[r]}: {size}, {value:.6f}' for size, value, r in family[:8]))
    return '\n'.join(lines)[:max_chars]


if __name__ == '__main__':
    request = json.loads(sys.stdin.read())
    out = run_candidate(request['source'], request['payload'], int(request['n']))
    sys.stdout.write('\n' + json.dumps(out) + '\n')
