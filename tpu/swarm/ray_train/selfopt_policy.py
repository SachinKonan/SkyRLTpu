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
    """Route PUCTSampler.sample_states through the candidate when SELFOPT_POLICY is set. Idempotent."""
    global _installed
    if _installed or not policy_path():
        return False
    from ttt_discover.tinker_utils.sampler import PUCTSampler
    stock = PUCTSampler.sample_states

    def sample_states(self, num_states):
        picked = policy_sample(self, num_states)
        if picked is not None:
            return picked
        _suffix.clear()
        return stock(self, num_states)

    PUCTSampler.sample_states = sample_states
    _installed = True
    return True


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
