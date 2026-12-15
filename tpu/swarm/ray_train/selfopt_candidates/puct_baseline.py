"""The stock PUCT pick written as a self-optimization candidate (the baseline every candidate is scored against).

score = Q + c * scale * P * sqrt(1 + T) / (1 + visits); Q = best child value if visited else own value; P = rank prior;
scale = value range of the non-start states. Pick by score, at most one state per lineage (ancestors + descendants).
"""
import networkx as nx
import numpy as np

PUCT_C = 1.0


def get_states(G, n):
    ids = sorted(G.nodes, key=lambda i: G.nodes[i]['order'])
    values = np.array([float(G.nodes[i]['value']) if G.nodes[i]['value'] is not None else float('-inf') for i in ids])
    later = np.array([not G.nodes[i]['initial'] for i in ids])
    spread = values[later] if later.any() else values
    scale = float(max(np.max(spread) - np.min(spread), 1e-6))
    ranks = np.argsort(np.argsort(-values))
    weights = (len(ids) - ranks).astype(np.float64)
    prior = weights / weights.sum()
    root_t = np.sqrt(1.0 + G.graph['T'])
    scored = []
    for k, i in enumerate(ids):
        node = G.nodes[i]
        visits = node['visits']
        q = node['best_child'] if visits > 0 and node['best_child'] is not None else values[k]
        scored.append((q + PUCT_C * scale * prior[k] * root_t / (1.0 + visits), values[k], i))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if n == 1:
        return [scored[0][2]]
    picked, blocked = [], set()
    for _, _, i in scored:
        if i in blocked:
            continue
        picked.append(i)
        blocked |= {i} | nx.ancestors(G, i) | nx.descendants(G, i) | set(G.nodes[i]['ancestors'])
        if len(picked) >= n:
            break
    return picked
