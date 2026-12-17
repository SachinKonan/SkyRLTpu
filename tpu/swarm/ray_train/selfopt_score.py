"""Self-optimization scoring and the meta-model prompt.

A rollout = a generation-only run that starts from a saved tree at step ``start`` and runs to ``end`` with one
candidate picking the parents. ``rollout_metrics`` reads its two tree files; ``reward`` is the candidate's mean
metric over its rollouts minus the baseline's (stock PUCT) mean on the same start trees.

    python -m tpu.swarm.ray_train.selfopt_score START.json END.json [policy.jsonl]
"""
import json
import sys

from tpu.swarm.ray_train import selfopt_policy as sp

INTERFACE = sp.__doc__.split('``SELFOPT_POLICY', 1)[0].split('\n', 2)[2].strip()


def _values(path):
    store = json.load(open(path))
    return {s['id']: float(s['value']) for s in store['states'] if s.get('value') is not None}


def rollout_metrics(start_path, end_path, policy_log=None, top=16):
    """Higher is better for every gain. ``top_gain`` moves even when the single best state does not."""
    before, after = _values(start_path), _values(end_path)
    new = {i: v for i, v in after.items() if i not in before}
    best0, best1 = max(before.values()), max(after.values())
    top0 = sorted(before.values(), reverse=True)[:top]
    top1 = sorted(after.values(), reverse=True)[:top]
    row = dict(best_start=best0, best_end=best1, best_gain=best1 - best0,
               top_gain=sum(top1) / len(top1) - sum(top0) / len(top0),
               new_states=len(new), new_above_start_best=sum(v > best0 for v in new.values()))
    if policy_log:
        rows = [json.loads(line) for line in open(policy_log) if line.strip()]
        row.update(policy_calls=len(rows), policy_failures=sum(not r['ok'] for r in rows))
    return row


def reward(candidate_rows, baseline_rows, metric='top_gain'):
    """Mean paired difference; a candidate with any failed policy call scores None (failed)."""
    if any(r.get('policy_failures') for r in candidate_rows):
        return None
    mean = lambda rows: sum(r[metric] for r in rows) / len(rows)
    return mean(candidate_rows) - mean(baseline_rows)


def meta_prompt(tree_summaries, baseline_source, steps, n, history='', programs=''):
    """The single-shot prompt the meta-model answers with one python code block (the candidate file)."""
    current = ('The current rule, as a candidate:\n```python\n' + baseline_source.strip() + '\n```\n' if baseline_source
               else 'The current rule scores each state by its value plus an exploration bonus that shrinks with visits, '
                    'and picks the top scores, at most one state per lineage.\n')
    trees = '\n\n'.join(f'Tree {k + 1}:\n{text}' for k, text in enumerate(tree_summaries))
    return f"""You are improving a search procedure. A small language model is searching for better programs for a
hard optimization problem (Kakeya-128: minimize the area of a union of thin triangles; value = -area, so higher is
better). Each step the search picks {n} states from its tree, and for each one the small model writes 32 child
programs from that parent's code and grader feedback. Only the best 2 children of each parent are kept in the tree.

Your job: write the code that decides WHICH {n} states to expand, and optionally a short piece of guidance appended to
the small model's prompt for each chosen parent. Your code will drive {steps} steps of search from each tree below and
is scored by how much the tree's top values improve, compared with the current rule on the same trees.

Interface:
{INTERFACE}

Your code is called again at every step as the tree grows, and on trees you have not seen, so it must be a general
rule: do not refer to specific state ids. It has 60 seconds per call and may import networkx, numpy and the standard
library only. If it raises, times out or returns anything but {n} ids of graph nodes, the candidate fails.

Summaries of the trees it will start from (ids are positions in the archive; values are -area):

{trees}

{programs}{current}{history}
Think about what the current rule gets wrong on these trees (for example which states it over- or under-visits, and
whether stalled lineages need different guidance), then answer with ONE python code block containing the full
candidate file."""


if __name__ == '__main__':
    print(json.dumps(rollout_metrics(*sys.argv[1:4])))
