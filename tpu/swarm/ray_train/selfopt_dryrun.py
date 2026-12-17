"""Offline check of a meta-model answer before it gets any rollout: pull the code block out of the completion and
run it on saved trees. Reports per tree whether it ran, how long it took, how many of its picks stock PUCT also
makes, how many distinct states it picks, and a sample suffix.

    python -m tpu.swarm.ray_train.selfopt_dryrun COMPLETION.txt OUT_CANDIDATE.py TREE.json [TREE.json ...]
"""
import json
import os
import re
import sys

from tpu.swarm.ray_train import selfopt_policy as sp

BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'selfopt_candidates', 'puct_baseline.py')


def extract_code(text):
    """The last fenced python block that defines get_states (models often think before the final answer)."""
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, flags=re.S)
    blocks = [b for b in blocks if re.search(r'^def get_states\s*\(', b, flags=re.M)]
    return blocks[-1].strip() + '\n' if blocks else None


def dry_run(candidate_path, tree_paths, n=16):
    rows = []
    for path in tree_paths:
        payload = sp.payload_from_store(json.load(open(path)))
        result, error = sp.call_candidate(candidate_path, payload, n)
        stock, _ = sp.call_candidate(BASELINE, payload, n)
        row = dict(tree=os.path.basename(os.path.dirname(path)) + '/' + os.path.basename(path), ok=result is not None,
                   error=error[-300:])
        if result:
            row.update(distinct=len(set(result['ids'])), same_as_puct=len(set(result['ids']) & set(stock['ids'])),
                       suffixes=len(result['suffixes']),
                       suffix_sample=next(iter(result['suffixes'].values()), '')[:300])
        rows.append(row)
    return rows


def main(completion_path, out_path, *tree_paths):
    code = extract_code(open(completion_path).read())
    if code is None:
        print(json.dumps(dict(ok=False, error='no python block defining get_states')))
        return 1
    open(out_path, 'w').write(code)
    rows = dry_run(out_path, tree_paths)
    print(json.dumps(dict(ok=all(r['ok'] for r in rows), has_suffix='def get_suffix' in code, lines=code.count('\n'),
                          trees=rows), indent=1))
    return 0 if all(r['ok'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
