"""tree_quota: a job's parents include at least q states of the biased tree (its own PUCT), the rest merged PUCT."""
from collections import Counter

import pytest

from tpu.momo.pool import Pool
from tests.tpu_momo.test_momo import make_tree


@pytest.fixture
def srcs(tmp_path):
    # tree 'lead' has much higher values: the merged PUCT alone never picks from 'late'
    return [make_tree(tmp_path / 'lead.json', 'lead', 'gemma', base=0.9, seed=1),
            make_tree(tmp_path / 'late.json', 'late', 'qwen', base=0.1, seed=2)]


def trees_of(pool, parents):
    return Counter(pool.tree[p['id']] for p in parents)


def test_without_quota_merged_puct_ignores_lagging_tree(srcs):
    pool = Pool.from_trees(srcs)
    assert trees_of(pool, pool.select(8)).get('late', 0) == 0


def test_quota_reserves_slots_and_rest_stays_merged(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'late': 3})
    c = trees_of(pool, pool.select(8))
    assert c['late'] == 3 and c['lead'] == 5


def test_quota_counts_elite_and_respects_small_k(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'lead': 2})
    c = trees_of(pool, pool.select(8))
    assert c['lead'] == 8                         # quota is a minimum; merged PUCT still fills the rest from 'lead'
    pool = Pool.from_trees(srcs, tree_quota={'late': 3})
    assert trees_of(pool, pool.select(2)) == {'late': 2}   # quota >= k: the quota takes every slot, no elite


def test_quota_survives_checkpoint(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'late': 3})
    again = Pool.from_dict(pool.to_dict())
    assert again.tree_quota == {'late': 3}
    assert trees_of(again, again.select(8))['late'] == 3
    plain = Pool.from_dict(Pool.from_trees(srcs).to_dict())
    assert plain.tree_quota == {} and 'tree_quota' not in Pool.from_trees(srcs).to_dict()['params']


def test_quota_lineage_and_pending_cap_hold(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'late': 3}, pending_cap=1)
    a = pool.select(8); pool.reserve([p['id'] for p in a])
    b = pool.select(8)
    assert not ({p['id'] for p in a} & {p['id'] for p in b})
    for job in (a, b):
        ids = [p['id'] for p in job]
        for p in job:
            assert not (pool.lineage(p) - {p['id']}) & set(ids)


def test_full_quota_takes_every_slot_from_the_tree(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'late': 8})
    c = trees_of(pool, pool.select(8))
    assert c == {'late': 8}                       # no elite slot from the leading tree


def test_partial_quota_keeps_the_elite_slot(srcs):
    pool = Pool.from_trees(srcs, tree_quota={'late': 5})
    picked = pool.select(8)
    best = max((s for s in pool.states if s['id'] not in pool.initial_ids and (s.get('code') or '').strip()),
               key=lambda s: s['value'])
    assert picked[0]['id'] == best['id'] and trees_of(pool, picked) == {'late': 5, 'lead': 3}
