"""TreeAdapterSelector prior strength per cell (MOMO v7 no-warmup): optional k_own (an adapter on a tree of its own
model) / k_off (every other cell), v6's pair. Absent, both equal k and the selector is the v7 one bit for bit (draws,
posteriors, checkpoint form). The checkpoint and the spec carry the new fields and refuse a mismatch."""
import json
import random

import pytest

from tpu.momo import cli
from tpu.momo.select import TS_FORMAT, Adapter, TreeAdapterSelector

from test_cli import block   # noqa: E402,F401  (same directory; `block` is a fixture)
from test_v7 import v7_spec   # noqa: E402

MODELS = ('gemma', 'muse', 'inkling')
HP = {'gemma': 0.4863, 'muse': 0.3014, 'inkling': 0.5865}         # AHC b1
TREES = {f'{m}-s{s}': m for m in MODELS for s in (1, 2, 3)}


def adapters():
    return [Adapter(f'{m}-s{s}-a12', m, f'/tars/{m}{s}.tar') for m in MODELS for s in (1, 2, 3)]


def selector(seed=0, **kw):
    return TreeAdapterSelector(adapters(), HP, TREES, seed=seed, **kw)


class V7Reference:
    """The v7 selector's arithmetic as it was before k_own / k_off (f17fc212), written out again: one k."""
    def __init__(self, ads, k, rho, gamma, pool_share, seed):
        self.ads, self.k, self.rho, self.gamma, self.pool_share = ads, k, rho, gamma, pool_share
        self.rng, self.rec = random.Random(seed), {}

    def mu0(self, t, a):
        return HP[TREES[t]] * (1.0 if a.model == TREES[t] else self.rho)

    def posterior(self, t, a):
        W = sum(v[0] for (_, n), v in self.rec.items() if n == a.name)
        N = sum(v[1] for (_, n), v in self.rec.items() if n == a.name)
        mbar = sum(self.mu0(x, a) for x in TREES) / len(TREES)
        pm = (self.k * mbar + W) / (self.k + N)
        lam = self.pool_share * N / (N + self.k)
        mu = (1.0 - lam) * self.mu0(t, a) + lam * pm
        w, n = self.rec.get((t, a.name), (0.0, 0.0))
        return self.k * mu + w, self.k * (1.0 - mu) + (n - w)

    def choose(self, t):
        best, best_draw = None, float('-inf')
        for a in self.ads:
            d = self.rng.betavariate(*self.posterior(t, a))
            if d > best_draw:
                best, best_draw = a, d
        return best

    def record(self, t, a, win):
        r = self.rec.setdefault((t, a.name), [0.0, 0.0])
        r[0], r[1] = r[0] * self.gamma + float(win), r[1] * self.gamma + 1.0


def play(sel, steps=400, seed=7):
    """A fixed stream of (tree, outcome) decisions: the adapters drawn and every posterior at the end."""
    rng = random.Random(seed)
    trees, picks = list(TREES), []
    for _ in range(steps):
        t = rng.choice(trees)
        a = sel.choose(t)
        sel.record(t, a, rng.random() < 0.3)
        picks.append(a.name)
    ads = sel.adapters if hasattr(sel, 'adapters') else sel.ads
    return picks, [sel.posterior(t, a) for t in trees for a in ads]


# ---------------------------------------------------------------- absent = the v7 selector, exactly

@pytest.mark.parametrize('k', [4.0, 0.1, 7.3])
def test_without_k_own_k_off_the_selector_is_the_v7_one_bit_for_bit(k):
    ref = play(V7Reference(adapters(), k, 0.5, 0.9, 1.0, seed=3))
    default = selector(seed=3, k=k)
    assert play(default) == ref, 'same draws, same posteriors (exact floats)'
    assert play(selector(seed=3, k=k, k_own=k, k_off=k)) == ref, 'both given equal to k: the same'
    assert play(selector(seed=3, k=99.0, k_own=k, k_off=k)) == ref, 'k is only the default of a missing one'
    d = default.to_dict()
    assert d['k'] == k and 'k_own' not in d and 'k_off' not in d, 'the checkpoint keeps its v7 form'
    assert sorted(d) == sorted(['format', 'cells', 'raw', 'home_prior', 'rho', 'k', 'gamma', 'pool_share',
                                'tree_owner', 'adapters'])
    assert default.k_own == default.k_off == k and not default.split_k


def test_a_v7_checkpoint_resumes_on_the_new_code_and_draws_on_identically():
    a = selector(seed=11)
    play(a, steps=120)
    saved = json.loads(json.dumps(a.to_dict()))
    assert saved['format'] == TS_FORMAT and saved['k'] == 4.0
    b = selector(seed=11)
    b.load(saved)
    assert b.rec == a.rec and b.raw == a.raw
    a.rng, b.rng = random.Random(5), random.Random(5)
    assert [a.choose(t).name for t in TREES for _ in range(20)] == [b.choose(t).name for t in TREES for _ in range(20)]


# ---------------------------------------------------------------- k_own / k_off

def test_strength_is_k_own_on_own_model_trees_and_k_off_elsewhere():
    s = selector(k_own=10.0, k_off=4.0)
    by = {a.name: a for a in s.adapters}
    g, m = by['gemma-s1-a12'], by['muse-s2-a12']
    assert s.strength('gemma-s3', g) == 10.0, 'own MODEL, any seed of it (not only the own seed)'
    assert s.strength('muse-s1', g) == 4.0 and s.strength('inkling-s2', g) == 4.0
    assert s.strength('muse-s2', m) == 10.0 and s.strength('gemma-s1', m) == 4.0
    assert s.strength('not-a-tree-of-this-block', g) == 4.0
    # fresh cells: Beta(k * mu0, k * (1 - mu0)) with v6's strengths and the v7 means
    for tree, ad, k, mu in [('gemma-s2', g, 10.0, HP['gemma']), ('muse-s1', g, 4.0, 0.5 * HP['muse']),
                            ('muse-s3', m, 10.0, HP['muse']), ('inkling-s1', m, 4.0, 0.5 * HP['inkling'])]:
        a, b = s.posterior(tree, ad)
        assert a + b == pytest.approx(k) and a / (a + b) == pytest.approx(mu)
    assert s.pooled_strength(g) == pytest.approx((3 * 10.0 + 6 * 4.0) / 9)


def test_evidence_moves_an_own_cell_less_than_an_other_cell_and_pooling_uses_the_mean_strength():
    s = selector(k_own=10.0, k_off=4.0, gamma=1.0, pool_share=0.0)        # no pooling: the cell alone
    g = s.by_name['gemma-s1-a12']
    for _ in range(6):
        s.record('gemma-s1', g, False)
        s.record('muse-s1', g, False)
    own, off = s.posterior('gemma-s1', g), s.posterior('muse-s1', g)
    assert sum(own) == pytest.approx(16.0) and sum(off) == pytest.approx(10.0)
    assert own[0] == pytest.approx(10.0 * HP['gemma']) and off[0] == pytest.approx(4.0 * 0.5 * HP['muse'])
    assert s.mean('gemma-s1', g) == pytest.approx(HP['gemma'] * 10 / 16)
    assert s.mean('muse-s1', g) == pytest.approx(0.5 * HP['muse'] * 4 / 10)
    # pooling (pool_share 1): lam and the pooled mean use kbar = mean strength over the block's trees
    p = selector(k_own=10.0, k_off=4.0, gamma=1.0, pool_share=1.0)
    g = p.by_name['gemma-s1-a12']
    for _ in range(12):
        p.record('muse-s1', g, False)
    kbar = 6.0
    mbar = sum(p.mu0(t, g) for t in TREES) / len(TREES)
    pm, n = p.pooled(g)
    assert n == 12 and pm == pytest.approx(kbar * mbar / (kbar + 12))
    lam = 12 / (12 + kbar)
    assert p.prior_mean('gemma-s2', g) == pytest.approx((1 - lam) * HP['gemma'] + lam * pm)
    a, b = p.posterior('gemma-s2', g)                      # an untried own-model cell: strength k_own, pulled-down mean
    assert a + b == pytest.approx(10.0) and a / (a + b) == pytest.approx(p.prior_mean('gemma-s2', g))


def test_only_one_of_them_given_the_other_is_k():
    s = selector(k=4.0, k_own=10.0)
    assert (s.k_own, s.k_off) == (10.0, 4.0) and s.split_k
    assert selector(k=6.0, k_off=2.0).to_dict() | {'cells': {}, 'raw': {}} == \
        selector(k_own=6.0, k_off=2.0).to_dict() | {'cells': {}, 'raw': {}}
    for bad in (dict(k_own=0.0), dict(k_off=-1.0), dict(k_own=float('inf')), dict(k_off=float('nan'))):
        with pytest.raises(ValueError, match='k_own > 0, k_off > 0'):
            selector(**bad)


def test_split_strengths_change_the_draws():
    assert play(selector(seed=3, k_own=10.0, k_off=4.0))[0] != play(selector(seed=3))[0]


# ---------------------------------------------------------------- checkpoint compatibility

def test_checkpoint_carries_k_own_k_off_and_a_mismatch_is_refused():
    a = selector(seed=2, k_own=10.0, k_off=4.0)
    play(a, steps=60)
    d = json.loads(json.dumps(a.to_dict()))
    assert (d['k_own'], d['k_off']) == (10.0, 4.0) and 'k' not in d
    b = selector(seed=2, k_own=10.0, k_off=4.0)
    b.load(d)
    assert b.rec == a.rec and b.to_dict() == a.to_dict()
    selector(k=4.0, k_own=10.0).load(d)                    # the same strengths, written the other way
    for other in (selector(), selector(k_own=10.0, k_off=8.0), selector(k_own=20.0, k_off=4.0), selector(k=10.0)):
        with pytest.raises(ValueError, match=r"another \['k \(k_own / k_off\)'\]"):
            other.load(d)
    v7 = selector(seed=2)                                  # a v7 (single k) checkpoint ...
    play(v7, steps=30)
    old = json.loads(json.dumps(v7.to_dict()))
    with pytest.raises(ValueError, match='k_own / k_off'):
        selector(k_own=10.0, k_off=4.0).load(old)          # ... is refused by a k_own / k_off spec
    selector(k_own=4.0, k_off=4.0).load(old)               # ... and taken by the same strengths in either spelling
    with pytest.raises(ValueError, match='k_own / k_off'):
        selector(k=5.0).load(old)


# ---------------------------------------------------------------- spec

def nw_spec(spec):
    s = v7_spec(spec)
    s.pop('tree_schedule')                                 # no warm-up: merged pool from job 1
    s['selection'].pop('k')
    s['selection'].update(k_own=10, k_off=4)
    return s


def test_spec_takes_k_own_k_off_and_resume_refuses_another_strength(block, capsys):
    spec, write = block
    s = nw_spec(spec)
    assert cli.load_spec(write(s))['selection']['k_own'] == 10
    assert cli.main([write(s), '--validate-only', '--static']) == 0
    for mutate, msg in [
            (lambda d: d['selection'].update(k=4), 'not all three'),
            (lambda d: d['selection'].update(k_own=0), 'k_own must be a finite positive number'),
            (lambda d: d['selection'].update(k_off=-2), 'k_off must be a finite positive number'),
            (lambda d: d['selection'].update(k_own=True), 'k_own must be a finite positive number')]:
        bad = json.loads(json.dumps(s))
        mutate(bad)
        with pytest.raises(cli.SpecError, match=msg):
            cli.load_spec(write(bad, 'bad.json'))
    runner, _ = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert (runner.sel.k_own, runner.sel.k_off) == (10.0, 4.0) and runner.sched is None, 'phase C from job 1'
    runner.out_dir_lock.close()
    assert cli.main([write(s), '--dry-run']) == 0
    ck = json.loads((__import__('pathlib').Path(s['out_dir']) / 'checkpoint.json').read_text())
    assert (ck['records']['k_own'], ck['records']['k_off']) == (10.0, 4.0) and 'k' not in ck['records']
    # resume with another strength (or the v7 single k) is refused; with the same spec it is not
    for change in (dict(k_own=20), dict(k_off=8)):
        other = json.loads(json.dumps(s))
        other['selection'].update(change)
        with pytest.raises(cli.SpecError, match='resume'):
            cli.build(cli.load_spec(write(other, 'other.json')), dry_run=True, resume=True)
    single = json.loads(json.dumps(s))
    single['selection'] = dict(v7_spec(spec)['selection'])
    with pytest.raises(cli.SpecError, match='resume'):
        cli.build(cli.load_spec(write(single, 'single.json')), dry_run=True, resume=True)
    runner, _ = cli.build(cli.load_spec(write(s)), dry_run=True, resume=True)
    runner.out_dir_lock.close()


# ---------------------------------------------------------------- off_prior: the off-model prior mean (MOMO v8)

def test_off_prior_model_uses_the_guest_models_own_home_rate():
    s = selector(k_own=10.0, k_off=4.0, off_prior='model')
    g, m, i = (s.by_name[f'{x}-s1-a12'] for x in MODELS)
    # on a MUSE tree: the guests start at rho x THEIR home rate (v6), Muse at its own
    assert s.mu0('muse-s2', i) == pytest.approx(0.5 * 0.5865)
    assert s.mu0('muse-s2', g) == pytest.approx(0.5 * 0.4863)
    assert s.mu0('muse-s2', m) == pytest.approx(0.3014)
    assert s.mu0('gemma-s1', m) == pytest.approx(0.5 * 0.3014) and s.mu0('gemma-s1', g) == pytest.approx(0.4863)
    assert s.mu0('not-a-tree', i) == pytest.approx(0.5 * 0.5865)
    for tree, ad, k, mu in [('muse-s2', i, 4.0, 0.5 * 0.5865), ('muse-s2', g, 4.0, 0.5 * 0.4863),
                            ('muse-s2', m, 10.0, 0.3014)]:
        a, b = s.posterior(tree, ad)                       # fresh cells: strengths unchanged, the new means
        assert a + b == pytest.approx(k) and a / (a + b) == pytest.approx(mu)
    # the default ('owner', v7): rho x the TREE owner's rate for every guest
    v7 = selector(k_own=10.0, k_off=4.0)
    assert v7.off_prior == 'owner' and v7.mu0('muse-s2', i) == v7.mu0('muse-s2', g) == pytest.approx(0.5 * 0.3014)
    assert v7.mu0('muse-s2', m) == s.mu0('muse-s2', m), 'own-model cells are the same in both'
    # the pooled term is still the mean of the cell means (3 own trees, 6 guest trees at the guest's own rate)
    assert s.pooled(i)[0] == pytest.approx((3 * 0.5865 + 6 * 0.5 * 0.5865) / 9)
    with pytest.raises(ValueError, match='off_prior'):
        selector(off_prior='writer')


def test_off_prior_default_is_bit_identical_and_a_mismatch_is_refused_on_resume():
    assert play(selector(seed=3, off_prior='owner')) == play(V7Reference(adapters(), 4.0, 0.5, 0.9, 1.0, seed=3))
    assert 'off_prior' not in selector().to_dict(), "'owner' keeps the v7 checkpoint form"
    assert play(selector(seed=3, off_prior='model'))[0] != play(selector(seed=3))[0]
    a = selector(seed=2, k_own=10.0, k_off=4.0, off_prior='model')
    play(a, steps=40)
    d = json.loads(json.dumps(a.to_dict()))
    assert d['off_prior'] == 'model'
    b = selector(seed=2, k_own=10.0, k_off=4.0, off_prior='model')
    b.load(d)
    assert b.rec == a.rec
    with pytest.raises(ValueError, match=r"another \['off_prior'\]"):
        selector(k_own=10.0, k_off=4.0).load(d)            # a v8 checkpoint into an 'owner' spec
    old = json.loads(json.dumps(selector(k_own=10.0, k_off=4.0).to_dict()))
    with pytest.raises(ValueError, match='off_prior'):
        selector(k_own=10.0, k_off=4.0, off_prior='model').load(old)   # and the other way round


def test_spec_off_prior(block):
    spec, write = block
    s = nw_spec(spec)
    s['selection']['off_prior'] = 'model'
    assert cli.main([write(s), '--validate-only', '--static']) == 0
    runner, _ = cli.build(cli.load_spec(write(s)), dry_run=True)
    assert runner.sel.off_prior == 'model'
    runner.out_dir_lock.close()
    assert cli.main([write(s), '--dry-run']) == 0
    other = json.loads(json.dumps(s))
    other['selection'].pop('off_prior')
    with pytest.raises(cli.SpecError, match='resume'):
        cli.build(cli.load_spec(write(other, 'other.json')), dry_run=True, resume=True)
    bad = json.loads(json.dumps(s))
    bad['selection']['off_prior'] = 'writer'
    with pytest.raises(cli.SpecError, match='off_prior'):
        cli.load_spec(write(bad, 'bad.json'))
    table = json.loads(json.dumps(spec))
    table['selection']['off_prior'] = 'model'
    with pytest.raises(cli.SpecError, match='unknown keys'):
        cli.load_spec(write(table, 'table.json'))
