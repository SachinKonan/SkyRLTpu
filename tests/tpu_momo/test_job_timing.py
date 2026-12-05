"""jobs.jsonl per-parent timestamps (logging only): t_dispatch / t_gen_done / t_graded per parent, aligned with
`parents`, and the job's t_commit. Present whenever an expander reports timing, monotone per parent, absent (row
unchanged) when none does; resume and readers of the old rows are not affected."""
import asyncio
import json
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import httpx

from tpu.momo import backends, cli
from tpu.momo.backends import HttpTinkerExpander, ModelSpec
from tpu.momo.pool import ParentResult
from tpu.momo.runner import TIMING_KEYS, timing_record
from tpu.momo.select import Adapter

from test_v7 import MODELS, Fake, build7, rows_of, sources   # noqa: E402


class Timed(Fake):
    """A v7 model expander whose groups carry timing, as backends._rollout_parent / HttpTinkerExpander set it:
    gemma and muse groups have a generation time, inkling batches (one shim call) do not."""
    async def expand(self, adapter, parents, children):
        t0 = time.time()
        out = await super().expand(adapter, parents, children)
        for i, pr in enumerate(out):
            await asyncio.sleep(0.002)
            gen = None if self.model == 'inkling' else time.time()
            await asyncio.sleep(0.002 * (i + 1))
            pr.timing = dict(t_dispatch=t0, t_gen_done=gen, t_graded=time.time())
        return out


def timed_run(tmp_path, jobs=6, resume=False, name='run'):
    r, log, cfg = build7(sources(tmp_path), jobs, tmp_path, resume=resume, name=name)
    for i, m in enumerate(MODELS):
        r.exp[m] = Timed(m, log, seed=i)
    return r, cfg


def check_row(row):
    n = len(row['parents'])
    assert all(len(row[k]) == n for k in TIMING_KEYS), 'aligned with parents[]'
    for i, model in enumerate(row['models']):
        d, g, e = (row[k][i] for k in TIMING_KEYS)
        assert isinstance(d, float) and isinstance(e, float) and 1.7e9 < d <= e <= row['t_commit'] + 1e-3
        if model == 'inkling':
            assert g is None, 'the shim reports no generation time'
        else:
            assert d <= g <= e, 'dispatch <= generation done <= graded'
    assert max(row['t_graded']) <= row['t_commit'] + 1e-3
    gaps = [row['t_commit'] - t for t in row['t_graded']]
    assert min(gaps) >= -1e-3, 'the straggler gap is computable per parent'


def test_job_rows_carry_monotone_per_parent_timestamps(tmp_path):
    r, cfg = timed_run(tmp_path)
    asyncio.run(r.run())
    rows = rows_of(cfg)
    assert len(rows) == 6
    for row in rows:
        check_row(row)
    assert any(len(set(row['t_graded'])) > 1 for row in rows), 'groups of one job finish at different times'


def test_rows_without_timing_are_exactly_the_old_rows_and_resume_ignores_the_new_fields(tmp_path):
    # no expander reports timing (fakes, older shims): no new key at all
    r, log, cfg = build7(sources(tmp_path), 4, tmp_path, name='plain')
    asyncio.run(r.run())
    assert all(not (set(TIMING_KEYS) | {'t_commit'}) & set(row) for row in rows_of(cfg))
    assert timing_record([ParentResult('p', [])]) == {}
    # a run with timing, stopped after 3 jobs and resumed: the checkpoint holds none of it, the old rows are kept
    # as they are, the resumed jobs get their own
    r, cfg = timed_run(tmp_path, jobs=3, name='t')
    asyncio.run(r.run())
    first = Path(cfg.log_path).read_text()
    ck = json.loads(Path(cfg.checkpoint_path).read_text())
    assert not any(k in json.dumps(ck) for k in ('t_dispatch', 't_gen_done', 't_graded', 't_commit'))
    r2, cfg2 = timed_run(tmp_path, jobs=6, resume=True, name='t')
    assert r2.jobs_done == 3
    assert cli._trim_log(Path(cfg2.log_path), r2.jobs_done) == 0
    asyncio.run(r2.run())
    text = Path(cfg2.log_path).read_text()
    assert text.startswith(first) and len(rows_of(cfg2)) == 6
    for row in rows_of(cfg2):
        check_row(row)
    # an old reader (the fields it knows) reads old and new rows alike
    old_keys = ('job', 'parents', 'valid_per_parent', 'children_per_parent', 'best', 'completed_programs')
    assert all(all(k in row for k in old_keys) for row in rows_of(cfg) + rows_of(cfg2))


def test_rollout_parent_stamps_dispatch_generation_and_grading(monkeypatch):
    """backends._rollout_parent (the farm path): the group's times around the real rollout call."""
    seen = {}

    async def rollout(client, builder, *a, **k):
        seen['before'] = time.time()
        await client.sample_async('prompt', 2)             # phase 1
        await asyncio.sleep(0.01)
        await client.sample_async('prompt', 2)             # phase 2: the last child is generated here
        seen['generated'] = time.time()
        await asyncio.sleep(0.02)                          # grading
        return None

    class Client:
        url = 'http://ingress'

        async def sample_async(self, prompt, n):
            await asyncio.sleep(0.005)
            return ('sampled', prompt, n)
    mods = {
        'ttt_discover': types.ModuleType('ttt_discover'),
        'ttt_discover.tinker_utils': types.ModuleType('ttt_discover.tinker_utils'),
        'ttt_discover.tinker_utils.dataset_builder': SimpleNamespace(
            DatasetConfig=lambda **k: SimpleNamespace(**k),
            SingleProblemDataset=lambda **k: SimpleNamespace(_make_env_group_builder=lambda st, n: None)),
        'ttt_discover.tinker_utils.renderers': SimpleNamespace(get_renderer=lambda *a, **k: None),
        'ttt_discover.tinker_utils.misc_utils': SimpleNamespace(get_tokenizer=lambda *a: None),
        'ttt_discover.tinker_utils.state': SimpleNamespace(state_from_dict=lambda d, state_type=None: d),
        'ttt_discover.rl': types.ModuleType('ttt_discover.rl'),
        'ttt_discover.rl.train': SimpleNamespace(do_group_rollout_and_filter_constant_reward=rollout),
    }
    mods['ttt_discover.tinker_utils'].renderers = mods['ttt_discover.tinker_utils.renderers']
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    spec = ModelSpec(model_name='g', renderer_name='r', env_module='m', env_class='E')
    t0 = time.time()
    res = asyncio.run(backends._rollout_parent(spec, SimpleNamespace(state_type=None), Client(),
                                               {'id': 'p1', 'code': 'x'}, 2, 12))
    t = res.timing
    assert t0 <= t['t_dispatch'] <= seen['before'] and t['t_gen_done'] <= seen['generated'] < t['t_graded']
    assert t['t_dispatch'] < t['t_gen_done'] < t['t_graded'] <= time.time()
    # the clock is transparent: attributes and results of the wrapped client pass through
    clock = backends._GenClock(Client())
    assert clock.url == 'http://ingress' and asyncio.run(clock.sample_async('p', 3)) == ('sampled', 'p', 3)
    assert clock.last_done is not None


def test_inkling_batch_parents_share_the_calls_times(monkeypatch):
    async def shim(request):
        body = json.loads(request.content)
        return httpx.Response(200, json={'children': [[['code', 0.5, None, '']] * body['n']
                                                      for _ in body['parent_states']]})
    real = httpx.AsyncClient

    class Client(real):
        def __init__(self, *a, **k):
            k['transport'] = httpx.MockTransport(shim)
            super().__init__(*a, **k)
    monkeypatch.setattr(httpx, 'AsyncClient', Client)
    exp = HttpTinkerExpander('http://shim:8811')
    t0 = time.time()
    out = asyncio.run(exp.expand(Adapter('ink-s1', 'inkling', 'tinker://x', {'key_name': 'K'}),
                                 [{'id': 'a'}, {'id': 'b'}], 2))
    assert [pr.parent_id for pr in out] == ['a', 'b']
    for pr in out:
        assert pr.timing['t_gen_done'] is None and t0 <= pr.timing['t_dispatch'] <= pr.timing['t_graded']
    rec = timing_record(out)
    assert rec['t_gen_done'] == [None, None] and len(rec['t_dispatch']) == 2 and rec['t_commit'] >= rec['t_graded'][0]
