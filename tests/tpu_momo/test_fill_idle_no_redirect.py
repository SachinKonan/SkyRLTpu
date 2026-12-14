"""fill_idle_no_redirect: a listed model's picks are never redrawn to another model."""
import collections
from types import SimpleNamespace

from tpu.momo.runner import MomoRunner


class Sel:
    def __init__(self, picks):
        self.picks, self.calls = list(picks), []

    def choose(self, tree, allowed_models=None):
        self.calls.append(allowed_models)
        if allowed_models is not None:
            return SimpleNamespace(model=sorted(allowed_models)[0])
        return SimpleNamespace(model=self.picks.pop(0))


def stub(picks, keep, healthy, waiting):
    r = SimpleNamespace(cfg=SimpleNamespace(fill_idle_no_redirect=frozenset(keep)), sel=Sel(picks),
                        pool=SimpleNamespace(tree={'p1': 't', 'p2': 't'}))
    r._fill_quota = lambda: {'gemma': 2, 'qwen': 2, 'inkling': 2}
    r._waiting_by_model = lambda: collections.Counter(waiting)
    r._healthy = lambda: set(healthy)
    return r


P = [{'id': 'p1'}, {'id': 'p2'}]


def test_inkling_pick_stands_in_backoff_when_it_has_room():
    # inkling unhealthy (backoff) but below its quota: its picks stay inkling, no redraw
    r = stub(['inkling', 'inkling'], {'inkling'}, {'gemma', 'qwen'}, {})
    adapters, redraw = MomoRunner._draw_fill_idle(r, P)
    assert [a.model for a in adapters] == ['inkling', 'inkling'] and redraw == [False, False]


def test_inkling_pick_stands_even_when_no_model_is_healthy():
    r = stub(['inkling', 'inkling'], {'inkling'}, set(), {})
    adapters, redraw = MomoRunner._draw_fill_idle(r, P)
    assert [a.model for a in adapters] == ['inkling', 'inkling']


def test_inkling_at_quota_holds_the_draw_instead_of_redirecting():
    # inkling's waiting slots full: the job is not drawn now (None), never redrawn to gemma/qwen
    r = stub(['inkling'], {'inkling'}, {'gemma', 'qwen', 'inkling'}, {'inkling': 2})
    assert MomoRunner._draw_fill_idle(r, P) is None
    assert r.sel.calls == [None]                       # one unrestricted draw, no restricted redraw


def test_inkling_quota_counts_the_slots_this_job_takes():
    # one slot of room: the first parent takes it, the second inkling pick holds the job
    r = stub(['inkling', 'inkling'], {'inkling'}, {'gemma', 'qwen', 'inkling'}, {'inkling': 1})
    assert MomoRunner._draw_fill_idle(r, P) is None
    # a gemma pick for the second parent is fine
    r = stub(['inkling', 'gemma'], {'inkling'}, {'gemma', 'qwen', 'inkling'}, {'inkling': 1})
    adapters, redraw = MomoRunner._draw_fill_idle(r, P)
    assert [a.model for a in adapters] == ['inkling', 'gemma'] and redraw == [False, False]


def test_other_models_still_redraw_and_default_is_unchanged():
    r = stub(['gemma', 'inkling'], {'inkling'}, {'qwen', 'inkling'}, {})   # gemma in backoff -> redrawn
    adapters, redraw = MomoRunner._draw_fill_idle(r, P)
    assert [a.model for a in adapters] == ['inkling', 'inkling'] or adapters[0].model in ('qwen', 'inkling')
    assert redraw == [True, False]
    r = stub(['inkling', 'gemma'], (), {'gemma', 'qwen'}, {})              # no key: inkling (backoff) is redrawn
    adapters, redraw = MomoRunner._draw_fill_idle(r, P)
    assert adapters[0].model == 'gemma' and redraw == [True, False]
    r = stub(['inkling'], (), set(), {})                                   # no key, no room: nothing drawn, no RNG use
    assert MomoRunner._draw_fill_idle(r, P) is None and r.sel.calls == []
