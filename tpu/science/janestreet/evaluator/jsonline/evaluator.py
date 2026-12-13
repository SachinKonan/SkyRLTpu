"""The evaluator: resident days, tool dispatch, the day loop, the metric.

Runs a candidate's rule over a window of consecutive trading days. Each morning the
rule is handed yesterday -- after yesterday was forecast, with the entries of
channels 1 and 2 that would need unreleased labels physically removed -- and returns
new parameters. Then the six networks forecast today, their channel-0 outputs are
clipped to [-5, 5] and averaged, and the weighted R^2 accumulates.
"""
from __future__ import annotations
import os
import secrets
import select
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

from . import days as D
from . import model as a
from . import wire
from .server import ArchWorker, CandidateError, HandleTable, _scalar3
from .tools_impl import FORWARD_PASS_COST, BACKWARD_PASS_COST, MEMBERS

ARCHS = ('stacked', 'dense')  # GRU-A, GRU-B
CLIP = 5.0


def weighted_sd(y, w):
    y = np.asarray(y, np.float64); w = np.asarray(w, np.float64)
    total = w.sum()
    if not total:
        return None
    mean = (w * y).sum() / total
    return float(np.sqrt(max((w * (y - mean) ** 2).sum() / total, 0.)))


class DayStore:
    """The window's days, plus the host copies of what the rule may see.

    `resident=True` keeps every day on the chip: 33.8 MB each, so 100 days is 3.4 GB
    of the 31 GiB, and the 3-seed backward through the 968-step scan wants ~21 GB of
    that on its own. `resident=False` keeps them in host RAM and stages one day at a
    time, which makes the window length independent of HBM. That costs almost
    nothing: a day is ~3 ms to copy against ~900 ms of compute, and residency only
    ever saved the 26 ms disk read.
    """

    def __init__(self, folder, stats, first, last, capacity, keep_host=True,
                 resident=True):
        self.first = first; self.last = last; self.capacity = capacity
        self.resident = resident
        self.device = {}; self.host = {}; self.raw = {}
        self.tokens = {}; self.by_token = {}
        for day in range(first, last + 1):
            x, m, y, w, ymask = D.daily(folder, day, stats, capacity, mask_cross_day=True)
            if resident:
                self.device[day] = (jnp.asarray(x), jnp.asarray(m), jnp.asarray(y),
                                    jnp.asarray(ymask), jnp.asarray(w))
            else:
                self.raw[day] = (x, m, y, ymask, w)
            if keep_host:
                self.host[day] = (y, ymask, w)
            token = secrets.token_hex(12)       # never date-derived
            self.tokens[day] = token; self.by_token[token] = day
        self._staged = None
        # Weighted s.d. of the scored target on each day: feedback groups a day by how large
        # YESTERDAY's moves were. The first day has no yesterday in the window and needs none:
        # no rule has updated yet that morning, so every rule scores the same on it.
        self.target_sd = {}
        for day in range(first, last + 1):
            if day in self.host:
                y, _, w = self.host[day]
            else:                      # keep_host=False: read the day's labels once more
                _, _, y, w, _ = D.daily(folder, day, stats, capacity, mask_cross_day=True)
            self.target_sd[day] = weighted_sd(y[..., 0], w)

    def arrays(self, day):
        """The day's tensors on the chip, staging it first when not resident."""
        if self.resident:
            return self.device[day]
        if self._staged is not None and self._staged[0] == day:
            return self._staged[1]
        staged = tuple(jnp.asarray(v) for v in self.raw[day])
        self._staged = (day, staged)
        return staged

    def nbytes(self):
        source = self.device if self.resident else self.raw
        return sum(sum(int(np.asarray(v).size) * np.asarray(v).dtype.itemsize
                       for v in t) for t in source.values())

    def hbm_bytes(self):
        return self.nbytes() if self.resident else (
            self.nbytes() // max(len(self.raw), 1))


class CandidateProcess:
    """A CPU-only child running the candidate, spoken to over a socketpair."""

    def __init__(self, source, python=sys.executable, address_space_gib=6,
                 package_root=None):
        parent, child = socket.socketpair()
        root = str(package_root or Path(__file__).resolve().parents[1])
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(('TPU_', 'CLOUD_TPU', 'JAX_COORDINATOR',
                                    'MEGASCALE_', 'LIBTPU'))}
        env.update({'JS_TOOL_FD': str(child.fileno()), 'JAX_PLATFORMS': 'cpu',
                    'PYTHONPATH': root, 'PYTHONHASHSEED': '0',
                    'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1'})
        # -I also ignores PYTHONPATH, so the package root is inserted explicitly.
        bootstrap = (f'import sys; sys.path.insert(0, {root!r}); '
                     'from jsonline.child import main; main()')
        self.process = subprocess.Popen(
            [python, '-I', '-c', bootstrap],
            env=env, pass_fds=(child.fileno(),), cwd=root,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        child.close()
        self.socket = parent
        self.stream = parent.makefile('rwb', buffering=0)
        wire.send(self.stream, {'source': source, 'address_space_gib': address_space_gib})

    def close(self):
        try:
            wire.send(self.stream, {'cmd': 'shutdown'})
        except Exception:
            pass
        try:
            self.process.wait(timeout=5)
        except Exception:
            self.process.kill()
        try:
            return self.process.stdout.read()
        except Exception:
            return ''


class Evaluator:
    def __init__(self, store, workers, handles=None, secret=0, pass_cap=4.0,
                 wall_limit_s=None):
        self.store = store
        self.workers = workers              # dict arch -> ArchWorker
        # `or` would be wrong: an empty HandleTable is falsy because it has __len__.
        self.handles = handles if handles is not None else HandleTable()
        self.secret = secret
        self.pass_cap = pass_cap
        self.wall_limit_s = wall_limit_s
        self.started = None
        self.rpc_seconds = 0.
        self.rpc_calls = 0
        # Diagnostics (validation grades only): how often the built-in clip actually clipped.
        self.diagnostics = False
        self.clip_calls = 0
        self.clip_active = 0

    # ---- tool dispatch ----------------------------------------------------
    def _day_arrays(self, ref, worker):
        if not (isinstance(ref, dict) and '__day__' in ref):
            raise CandidateError('invalid_output',
                                 'expected the `day` object you were given')
        day = self.store.by_token.get(ref['__day__'])
        if day is None:
            raise CandidateError('invalid_output', 'unknown day reference')
        if day > worker.released_through:
            raise CandidateError('invalid_output',
                                 'that day has not been released yet')
        return day, self.store.arrays(day)

    def _day_payload(self, day, worker, pred):
        y, ymask, w = self.store.host[day]
        return {'__dayobj__': {'y': y, 'y_mask': ymask, 'weight': w,
                               'pred': pred, 'token': self.store.tokens[day]}}

    def dispatch(self, op, args, worker):
        t = self.handles
        tools = worker.tools
        if op == 'loss_and_grad':
            params, day_ref, cw, rw, key = args
            p = t.get(params, {'params'}).value
            day, (x, m, y, ymask, w) = self._day_arrays(day_ref, worker)
            cwa = np.asarray(cw, dtype=np.float32).reshape(-1)
            if cwa.shape != (5,) or not np.isfinite(cwa).all():
                raise CandidateError('invalid_output',
                                     'channel_weights must be 5 finite numbers')
            rwa = np.asarray(rw, dtype=np.float32)
            if rwa.shape != (968, self.store.capacity):
                raise CandidateError(
                    'invalid_output',
                    f'row_weights must have shape [968,{self.store.capacity}], got {list(rwa.shape)}')
            if not np.isfinite(rwa).all() or (rwa < 0).any():
                raise CandidateError('invalid_output',
                                     'row_weights must be finite and >= 0')
            use_key = key is not None
            kv = t.get(key, {'key'}).value if use_key else worker.day_key(0)
            worker.charge(BACKWARD_PASS_COST)
            losses, grads, _ = tools.loss_and_grad(
                p, x, m, y, ymask, jnp.asarray(rwa), jnp.asarray(cwa), kv, use_key)
            return [np.asarray(losses, dtype=np.float32), t.put('grads', grads)]
        if op == 'forward':
            params, day_ref = args
            p = t.get(params, {'params'}).value
            _, (x, m, _, _, _) = self._day_arrays(day_ref, worker)
            worker.charge(FORWARD_PASS_COST)
            return np.asarray(tools.forward(p, x, m), dtype=np.float32)
        if op == 'history':
            k, = args
            if not isinstance(k, int) or k < 1 or k > 10:
                raise CandidateError('invalid_output', 'history(k) needs an int 1..10')
            day = worker.released_through - k
            if day < self.store.first:
                return {'__none__': True}
            return self._day_payload(day, worker, worker.predictions[day])
        if op == 'adamw_init':
            p = t.get(args[0], {'params'}).value
            return t.put('state', tools.adamw_init(p))
        if op == 'adamw_step':
            params, grads, state, lr, b1, b2, wd, eps, scale = args
            p = t.get(params, {'params'}).value
            g = t.get(grads, {'grads', 'params'}).value
            s = t.get(state, {'state'}).value
            sc = worker.ones if scale is None else t.get(scale, {'scale', 'grads', 'params'}).value
            q, new_state = tools.adamw_step(
                p, g, s,
                _scalar3(lr, 'lr'), _scalar3(b1, 'b1', 0., 1.), _scalar3(b2, 'b2', 0., 1.),
                _scalar3(wd, 'wd'), _scalar3(eps, 'eps', 0.), sc)
            return [t.put('params', q), t.put('state', new_state)]
        if op == 'group_scale':
            gru, heads, out, branch = args
            return t.put('scale', tools.group_scale(
                worker.initial, gru=gru, heads=heads, out=out, branch=branch))
        if op == 'get_out':
            p = t.get(args[0], {'params'}).value
            w_, b_ = tools.get_out(p)
            return [np.asarray(w_, np.float32), np.asarray(b_, np.float32)]
        if op == 'set_out':
            params, w_, b_ = args
            p = t.get(params, {'params'}).value
            wa = np.asarray(w_, np.float32); ba = np.asarray(b_, np.float32)
            if wa.shape != (MEMBERS, 4, 1) or ba.shape != (MEMBERS, 1):
                raise CandidateError('invalid_output',
                                     f'set_out needs w [{MEMBERS},4,1] and b [{MEMBERS},1]')
            if not (np.isfinite(wa).all() and np.isfinite(ba).all()):
                raise CandidateError('invalid_output', 'set_out got non-finite values')
            return t.put('params', tools.set_out(p, jnp.asarray(wa), jnp.asarray(ba)))
        if op.startswith('tree.'):
            return self._tree_op(op[5:], args, worker)
        raise CandidateError('invalid_output', f'unknown tool {op}')

    _TREE_KINDS = {'params', 'grads', 'scale'}

    def _tree_op(self, name, args, worker):
        t = self.handles; tools = worker.tools
        def tree(ref):
            return t.get(ref, self._TREE_KINDS).value
        def put(value, *refs):
            # A tree built from params is params: tree.lerp(params, initial_params, t)
            # or tree.sub(params, tree.scale(g, lr)) is a legitimate update the prompt
            # advertises, and the adapt return still checks structure, shapes, dtype and
            # finiteness. Tagged 'grads', it could not be returned or passed to forward.
            kind = 'params' if any(t.get(r, self._TREE_KINDS).kind == 'params'
                                   for r in refs) else 'grads'
            return t.put(kind, value)
        if name in ('add', 'sub', 'mul'):
            return put(getattr(tools, name)(tree(args[0]), tree(args[1])), args[0], args[1])
        if name == 'scale':
            return put(tools.scale(tree(args[0]), _scalar3(args[1], 'scale')), args[0])
        if name == 'lerp':
            return put(tools.lerp(tree(args[0]), tree(args[1]), _scalar3(args[2], 't')),
                       args[0], args[1])
        if name in ('zeros_like', 'sign', 'square', 'sqrt'):
            return put(getattr(tools, name)(tree(args[0])), args[0])
        if name == 'clip_by_global_norm':
            limit = _scalar3(args[1], 'max', 0.)
            if self.diagnostics:
                # Same test as the tool's own factor min(1, max / (norm + 1e-6)) < 1.
                norm = np.asarray(tools.global_norm(tree(args[0])), np.float64)
                self.clip_calls += MEMBERS
                self.clip_active += int((norm + 1e-6 > np.asarray(limit, np.float64)).sum())
            return put(tools.clip_by_global_norm(tree(args[0]), limit), args[0])
        if name == 'where':
            cond = np.asarray(args[0]).reshape(-1)
            if cond.shape != (MEMBERS,):
                raise CandidateError('invalid_output',
                                     f'where needs a [{MEMBERS}] condition')
            return put(tools.where(jnp.asarray(cond.astype(bool)), tree(args[1]), tree(args[2])),
                       args[1], args[2])
        if name == 'dot':
            return np.asarray(tools.dot(tree(args[0]), tree(args[1])), np.float32)
        if name == 'global_norm':
            return np.asarray(tools.global_norm(tree(args[0])), np.float32)
        raise CandidateError('invalid_output', f'unknown tree op {name}')

    # ---- serving ----------------------------------------------------------
    def recv(self, child, where=None):
        """The child's next message, waiting no longer than the window's remaining time.

        Checking the clock only between messages is not enough: a rule that spins in
        pure Python never sends one, and an unbounded read would hold this worker
        (and its chip) forever. The child is killed when the run closes it."""
        if self.wall_limit_s:
            remaining = self.wall_limit_s - (time.monotonic() - self.started)
            if remaining <= 0 or not select.select([child.socket], [], [], remaining)[0]:
                raise CandidateError('timeout',
                                     f'window exceeded {self.wall_limit_s:.0f} s',
                                     where=where,
                                     hint='your Python ran without returning; bound loops '
                                          'and keep per-morning work small')
        return wire.recv(child.stream)

    def serve(self, child, command, worker):
        """Issue one command and answer the child's tool calls until it replies."""
        wire.send(child.stream, command)
        while True:
            message = self.recv(child, f'{command.get("cmd")}, {worker.arch}')
            kind = message.get('kind')
            if kind == 'tool':
                t0 = time.perf_counter()
                try:
                    try:
                        value = self.dispatch(message['op'], message['args'], worker)
                    except CandidateError as exc:
                        if not exc.where:
                            exc.where = f"tools.{message['op']}, {worker.arch}"
                        raise
                    except Exception as exc:
                        # Anything else a tool call raises came from what this rule
                        # asked for -- a shape the tool cannot take, a value that
                        # breaks it. Reported raw it escapes as an evaluator fault,
                        # which the farm calls infrastructure and regrades elsewhere,
                        # so a rule that trips it costs grade slots and ends up
                        # dropped rather than scored. Charge it to the rule.
                        # The exception is the device running out of memory, which
                        # the handle budget already charges when a rule causes it:
                        # anything left is the chip's state, not this rule's doing,
                        # and must stay infrastructure so it is regraded, not zeroed.
                        if 'RESOURCE_EXHAUSTED' in str(exc) or 'out of memory' in str(exc).lower():
                            raise
                        raise CandidateError(
                            'invalid_output', f'{type(exc).__name__}: {exc}',
                            where=f"tools.{message['op']}, {worker.arch}",
                            hint='check the shapes, dtypes and values you pass to '
                                 'tools against what the prompt specifies') from exc
                    reply = {'kind': 'ok', 'value': value}
                except CandidateError as exc:
                    # Fatal by construction: the candidate must not be able to
                    # catch a budget or validity error and carry on past it.
                    wire.send(child.stream, {'kind': 'err', 'message': exc.message})
                    raise
                wire.send(child.stream, reply)
                self.rpc_seconds += time.perf_counter() - t0
                self.rpc_calls += 1
                worker.tool_calls += 1
                continue
            if kind == 'error':
                raise CandidateError(
                    'invalid_output',
                    f"{message.get('type')}: {message.get('message')}",
                    where=f"{message.get('phase')}, {worker.arch}")
            if kind in ('result', 'ready'):
                return message
            raise CandidateError('invalid_output', f'unexpected reply {kind}')
