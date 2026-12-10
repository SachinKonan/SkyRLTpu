"""The trusted side: handle table, tool dispatch, and the day loop.

The worker owns the chip, the resident day tensors, the six networks' parameters,
the dropout secret and the pass counter. The candidate runs in a separate CPU-only
process and never holds an array it is not allowed to see: params, optimizer state,
gradients and dropout keys cross the pipe as opaque per-grade nonces, and the only
real arrays sent to it are yesterday's (already forecast) day and small results.

Day d's labels are released only after day d has been forecast, and only with the
cross-day entries of channels 1 and 2 removed, so a rule cannot learn from a label
that would not yet exist.
"""
from __future__ import annotations
import secrets
import time
from dataclasses import dataclass, field

import numpy as np
import jax
import jax.numpy as jnp

from . import model as a
from . import days as D
from .tools_impl import ArchTools, FORWARD_PASS_COST, BACKWARD_PASS_COST, MEMBERS


class CandidateError(Exception):
    """A fault attributable to the candidate: fails the run with reward 0."""

    def __init__(self, status, message, where='', hint=''):
        super().__init__(message)
        self.status = status; self.message = message
        self.where = where; self.hint = hint


@dataclass
class Handle:
    kind: str
    value: object
    nbytes: int = 0
    read_only: bool = False


class HandleTable:
    """Opaque per-grade nonces. Never date-derived, so a handle carries no clock."""

    def __init__(self, byte_budget=None):
        self._by_id: dict[str, Handle] = {}
        # Handles made during a morning are only dropped by retain() at its end, so a
        # rule that keeps calling tools can pin unbounded HBM. Past the chip's capacity
        # the allocator does not fail fast: it thrashes, and the worker stops answering
        # until the client's own timeout fires, which costs a whole grade slot and is
        # reported as an infrastructure fault rather than as this rule's own cost.
        self._byte_budget = byte_budget

    def put(self, kind, value, read_only=False):
        nonce = secrets.token_hex(12)
        nbytes = sum(int(np.asarray(x).size) * 4
                     for x in jax.tree_util.tree_leaves(value)) if kind != 'opaque' else 0
        if self._byte_budget and self.device_bytes() + nbytes > self._byte_budget:
            raise CandidateError(
                'resource_exceeded',
                f'tool results still in use are {(self.device_bytes() + nbytes) / 2 ** 30:.1f} GiB; '
                f'limit {self._byte_budget / 2 ** 30:.1f} GiB',
                hint='keep fewer intermediate results alive in one morning: reuse or '
                     'overwrite them instead of building a long chain of tool calls')
        self._by_id[nonce] = Handle(kind, value, nbytes, read_only)
        return {'__handle__': nonce}

    def get(self, ref, kinds=None):
        if not (isinstance(ref, dict) and '__handle__' in ref):
            raise CandidateError('invalid_output',
                                 'expected a tools handle, got a plain value',
                                 hint='pass handles returned by tools, not numpy arrays')
        h = self._by_id.get(ref['__handle__'])
        if h is None:
            raise CandidateError('invalid_output', 'unknown or expired handle')
        if kinds and h.kind not in kinds:
            raise CandidateError('invalid_output',
                                 f'handle of kind {h.kind} used where {kinds} was expected')
        return h

    def size_of(self, ref):
        return self.get(ref).nbytes

    def retain(self, *roots):
        """Drop every handle not reachable from `roots`, freeing its device arrays.

        Without this the table pins ~450 MB of HBM per architecture per morning
        (params, initial, grads, the three AdamW moments, the new params), which
        exhausts a 31 GiB chip after a handful of days once the backward pass
        through the 968-step scan asks for its own ~21 GB.
        """
        keep = set()

        def walk(obj):
            if isinstance(obj, dict):
                if '__handle__' in obj:
                    keep.add(obj['__handle__']); return
                for v in obj.values():
                    walk(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk(v)
        for r in roots:
            walk(r)
        for key in [k for k in self._by_id if k not in keep]:
            del self._by_id[key]

    def __len__(self):
        return len(self._by_id)

    def device_bytes(self):
        return sum(h.nbytes for h in self._by_id.values())


def _scalar3(value, name, lo=None, hi=None):
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0:
        arr = np.full((MEMBERS,), float(arr), np.float32)
    if arr.shape != (MEMBERS,):
        raise CandidateError('invalid_output',
                             f'{name} must be a float or a [{MEMBERS}] array, got shape {arr.shape}')
    if not np.isfinite(arr).all():
        raise CandidateError('invalid_output', f'{name} is not finite')
    if lo is not None and (arr < lo).any():
        raise CandidateError('invalid_output', f'{name} must be >= {lo}')
    if hi is not None and (arr > hi).any():
        raise CandidateError('invalid_output', f'{name} must be <= {hi}')
    return jnp.asarray(arr)


class ArchWorker:
    """One architecture's three networks, their tools, and their pass budget."""

    def __init__(self, arch, params_list, capacity, secret, pass_cap=4.0,
                 max_memory_ratio=3.0):
        if len(params_list) != MEMBERS:
            raise ValueError(f'expected {MEMBERS} members')
        self.arch = arch
        self.cfg = D.configuration(arch, 0)
        self.tools = ArchTools(arch, self.cfg, capacity)
        self.capacity = capacity
        self.initial = jax.tree_util.tree_map(
            lambda *xs: jnp.stack(xs), *params_list)
        self.params = self.initial
        self.signature = self.tools.structure_signature(self.initial)
        self.param_bytes = sum(int(x.size) * 4
                               for x in jax.tree_util.tree_leaves(self.initial))
        self.ones = self.tools.ones_scale(self.initial)
        self._secret = secret
        self.pass_cap = pass_cap
        self.max_memory_bytes = int(max_memory_ratio * self.param_bytes)
        self.passes_this_morning = 0.
        self.passes = []
        self.tool_seconds = 0.
        self.tool_calls = 0
        # Day d's labels exist for the rule only once day d has been forecast.
        self.released_through = -1
        self.predictions = {}

    def day_key(self, day):
        """Dropout keys live only in the worker; the child gets an opaque handle."""
        return jnp.stack([jax.random.fold_in(
            jax.random.fold_in(jax.random.PRNGKey(self._secret), day), i)
            for i in range(MEMBERS)])

    def charge(self, cost):
        self.passes_this_morning += cost
        if self.passes_this_morning > self.pass_cap + 1e-9:
            raise CandidateError(
                'resource_exceeded',
                f'requested {self.passes_this_morning:.2f} passes; '
                f'limit {self.pass_cap} per network per morning',
                hint='replay fewer days, use 1 step per replayed day, or refit the '
                     'combiner from day.pred (free)')

    def start_morning(self):
        self.passes.append(self.passes_this_morning)
        self.passes_this_morning = 0.

    def check_params(self, params):
        """Structure, shapes, dtypes and finiteness of what the rule returned."""
        if self.tools.structure_signature(params) != self.signature:
            raise CandidateError(
                'invalid_output',
                'returned parameters do not match the structure, shapes or dtype '
                'of the parameters you were given', where=f'adapt return, {self.arch}')
        bad = [int(jnp.sum(~jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(params)]
        if sum(bad):
            raise CandidateError(
                'invalid_output',
                f'{sum(bad)} non-finite values in the returned parameters',
                where=f'adapt return, {self.arch}',
                hint='clip gradients or updates, bound lr, or anchor to initial_params')
        return params

    def precompile(self, day_arrays):
        """Compile every program once, so no candidate ever pays compile time."""
        x, m, y, ymask, w = day_arrays
        t0 = time.perf_counter()
        cw = jnp.zeros((5,), jnp.float32).at[0].set(1.)
        key = self.day_key(0)
        losses, grads, out = self.tools.loss_and_grad(
            self.params, x, m, y, ymask, w, cw, key, True)
        self.tools.loss_and_grad(self.params, x, m, y, ymask, w, cw, key, False)
        self.tools.forward(self.params, x, m)
        state = self.tools.adamw_init(self.params)
        one = jnp.ones((MEMBERS,), jnp.float32)
        self.tools.adamw_step(self.params, grads, state, one, one, one, one, one, self.ones)
        self.tools.global_norm(grads); self.tools.dot(grads, grads)
        self.tools.add(grads, grads); self.tools.sub(grads, grads)
        self.tools.scale(grads, one); self.tools.mul(grads, grads)
        self.tools.lerp(grads, grads, one); self.tools.zeros_like(grads)
        self.tools.sign(grads); self.tools.square(grads); self.tools.sqrt(grads)
        self.tools.clip_by_global_norm(grads, one)
        self.tools.where(jnp.ones((MEMBERS,), bool), grads, grads)
        w_, b_ = self.tools.get_out(self.params)
        self.tools.set_out(self.params, w_, b_)
        jax.block_until_ready((losses, out))
        return time.perf_counter() - t0
