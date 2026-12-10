"""The candidate's process: CPU only, no accelerator, no libtpu, handles only.

This runs `init_memory` and `adapt` from the candidate's source. Everything the
rule touches that lives on the chip -- params, optimizer state, gradients, dropout
keys, scale trees -- is a `Handle`, an opaque nonce with no arithmetic of its own,
so reflection in here finds no future label and no clock. Yesterday's `day` arrives
as real NumPy, because the rule is allowed to see it.

Tools are RPCs over a socketpair, not over stdout, so a candidate's `print` cannot
corrupt the protocol. Its stdout is captured separately and may be excerpted into
the feedback.
"""
from __future__ import annotations
import builtins
import math
import os
import resource
import socket
import sys
import types

import numpy as np

from . import wire

ALLOWED_MODULES = {'numpy', 'math'}
FORWARD_COST = 0.35


class Handle:
    """An opaque reference to something that stays on the accelerator."""
    __slots__ = ('_ref',)

    def __init__(self, ref):
        self._ref = ref

    def __repr__(self):
        return '<handle>'

    __str__ = __repr__

    def __bool__(self):
        return True

    def __len__(self):
        raise TypeError('a handle has no length; pass it to tools')

    def __iter__(self):
        raise TypeError('a handle is not iterable; pass it to tools')


class Day:
    """Yesterday, with the entries that would need unreleased labels removed."""
    __slots__ = ('y', 'y_mask', 'weight', 'pred', '_token')

    def __init__(self, y, y_mask, weight, pred, token):
        self.y = y; self.y_mask = y_mask; self.weight = weight
        self.pred = pred; self._token = token


class ToolError(Exception):
    pass


class _Tree:
    def __init__(self, call):
        self._call = call

    def add(self, a, b): return self._call('tree.add', [a, b])
    def sub(self, a, b): return self._call('tree.sub', [a, b])
    def scale(self, a, s): return self._call('tree.scale', [a, s])
    def mul(self, a, b): return self._call('tree.mul', [a, b])
    def lerp(self, a, b, t): return self._call('tree.lerp', [a, b, t])
    def zeros_like(self, a): return self._call('tree.zeros_like', [a])
    def sign(self, a): return self._call('tree.sign', [a])
    def square(self, a): return self._call('tree.square', [a])
    def sqrt(self, a): return self._call('tree.sqrt', [a])
    def dot(self, a, b): return self._call('tree.dot', [a, b])
    def global_norm(self, a): return self._call('tree.global_norm', [a])
    def clip_by_global_norm(self, a, max): return self._call('tree.clip_by_global_norm', [a, max])
    def where(self, cond, a, b): return self._call('tree.where', [cond, a, b])


class Tools:
    def __init__(self, call, initial_params):
        self._call = call
        self.tree = _Tree(call)
        self.initial_params = initial_params

    def loss_and_grad(self, params, day, channel_weights, row_weights, key=None):
        return self._call('loss_and_grad', [params, day, channel_weights, row_weights, key])

    def forward(self, params, day):
        return self._call('forward', [params, day])

    def history(self, k):
        return self._call('history', [k])

    def adamw_init(self, params):
        return self._call('adamw_init', [params])

    def adamw_step(self, params, grads, state, lr, b1=0.9, b2=0.999, wd=0.0,
                   eps=1e-8, scale=None):
        return self._call('adamw_step', [params, grads, state, lr, b1, b2, wd, eps, scale])

    def group_scale(self, gru=1., heads=1., out=1., branch=(1., 1., 1., 1.)):
        return self._call('group_scale', [gru, heads, out, list(branch)])

    def get_out(self, params):
        return self._call('get_out', [params])

    def set_out(self, params, w, b):
        return self._call('set_out', [params, w, b])


def _marshal(obj):
    if isinstance(obj, Handle):
        return obj._ref
    if isinstance(obj, Day):
        return {'__day__': obj._token}
    if isinstance(obj, dict):
        return {str(k): _marshal(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_marshal(v) for v in obj)
    if isinstance(obj, list):
        return [_marshal(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.astype(np.float32) if obj.dtype.kind == 'f' else obj
    return obj


def _unmarshal(obj):
    if isinstance(obj, dict):
        if '__handle__' in obj:
            return Handle(obj)
        if '__day__' in obj:
            raise ToolError('a day cannot be rebuilt here')
        if '__tuple__' in obj:
            return tuple(_unmarshal(v) for v in obj['__tuple__'])
        if '__dayobj__' in obj:
            d = obj['__dayobj__']
            return Day(d['y'], d['y_mask'], d['weight'], d['pred'], d['token'])
        if '__none__' in obj:
            return None
        return {k: _unmarshal(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_unmarshal(v) for v in obj)
    return obj


def _restricted_builtins():
    safe = {k: getattr(builtins, k) for k in dir(builtins)
            if k not in {'open', 'input', 'exec', 'eval', 'compile', 'breakpoint',
                         'help', 'exit', 'quit', 'memoryview', 'globals', 'vars'}}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split('.')[0]
        if root not in ALLOWED_MODULES:
            raise ImportError(f'only {sorted(ALLOWED_MODULES)} may be imported')
        return builtins.__import__(name, globals, locals, fromlist, level)
    safe['__import__'] = guarded_import
    return safe


def _limits(address_space_gib=6):
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
    try:
        cap = int(address_space_gib * 2 ** 30)
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))
    except (ValueError, OSError):
        pass


def main():
    fd = int(os.environ['JS_TOOL_FD'])
    sock = socket.socket(fileno=fd)
    stream = sock.makefile('rwb', buffering=0)
    setup = wire.recv(stream)
    _limits(setup.get('address_space_gib', 6))

    def call(op, args):
        wire.send(stream, {'kind': 'tool', 'op': op, 'args': _marshal(args)})
        reply = wire.recv(stream)
        if reply.get('kind') != 'ok':
            raise ToolError(reply.get('message', 'tool call failed'))
        return _unmarshal(reply['value'])

    namespace = {'__name__': 'candidate', '__builtins__': _restricted_builtins(),
                 'np': np, 'numpy': np, 'math': math}
    try:
        code = compile(setup['source'], '<candidate>', 'exec')
        exec(code, namespace)
    except BaseException as exc:
        wire.send(stream, {'kind': 'error', 'phase': 'import',
                           'type': type(exc).__name__, 'message': str(exc)[:2000]})
        return
    missing = [n for n in ('init_memory', 'adapt') if not callable(namespace.get(n))]
    if missing:
        wire.send(stream, {'kind': 'error', 'phase': 'import', 'type': 'MissingFunction',
                           'message': f'source does not define {", ".join(missing)}'})
        return
    wire.send(stream, {'kind': 'ready'})

    while True:
        try:
            command = wire.recv(stream)
        except EOFError:
            return
        name = command.get('cmd')
        if name == 'shutdown':
            return
        try:
            tools = Tools(call, Handle(command['initial_params']))
            if name == 'init_memory':
                value = namespace['init_memory'](Handle(command['params']), tools)
                wire.send(stream, {'kind': 'result', 'memory': _marshal(value)})
            elif name == 'adapt':
                day = _unmarshal(command['day'])
                params, memory = namespace['adapt'](
                    Handle(command['params']), _unmarshal(command['memory']),
                    day, tools, Handle(command['key']))
                wire.send(stream, {'kind': 'result', 'params': _marshal(params),
                                   'memory': _marshal(memory)})
            else:
                raise ToolError(f'unknown command {name}')
        except BaseException as exc:
            import traceback
            wire.send(stream, {'kind': 'error', 'phase': name,
                               'type': type(exc).__name__, 'message': str(exc)[:2000],
                               'traceback': traceback.format_exc()[-1500:]})


if __name__ == '__main__':
    main()
