"""Length-prefixed frames over a pipe, with numpy payloads kept out of JSON.

A frame is: 4-byte big-endian header length, a JSON header, then the raw bytes of
each array the header declares. Arrays inside the header are replaced by
{"__arr__": index}. JSON alone would base64 a [968,64] row-weight array on every
tool call; raw payloads keep a call near the 0.1-1 ms round trip the plan assumes.

Only JSON scalars, lists, dicts and declared arrays cross the boundary, so an
untrusted child cannot send pickled objects to the trusted worker.
"""
from __future__ import annotations
import json
import struct
import numpy as np

_ALLOWED_DTYPES = {'float32', 'float64', 'int32', 'int64', 'bool', 'uint8'}


def _encode(obj, arrays):
    if isinstance(obj, np.ndarray):
        if obj.dtype.name not in _ALLOWED_DTYPES:
            raise ValueError(f'array dtype {obj.dtype} is not transferable')
        arrays.append(np.ascontiguousarray(obj))
        return {'__arr__': len(arrays) - 1, 'dtype': obj.dtype.name, 'shape': list(obj.shape)}
    if isinstance(obj, (np.floating, np.integer, np.bool_)):
        return obj.item()
    if isinstance(obj, dict):
        return {str(k): _encode(v, arrays) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        enc = [_encode(v, arrays) for v in obj]
        return {'__tuple__': enc} if isinstance(obj, tuple) else enc
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    raise ValueError(f'cannot transfer object of type {type(obj).__name__}')


def _decode(obj, payloads):
    if isinstance(obj, dict):
        if '__arr__' in obj:
            if obj['dtype'] not in _ALLOWED_DTYPES:
                raise ValueError('bad dtype in frame')
            # A frombuffer view is READ-ONLY, so anything a candidate round-trips
            # through `memory` would come back unwritable and an in-place update
            # would raise "assignment destination is read-only". Hand back a
            # writable copy: ~13 MB a day against ~900 ms of compute.
            return np.frombuffer(payloads[obj['__arr__']],
                                 dtype=obj['dtype']).reshape(obj['shape']).copy()
        if '__tuple__' in obj:
            return tuple(_decode(v, payloads) for v in obj['__tuple__'])
        return {k: _decode(v, payloads) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v, payloads) for v in obj]
    return obj


def send(stream, message):
    arrays = []
    header = json.dumps(_encode(message, arrays)).encode()
    sizes = [a.nbytes for a in arrays]
    stream.write(struct.pack('>I', len(header)))
    stream.write(header)
    stream.write(struct.pack(f'>{len(sizes)}Q', *sizes) if sizes else b'')
    for a in arrays:
        stream.write(memoryview(a).cast('B'))
    stream.flush()


def _read_exactly(stream, n):
    chunks = []
    while n:
        b = stream.read(n)
        if not b:
            raise EOFError('peer closed the pipe')
        chunks.append(b); n -= len(b)
    return b''.join(chunks)


def recv(stream):
    n, = struct.unpack('>I', _read_exactly(stream, 4))
    header = json.loads(_read_exactly(stream, n))
    count = _count_arrays(header)
    sizes = struct.unpack(f'>{count}Q', _read_exactly(stream, 8 * count)) if count else ()
    payloads = [_read_exactly(stream, s) for s in sizes]
    return _decode(header, payloads)


def _count_arrays(obj):
    if isinstance(obj, dict):
        if '__arr__' in obj:
            return 1
        return sum(_count_arrays(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_arrays(v) for v in obj)
    return 0
