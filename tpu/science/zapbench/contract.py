"""ZAPBench candidate contract: the static (AST-only) check. No jax or numpy import, so the client env can check
sources without a TPU runtime. Mirrors tpu/science/craftax/contract.py; the ZAPBench program needs no jaxpr limits
(it receives only the inputs; the targets live in another process) but must not reach files, the network,
other processes or interpreter internals."""
from __future__ import annotations

import ast

from .settings import MAX_SOURCE_CHARS

HARNESS_VERSION = 'zapbench-harness-v1'
REQUIRED = ('forecast',)
ALLOWED_IMPORTS = {'jax', 'flax', 'optax', 'chex', 'numpy', 'math', 'functools', 'typing', 'time', 'itertools',
                   'collections', 'dataclasses'}
# Builtins that reach files, code or interpreter state (module names such as os/sys are NOT banned as plain variable
# names: importing them is already impossible (ALLOWED_IMPORTS), and e.g. `os` is a common optimizer-state name).
BANNED_NAMES = {'open', 'exec', 'eval', 'compile', '__import__', 'globals', 'locals', 'vars', 'dir', 'breakpoint',
                'getattr', 'setattr', 'delattr', 'memoryview'}
# Attributes banned ANYWHERE (whatever object they hang off): file and IO paths, callbacks out of the trace,
# interpreter/frame introspection, module objects reachable through allowed modules.
BANNED_ATTRS = {'pure_callback', 'io_callback', 'callback', 'host_callback', 'interpreters', 'extend', 'distributed',
                'dlpack', 'profiler', 'monitoring', 'export', 'stages',
                'load', 'save', 'savez', 'savez_compressed', 'fromfile', 'tofile', 'memmap', 'loadtxt', 'savetxt',
                'genfromtxt', 'fromregex', 'DataSource', 'ctypeslib', 'f2py', 'distutils', 'open_memmap', 'read_array',
                'npyio', 'GFile', 'gfile', 'checkpoints', 'serialization', 'dump', 'dumps',   # ndarray.dump writes a pickle FILE
                'sys', 'os', 'builtins', 'importlib', 'modules', 'subprocess', 'inspect', 'ctypes', 'gc', 'weakref',
                'attrgetter', 'methodcaller', 'get_type_hints', 'update_wrapper', 'f_globals', 'f_back', 'f_locals',
                'tb_frame', 'gi_frame', 'cr_frame', 'f_code', 'co_code'}
# Attributes banned only when the chain starts at an imported module (np.lib.format, jax.experimental, time.sleep,
# jax.config); legitimate uses hang off other objects or deeper paths (np.lib.stride_tricks is reached through a
# from-import). 'training' is NOT here (flax.training.train_state on any root; flax.training.checkpoints is banned via
# 'checkpoints'). Every file path below them is in BANNED_ATTRS.
MODULE_ROOTED_ATTRS = {'experimental', 'lib', 'io', 'sleep', 'config', 'tracing',
                       'set_printoptions', 'seterr', 'core', 'testing'}
PRIVATE_OK = {'_replace', '_asdict', '_fields', '_make'}      # namedtuple API
# Never from-imported under these names (`from x import os`); as plain variable names they are fine.
MODULE_NAMES = {'os', 'sys', 'subprocess', 'socket', 'pickle', 'shutil', 'pathlib', 'importlib', 'builtins', 'harness',
                'input', 'gc', 'inspect', 'ctypes', 'threading', 'multiprocessing', 'signal', 'resource'}
SAFE_BUILTINS = ('abs all any bool bytes callable chr dict divmod enumerate filter float format frozenset hash int '
                 'isinstance issubclass iter len list map max min next object ord pow print property range repr '
                 'reversed round set slice sorted staticmethod classmethod str sum super tuple type zip complex '
                 'hasattr Exception ValueError TypeError KeyError IndexError AssertionError NotImplementedError '
                 'RuntimeError ArithmeticError ZeroDivisionError StopIteration AttributeError FloatingPointError '
                 'True False None NotImplemented Ellipsis').split()


class CandidateError(Exception):
    def __init__(self, status, message, phase=None):
        super().__init__(message)
        self.status, self.message, self.phase = status, message, phase


def static_check(src: str):
    """(None, None) if the source may run, else (None, message). Pure AST: nothing from the candidate runs."""
    if len(src) > MAX_SOURCE_CHARS:
        return None, f'source is {len(src):,} characters; the limit is {MAX_SOURCE_CHARS:,}. Shorten the program'
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return None, f'syntax error at line {e.lineno}: {e.msg}'
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {(a.asname or a.name).split('.')[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported |= {a.asname or a.name for a in node.names}
    for _ in range(3):   # names bound to a module (x = jnp, y = x.numpy) count as the module
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                r = node.value
                while isinstance(r, (ast.Attribute, ast.Subscript)):
                    r = r.value
                if isinstance(r, ast.Name) and r.id in imported:
                    imported |= {t.id for t in node.targets if isinstance(t, ast.Name)}

    def root(n):
        while isinstance(n, (ast.Attribute, ast.Subscript)):
            n = n.value
        return n.id if isinstance(n, ast.Name) else None

    docstrings = {id(b[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                  for b in [n.body] if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant)
                  and isinstance(b[0].value.value, str)}
    for node in ast.walk(tree):
        ln = getattr(node, 'lineno', '?')
        targets = (node.targets if isinstance(node, ast.Assign) else [node.target]
                   if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else node.targets
                   if isinstance(node, ast.Delete) else [])
        for t in targets:
            if isinstance(t, (ast.Attribute, ast.Subscript)) and root(t) in imported:
                return None, f"line {ln}: modifying the imported module '{root(t)}' is not allowed"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                return None, f'line {ln}: relative imports are not allowed'
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or '']
            for n in names:
                parts = n.split('.')
                if parts[0] not in ALLOWED_IMPORTS:
                    return None, f"line {ln}: import of '{n}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
                if any(p in BANNED_ATTRS or p.startswith('_') for p in parts) or (
                        len(parts) > 1 and parts[1] in MODULE_ROOTED_ATTRS and parts[1] != 'lib'):
                    return None, f"line {ln}: '{n}' is not allowed"
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if (a.name in BANNED_ATTRS or a.name in BANNED_NAMES or a.name in MODULE_NAMES
                            or a.name.startswith('_') or a.name == '*'):
                        return None, f"line {ln}: importing '{a.name}' is not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return None, f"line {ln}: '{node.id}' is not allowed"
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith('__') or a in BANNED_ATTRS:
                return None, f"line {ln}: '.{a}' is not allowed"
            if a in MODULE_ROOTED_ATTRS and root(node) in imported:
                return None, f"line {ln}: '{root(node)}...{a}' is not allowed"
            if a.startswith('_') and a not in PRIVATE_OK and not (
                    isinstance(node.value, ast.Name) and node.value.id in ('self', 'cls')):
                return None, f"line {ln}: private attribute '.{a}' is not allowed"
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str) and '__' in node.value
              and id(node) not in docstrings and node.value != '__main__'):
            return None, f"line {ln}: strings containing '__' are not allowed"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return None, f'line {ln}: global/nonlocal statements are not allowed'
    # A module object may only be used as `module.attr` or aliased by plain assignment, never passed around (f(jax),
    # [jax], return jax): otherwise `def f(m): return m.config` would dodge the module-rooted rule (as Craftax bb6af83f).
    modules = {(a.asname or a.name).split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    for _ in range(3):
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in modules:
                modules |= {t.id for t in n.targets if isinstance(t, ast.Name)}
    ok_bare = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            ok_bare.add(id(n.value))
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Name):
            ok_bare.add(id(n.value))
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in modules and id(n) not in ok_bare:
            return None, f"line {n.lineno}: the module '{n.id}' can only be used as {n.id}.<name>"
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [r for r in REQUIRED if r not in defs]
    if missing:
        return None, f"missing top-level function(s): {', '.join(missing)}"
    return None, None
