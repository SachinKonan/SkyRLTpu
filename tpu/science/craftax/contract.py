"""Craftax candidate contract: constants, the static (AST-only) check and seed parsing. No jax import, so the
client env can check sources without touching a TPU runtime."""
from __future__ import annotations

import ast

HARNESS_VERSION = "craftax-harness-v2"
TOTAL = 1_000_000
WINDOW = 100_000
MAX_REWARD = 22.0
NUM_ACTIONS = 17
E_MENU = (32, 48, 64)
T_MENU = (32, 64, 96, 128)
MAX_SOURCE_CHARS = 8_500   # user 12-22: Jane Street-style program cap, raised from 8,000
MAX_CONST_ELEMS = 1_000_000
MAX_METRICS = 32
REQUIRED = ("init", "actor_view", "act", "update")
ALLOWED_IMPORTS = {"jax", "flax", "optax", "chex", "math", "functools", "typing", "numpy"}
# Builtins a program may never name. Module names are NOT here (12-22 sweep: `upd, os = TX.update(...)` is an ordinary
# variable); the import check blocks the modules themselves, and MODULE_NAMES still blocks `from x import os`.
BANNED_NAMES = {"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "dir",
                "breakpoint", "getattr", "setattr", "delattr", "hasattr", "memoryview"}
MODULE_NAMES = {"os", "sys", "subprocess", "socket", "pickle", "shutil", "pathlib", "importlib", "builtins", "craftax",
                "gymnax", "harness", "input"}
# Attribute names that are also ordinary names (list.extend, self.core = nn.GRUCell(...), self.config, self.io): banned only on
# a chain rooted at an imported module or a name bound to one (jax.config, jax.extend, jax.core, flax.core, ...).
# (mirrors ZAP 109c4b79; file/IO, callback and frame attributes stay banned everywhere, incl. ndarray.dump)
MODULE_ONLY_ATTRS = {"extend", "core", "config", "experimental", "lib", "io", "training", "sleep", "tracing", "testing"}
# NamedTuple methods: the only private attributes a program may use.
PUBLIC_UNDERSCORE_ATTRS = {"_replace", "_asdict", "_fields"}
BANNED_ATTRS = {"pure_callback", "io_callback", "callback", "host_callback", "debug", "experimental",
                "custom_batching", "custom_vmap", "custom_transpose", "while_loop", "fori_loop", "config",
                "interpreters", "extend", "lib", "core", "profiler", "distributed", "dlpack", "load", "save", "savez",
                "savez_compressed", "fromfile", "tofile", "memmap", "loadtxt", "savetxt", "genfromtxt", "ctypeslib",
                "fromregex", "open_memmap", "read_array", "npyio", "checkpoints", "serialization", "GFile", "dump",
                "io", "training", "sleep", "testing",
                "DataSource", "tracing", "monitoring", "sharding", "export", "stages", "set_printoptions", "seterr",
                # module objects reachable as attributes of allowed modules (e.g. dataclasses.sys), frame/introspection
                "sys", "os", "builtins", "importlib", "modules", "subprocess", "inspect", "ctypes", "gc", "weakref",
                "attrgetter", "methodcaller", "get_type_hints", "update_wrapper", "wraps", "WRAPPER_ASSIGNMENTS", "f_globals", "f_back", "f_locals", "tb_frame", "gi_frame", "cr_frame"}
BANNED_PRIMITIVE_SUBSTR = ("callback", "custom_vmap", "debug", "infeed", "outfeed", "while", "io_", "print")
SAFE_BUILTINS = ("abs all any bool bytes callable chr dict divmod enumerate filter float format frozenset hash int "
                 "isinstance issubclass iter len list map max min next object ord pow property range repr "
                 "reversed round set slice sorted staticmethod classmethod str sum super tuple type zip complex "
                 "Exception ValueError TypeError KeyError IndexError AssertionError NotImplementedError "
                 "RuntimeError ArithmeticError ZeroDivisionError StopIteration AttributeError True False None "
                 "NotImplemented Ellipsis").split()
POOLS = {"search": 11, "val": 22, "test": 33}
POOL_MAX_INDEX = 100_000


class CandidateError(Exception):
    def __init__(self, status, message, phase=None):
        super().__init__(message)
        self.status, self.message, self.phase = status, message, phase


# ----------------------------------------------------------------------------- static checks
def static_check(src: str):
    """(config, None) or (None, message). Pure AST: nothing from the candidate runs."""
    if len(src) > MAX_SOURCE_CHARS:
        return None, f"source is {len(src):,} characters; the limit is {MAX_SOURCE_CHARS:,}. Shorten the program"
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return None, f"syntax error at line {e.lineno}: {e.msg}"
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {(a.asname or a.name).split(".")[0] for a in node.names}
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

    # Strings that cannot reach code: docstrings / bare string statements, and "__main__" in `__name__ == "__main__"`
    # (the module is loaded under another name, so that block never runs).
    inert = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            inert.add(id(node.value))
        elif (isinstance(node, ast.Compare) and isinstance(node.left, ast.Name) and node.left.id == "__name__"
              and len(node.comparators) == 1 and isinstance(node.comparators[0], ast.Constant)
              and node.comparators[0].value == "__main__"):
            inert.add(id(node.comparators[0]))

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", "?")
        targets = (node.targets if isinstance(node, ast.Assign) else [node.target]
                   if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else node.targets
                   if isinstance(node, ast.Delete) else [])
        for t in targets:
            if isinstance(t, (ast.Attribute, ast.Subscript)) and root(t) in imported:
                return None, f"line {ln}: modifying the imported module '{root(t)}' is not allowed"
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom) and node.level:
                return None, f"line {ln}: relative imports are not allowed"
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                parts = n.split(".")
                if parts[0] not in ALLOWED_IMPORTS:
                    return None, f"line {ln}: import of '{n}' is not allowed (allowed: {sorted(ALLOWED_IMPORTS)})"
                if any(p in BANNED_ATTRS or p.startswith("_") for p in parts):
                    return None, f"line {ln}: '{n}' is not allowed"
            if isinstance(node, ast.ImportFrom):
                for a in node.names:
                    if (a.name in BANNED_ATTRS or a.name in BANNED_NAMES or a.name in MODULE_NAMES
                            or a.name.startswith("_") or a.name == "*"):
                        return None, f"line {ln}: importing '{a.name}' is not allowed"
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return None, f"line {ln}: '{node.id}' is not allowed"
        elif isinstance(node, ast.Attribute):
            a = node.attr
            if a.startswith("__") or (a in BANNED_ATTRS and (a not in MODULE_ONLY_ATTRS or root(node) in imported)):
                return None, f"line {ln}: '.{a}' is not allowed"
            if (a.startswith("_") and a not in PUBLIC_UNDERSCORE_ATTRS
                    and not (isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"))):
                return None, f"line {ln}: private attribute '.{a}' is not allowed"
        elif (isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value
              and id(node) not in inert):
            return None, f"line {ln}: strings containing '__' are not allowed"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            return None, f"line {ln}: global/nonlocal statements are not allowed"
    # A module object may only be used as `module.attr` or aliased by plain assignment (tracked above), never passed
    # around (f(jax), [jax], return jax): otherwise `def f(m): m.config...` would dodge the MODULE_ONLY_ATTRS rule.
    modules = {(a.asname or a.name).split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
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
        if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in modules and id(n) not in ok_bare):
            return None, f"line {n.lineno}: the module '{n.id}' can only be used as {n.id}.<name>"
    defs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    missing = [r for r in REQUIRED if r not in defs]
    if missing:
        return None, f"missing top-level function(s): {', '.join(missing)}"
    cfg = None
    for n in tree.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CONFIG" for t in n.targets):
            try:
                if isinstance(n.value, ast.Call) and getattr(n.value.func, "id", "") == "dict" and not n.value.args:
                    cfg = {k.arg: ast.literal_eval(k.value) for k in n.value.keywords}
                else:
                    cfg = ast.literal_eval(n.value)
            except Exception:
                return None, "CONFIG must be a literal, e.g. CONFIG = dict(num_envs=48, rollout_len=96)"
    if not isinstance(cfg, dict):
        return None, "define CONFIG = dict(num_envs=..., rollout_len=...) at top level"
    E, T = cfg.get("num_envs"), cfg.get("rollout_len")
    if type(E) is not int or type(T) is not int or E not in E_MENU or T not in T_MENU:
        return None, f"CONFIG num_envs must be an int in {E_MENU} and rollout_len an int in {T_MENU}; got {E!r}, {T!r}"
    return dict(num_envs=E, rollout_len=T), None


def parse_seeds(s):
    out = []
    for part in str(s).split(","):
        a, sep, b = part.partition("-")
        lo = int(a)
        hi = int(b) if sep else lo
        if hi < lo:
            raise ValueError(f"reversed seed range {part}")
        out += list(range(lo, hi + 1))
    if not out or len(set(out)) != len(out) or min(out) < 0 or max(out) >= POOL_MAX_INDEX:
        raise ValueError(f"seeds must be unique integers in [0, {POOL_MAX_INDEX}); got {s}")
    return out


