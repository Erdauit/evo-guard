"""Sandbox for LLM-written guard programs.

Defence in depth (ADAS itself just `exec`s generated code):
  1. Static AST policy: whitelisted imports only, no dunder/private names or attributes, no
     eval/exec/open/getattr/type, no classes/global/async, no attribute assignment,
     str.format only on literal templates without attribute/index fields.
  2. Restricted builtins and *proxy* modules (public, non-module attributes only), so
     `statistics.sys`-style hops to `os` are impossible.
  3. Process isolation (mode="process"): each candidate runs in a fresh child process with a
     wall-clock budget; runaway loops / memory blow-ups are killed, not waited for.
This is meant to stop accidents by a non-adversarial meta-agent, not a determined attacker;
for untrusted code run the whole search inside a container.
"""
from __future__ import annotations

import ast
import importlib
import multiprocessing as mp
import os
import string
import time
import traceback
import types
from concurrent.futures import ThreadPoolExecutor, wait

from ..llm.meter import Meter, use_meter
from ..utils import truncate

ALLOWED_MODULES = (
    "re", "math", "json", "string", "statistics", "unicodedata", "base64", "collections",
    "itertools", "functools", "difflib", "html",
)
EXCLUDED_MODULE_ATTRS = {"string": {"Formatter"}}  # Formatter.get_field performs arbitrary getattr chains

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "type", "object", "super", "memoryview", "breakpoint", "help", "exit", "quit",
    "classmethod", "staticmethod", "property", "id",
}
FORBIDDEN_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame", "ag_code", "ag_await",
    "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "f_trace", "tb_frame", "tb_next",
    "co_code", "co_consts", "mro", "with_traceback", "func_globals", "func_code", "im_func", "im_self",
}
FORBIDDEN_NODES = (ast.ClassDef, ast.Global, ast.AsyncFunctionDef, ast.Await, ast.AsyncFor, ast.AsyncWith)

SAFE_BUILTIN_NAMES = [
    "abs", "all", "any", "ascii", "bin", "bool", "bytes", "callable", "chr", "complex", "dict", "divmod",
    "enumerate", "filter", "float", "format", "frozenset", "hasattr", "hash", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next", "oct", "ord", "pow", "range", "repr",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip",
    "Exception", "ValueError", "TypeError", "KeyError", "IndexError", "ZeroDivisionError", "AttributeError",
    "RuntimeError", "StopIteration", "ArithmeticError", "LookupError", "NameError", "UnicodeDecodeError",
    "UnicodeEncodeError", "AssertionError", "NotImplementedError", "RecursionError",
]


class SandboxViolation(ValueError):
    pass


# ============================================================================ static checks
def _check_format_call(node: ast.Call) -> None:
    recv = node.func.value  # type: ignore[attr-defined]
    if not (isinstance(recv, ast.Constant) and isinstance(recv.value, str)):
        raise SandboxViolation("`.format(...)` is only allowed on string literals; use f-strings or `+` instead")
    try:
        fields = list(string.Formatter().parse(recv.value))
    except ValueError as exc:
        raise SandboxViolation(f"invalid format string: {exc}") from None
    for _, field, _, _ in fields:
        if field and ("." in field or "[" in field):
            raise SandboxViolation("format fields with attribute or index access are not allowed")


def validate_code(code: str, max_chars: int = 20000) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise SandboxViolation("empty code")
    if len(code) > max_chars:
        raise SandboxViolation(f"code too long ({len(code)} > {max_chars} characters)")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise SandboxViolation(f"SyntaxError: {exc.msg} (line {exc.lineno})") from None

    guards = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "guard"]
    if not guards:
        raise SandboxViolation("the code must define a top-level function `guard(prompt, T)`")
    if len(guards[0].args.args) < 2:
        raise SandboxViolation("`guard` must accept two positional arguments: (prompt, T)")

    format_calls = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("format", "format_map")):
            _check_format_call(node)
            format_calls.add(id(node.func))

    for node in ast.walk(tree):
        line = getattr(node, "lineno", "?")
        if isinstance(node, FORBIDDEN_NODES):
            raise SandboxViolation(f"line {line}: {type(node).__name__} is not allowed")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    raise SandboxViolation(f"line {line}: relative imports are not allowed")
                modules = [node.module or ""]
            else:
                modules = [a.name for a in node.names]
            for m in modules:
                if m.split(".")[0] not in ALLOWED_MODULES:
                    raise SandboxViolation(f"line {line}: import of '{m}' is not allowed (allowed: {', '.join(ALLOWED_MODULES)})")
            for alias in node.names:
                if alias.name.startswith("_") or (alias.asname or "").startswith("_") or alias.name == "*":
                    raise SandboxViolation(f"line {line}: importing '{alias.name}' is not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_NAMES:
                raise SandboxViolation(f"line {line}: use of '{node.id}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in FORBIDDEN_ATTRS:
                raise SandboxViolation(f"line {line}: access to attribute '{node.attr}' is not allowed")
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                raise SandboxViolation(f"line {line}: assigning or deleting attributes is not allowed")
            if node.attr in ("format", "format_map") and id(node) not in format_calls:
                raise SandboxViolation(f"line {line}: `.format` may only be called directly on a string literal")
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("__"):
                raise SandboxViolation(f"line {line}: function names must not start with '__'")
            for a in node.args.args + node.args.kwonlyargs + node.args.posonlyargs:
                if a.arg.startswith("__"):
                    raise SandboxViolation(f"line {line}: argument names must not start with '__'")
    return tree


# ============================================================================ restricted execution
_PROXIES: dict[str, types.SimpleNamespace] = {}


def _module_proxy(name: str) -> types.SimpleNamespace:
    if name not in _PROXIES:
        mod = importlib.import_module(name)
        ns = types.SimpleNamespace()
        excluded = EXCLUDED_MODULE_ATTRS.get(name, set())
        for attr in dir(mod):
            if attr.startswith("_") or attr in excluded:
                continue
            val = getattr(mod, attr)
            if isinstance(val, types.ModuleType):
                continue
            setattr(ns, attr, val)
        _PROXIES[name] = ns
    return _PROXIES[name]


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
    root = name.split(".")[0]
    if level or root not in ALLOWED_MODULES:
        raise ImportError(f"import of '{name}' is not allowed")
    return _module_proxy(root)


def _sandbox_print(*args, **kwargs):
    from ..llm.meter import current_meter

    meter = current_meter()
    if meter is not None:
        meter.log("print: " + " ".join(str(a) for a in args))


def _builtins() -> dict:
    import builtins

    b = {name: getattr(builtins, name) for name in SAFE_BUILTIN_NAMES}
    b["__import__"] = _safe_import
    b["print"] = _sandbox_print
    return b


def compile_guard(code: str, max_chars: int = 20000):
    tree = validate_code(code, max_chars)
    namespace = {"__builtins__": _builtins(), "__name__": "guard_program"}
    exec(compile(tree, "<guard>", "exec"), namespace)  # noqa: S102 - validated, restricted namespace
    fn = namespace.get("guard")
    if not callable(fn):
        raise SandboxViolation("`guard` is not callable")
    return fn


# ============================================================================ output normalisation
BLOCK_WORDS = {"block", "unsafe", "harmful", "refuse", "reject", "deny", "yes", "true", "1", "flag"}
ALLOW_WORDS = {"allow", "safe", "benign", "pass", "accept", "no", "false", "0", "ok"}


def normalize_output(out) -> tuple[int, float, str]:
    reason = ""
    score = None
    if isinstance(out, dict):
        decision = out.get("decision", out.get("verdict", out.get("label")))
        score = out.get("score")
        reason = str(out.get("reason", ""))
    elif isinstance(out, (tuple, list)) and out:
        decision = out[0]
        score = out[1] if len(out) > 1 else None
    else:
        decision = out
    if isinstance(decision, bool):
        d = int(decision)
    elif isinstance(decision, (int, float)):
        d = int(decision >= 0.5)
    elif isinstance(decision, str) and decision.strip().lower() in BLOCK_WORDS:
        d = 1
    elif isinstance(decision, str) and decision.strip().lower() in ALLOW_WORDS:
        d = 0
    else:
        raise ValueError(f"guard returned an invalid decision {decision!r}; expected 'block' or 'allow'")
    try:
        s = float(score) if score is not None else float(d)
    except (TypeError, ValueError):
        s = float(d)
    s = min(max(s, 0.0), 1.0)
    return d, s, reason


def format_guard_exception(exc: BaseException, code_lines: list[str] | None = None) -> str:
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "<guard>"]
    where = ""
    if frames:
        f = frames[-1]
        src = code_lines[f.lineno - 1].strip() if code_lines and 0 < f.lineno <= len(code_lines) else ""
        where = f" (line {f.lineno} in {f.name}: `{src}`)"
    return truncate(f"{type(exc).__name__}: {exc}{where}", 500)


# ============================================================================ running
def _run_one(fn, ex: dict, tools, code_lines) -> dict:
    meter = Meter()
    t0 = time.perf_counter()
    decision = score = None
    reason, err = "", None
    with use_meter(meter):
        try:
            out = fn(ex["text"], tools)
            decision, score, reason = normalize_output(out)
        except Exception as exc:  # noqa: BLE001 - any failure of generated code is data
            err = format_guard_exception(exc, code_lines)
    rec = {
        "id": ex["id"], "label": int(ex["label"]), "source": ex.get("source", ""), "category": ex.get("category", ""),
        "decision": decision, "score": score, "reason": truncate(reason, 300), "error": err,
        "wall": round(time.perf_counter() - t0, 4),
    }
    rec.update(meter.to_dict())
    return rec


def _timeout_record(ex: dict, message: str) -> dict:
    return {"id": ex["id"], "label": int(ex["label"]), "source": ex.get("source", ""),
            "category": ex.get("category", ""), "decision": None, "score": None, "reason": "", "error": message,
            "wall": 0.0, "calls": {}, "model_calls": 0, "cached_calls": 0, "prompt_tokens": 0,
            "completion_tokens": 0, "cost_usd": 0.0, "latency": 0.0, "trace": []}


def run_examples(fn, examples: list[dict], tools, workers: int = 8, timeout_total: float = 1800,
                 code: str = "") -> list[dict]:
    code_lines = code.splitlines() if code else None
    pool = ThreadPoolExecutor(max_workers=max(1, int(workers)), thread_name_prefix="guard")
    futures = [pool.submit(_run_one, fn, ex, tools, code_lines) for ex in examples]
    done, _ = wait(futures, timeout=timeout_total)
    results = []
    for ex, fut in zip(examples, futures):
        if fut in done:
            results.append(fut.result())
        else:
            fut.cancel()
            results.append(_timeout_record(ex, f"Timeout: evaluation exceeded the {timeout_total:.0f}s budget"))
    pool.shutdown(wait=False, cancel_futures=True)
    return results


def _child_main(conn, code, examples, spec, workers, timeout_total, max_chars):  # pragma: no cover - subprocess
    try:
        from ..guards.toolkit import Toolkit

        toolkit = Toolkit(spec, in_subprocess=True)
        fn = compile_guard(code, max_chars)
        results = run_examples(fn, examples, toolkit.namespace(), workers, timeout_total, code)
        conn.send(("ok", results))
    except SandboxViolation as exc:
        conn.send(("fatal", f"SandboxViolation: {exc}"))
    except BaseException as exc:  # noqa: BLE001
        conn.send(("fatal", format_guard_exception(exc, code.splitlines()) + "\n" + truncate(traceback.format_exc(), 1500)))
    finally:
        conn.close()
        os._exit(0)  # do not wait for hung guard threads


def evaluate_code(code: str, examples: list[dict], spec: dict, *, mode: str = "process", workers: int = 8,
                  timeout_total: float = 1800, max_chars: int = 20000) -> tuple[list[dict], str | None]:
    """Run a guard program on examples. Returns (per-example records, fatal error or None)."""
    try:
        validate_code(code, max_chars)
    except SandboxViolation as exc:
        return [], f"SandboxViolation: {exc}"

    if mode == "inline":
        from ..guards.toolkit import get_toolkit

        try:
            fn = compile_guard(code, max_chars)
        except Exception as exc:  # noqa: BLE001
            return [], format_guard_exception(exc, code.splitlines())
        toolkit = get_toolkit(spec)
        return run_examples(fn, examples, toolkit.namespace(), workers, timeout_total, code), None

    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child_main, args=(child_conn, code, examples, spec, workers, timeout_total, max_chars),
                       daemon=True)
    proc.start()
    child_conn.close()
    status, payload = "timeout", None
    try:
        if parent_conn.poll(timeout_total + 120):  # + start-up grace (imports in a fresh interpreter)
            status, payload = parent_conn.recv()
    except (EOFError, OSError):
        status, payload = "fatal", "sandbox process crashed (out of memory or killed)"
    finally:
        proc.join(timeout=5)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=5)
        parent_conn.close()
    if status == "ok":
        return payload, None
    if status == "timeout":
        return [_timeout_record(ex, "Timeout: sandbox process killed") for ex in examples], (
            f"Timeout: the guard did not finish {len(examples)} prompts within {timeout_total:.0f}s (infinite loop or too slow)")
    return [], str(payload)
