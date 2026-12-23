"""Read-only AST architecture audit for the Streamlit UI entrypoint.

This audit never imports or executes ``app.py``.  It records a small, stable
architecture baseline and checks that import-time code does not start a runner
or make external API/network/download calls.  Function bodies are intentionally
excluded from the startup scan: an inactive helper is not an import-time side
effect, while a call made by module-level code is a boundary violation.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import re
from typing import Any, Iterable


AUDIT_SCHEMA = "ui-architecture-audit-v1"
ROUTE_MARKERS = (
    "rcwa_surrogate",
    "ml_surrogate",
    "lorentz_fano_fallback",
    "far_field_postprocessing",
    "fp_tmm",
    "dual_ml_surrogate",
    "invalid_geometry",
    "benchmark",
    "not_registered",
)
NETWORK_IMPORTS = {"requests", "httpx", "urllib", "openai", "aiohttp"}
NETWORK_CALL_MARKERS = (
    "urlopen", "requests.", "httpx.", "openai.", "urllib.",
    "hf_hub_download", "download_url", "deepseek", "openrouter",
)
RUNNER_CALL_MARKERS = (
    "subprocess", "popen", "os.system", "create_subprocess", "runner",
    "launch_runner", "start_runner", "run_runner",
)


def _error_reason(exc: BaseException) -> str:
    """Return a stable reason without embedding machine-specific paths."""
    message = str(exc).replace("\\", "/")
    if ":" in message and "line" in message.lower():
        message = message.split(":", 1)[-1].strip()
    return f"{type(exc).__name__}: {message}"


def _safe_target(root: Path, target: Path) -> tuple[Path | None, str | None]:
    root = root.resolve()
    candidate = target if target.is_absolute() else root / target
    try:
        resolved = candidate.resolve()
        resolved.relative_to(root)
    except Exception:
        return None, "path_outside_root"
    return resolved, None


def _literal(tree: ast.AST, name: str) -> Any:
    for node in ast.walk(tree):
        value: ast.expr | None = None
        target: ast.expr | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if isinstance(target, ast.Name) and target.id == name and value is not None:
            return ast.literal_eval(value)
    raise ValueError(f"literal {name!r} not found")


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _startup_nodes(statements: Iterable[ast.stmt]) -> Iterable[ast.AST]:
    """Yield executable/import nodes while skipping function/class bodies."""
    for statement in statements:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        yield statement
        children: list[ast.stmt] = []
        if isinstance(statement, ast.Try):
            children.extend(statement.body)
            children.extend(statement.orelse)
            children.extend(statement.finalbody)
            for handler in statement.handlers:
                children.extend(handler.body)
        elif isinstance(statement, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith)):
            children.extend(getattr(statement, "body", ()))
            children.extend(getattr(statement, "orelse", ()))
        yield from _startup_nodes(children)


def _startup_boundary(tree: ast.Module) -> dict[str, Any]:
    forbidden_calls: set[str] = set()
    runner_calls: set[str] = set()
    forbidden_imports: set[str] = set()
    llm_imports: set[str] = set()
    for statement in _startup_nodes(tree.body):
        # A startup statement such as ``requests.get(...)`` is represented as
        # Expr/Assign rather than Call. Walk its expression, while ignoring a
        # nested helper definition if one is present inside a control block.
        nodes = []
        pending = [statement]
        while pending:
            node = pending.pop()
            if node is not statement and isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            nodes.append(node)
            pending.extend(ast.iter_child_nodes(node))
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_name = alias.name.split(".", 1)[0].lower()
                    if root_name in NETWORK_IMPORTS:
                        forbidden_imports.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                module = (node.module or "").lower()
                root_name = module.split(".", 1)[0]
                if root_name in NETWORK_IMPORTS:
                    forbidden_imports.add(module)
                if "deepseek" in module or "openrouter" in module:
                    llm_imports.add(module)
            elif isinstance(node, ast.Call):
                name = _dotted_name(node.func).lower()
                # Streamlit's local browser-download control is not a network call.
                if name.endswith(".download_button"):
                    continue
                if any(marker in name for marker in NETWORK_CALL_MARKERS):
                    forbidden_calls.add(name)
                if any(marker in name for marker in RUNNER_CALL_MARKERS):
                    runner_calls.add(name)
    violations = sorted(forbidden_calls | runner_calls | forbidden_imports)
    return {
        "status": "pass" if not violations else "fail",
        "forbidden_calls": sorted(forbidden_calls),
        "forbidden_imports": sorted(forbidden_imports),
        "top_level_runner_calls": sorted(runner_calls),
        "inactive_llm_imports": sorted(llm_imports),
        "violations": violations,
    }


def _route_literals(tree: ast.AST) -> list[str]:
    values: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        value = node.value.strip()
        # Route IDs are stable ASCII identifiers.  Requiring that shape avoids
        # collecting explanatory prose containing the word "benchmark".
        if (value and re.fullmatch(r"[a-z][a-z0-9_]*", value)
                and any(marker in value for marker in ROUTE_MARKERS)):
            values.add(value)
    return sorted(values)


def audit_architecture(root: Path, target: Path = Path("app.py")) -> dict[str, Any]:
    """Return a deterministic architecture report; never execute target code."""
    resolved, path_error = _safe_target(root, target)
    if path_error:
        return {
            "schema": AUDIT_SCHEMA,
            "status": "fail",
            "target": str(target).replace("\\", "/"),
            "error": path_error,
        }
    assert resolved is not None
    relative = resolved.relative_to(root.resolve()).as_posix()
    if resolved.suffix.lower() != ".py":
        return {"schema": AUDIT_SCHEMA, "status": "fail", "target": relative, "error": "target_not_python"}
    if not resolved.is_file():
        return {"schema": AUDIT_SCHEMA, "status": "fail", "target": relative, "error": "target_missing"}
    try:
        source = resolved.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=relative)
        llm_value = _literal(tree, "ENABLE_LLM_FEATURES")
        boundary = _startup_boundary(tree)
    except Exception as exc:
        return {"schema": AUDIT_SCHEMA, "status": "fail", "target": relative, "error": _error_reason(exc)}
    top_level = tree.body
    stats = {
        "line_count": len(source.splitlines()),
        "top_level_functions": sum(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in top_level),
        "top_level_classes": sum(isinstance(node, ast.ClassDef) for node in top_level),
        "top_level_imports": sum(isinstance(node, (ast.Import, ast.ImportFrom)) for node in top_level),
        "route_literal_count": len(_route_literals(tree)),
    }
    llm = {"status": "pass" if llm_value is False else "fail", "value": llm_value}
    failed = boundary["status"] == "fail" or llm["status"] == "fail"
    return {
        "schema": AUDIT_SCHEMA,
        "status": "fail" if failed else "pass",
        "target": relative,
        "stats": stats,
        "route_literals": _route_literals(tree),
        "llm_features_disabled": llm,
        "startup_boundary": boundary,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="project root")
    parser.add_argument("--target", type=Path, default=Path("app.py"), help="Python entrypoint relative to root")
    parser.add_argument("--pretty", action="store_true", help="indent JSON for humans")
    args = parser.parse_args(argv)
    report = audit_architecture(args.root.resolve(), args.target)
    indent = 2 if args.pretty else None
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, separators=(",", ":") if indent is None else None, indent=indent))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
