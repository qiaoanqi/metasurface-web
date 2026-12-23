"""Recompute and audit the frozen forward_mlp_v8_sub PT-to-ONNX parity evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT / "protocols" / "forward_mlp_v8_sub_conversion_v1.json"


def _canonical_json_bytes(value: object) -> bytes:
    return (json.dumps(
        value, ensure_ascii=True, sort_keys=True, separators=(",", ":"),
    ) + "\n").encode("utf-8")


def _canonical_json_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path}")
    return value


def _resolve_local(root: Path, relative: str) -> Path:
    candidate = (root / relative).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path escapes project root: {relative}") from exc
    return candidate


def _validate_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("schema_version") != 1:
        raise ValueError("unsupported protocol schema_version")
    if protocol.get("protocol_id") != "forward_mlp_v8_sub_pt_to_onnx_conversion_v1":
        raise ValueError("unexpected protocol_id")
    sampling = protocol["sampling"]
    if sampling["rng"] != "numpy.random.RandomState(MT19937)":
        raise ValueError("unexpected RNG contract")
    if sampling["generation_order"] != [
        "diameter_nm", "height_nm", "period_candidate_nm", "angle_deg",
        "polarization_code", "material_code", "substrate_code",
    ]:
        raise ValueError("unexpected sampling generation_order")
    if sampling["dtype"] != "float32" or sampling["input_bytes_order"] != "C":
        raise ValueError("unexpected input serialization contract")
    if protocol["inference"]["device"] != "cpu":
        raise ValueError("conversion audit must use CPU")


def _generate_input(protocol: dict[str, Any]) -> np.ndarray:
    sampling = protocol["sampling"]
    dims = sampling["dimensions"]
    n = int(sampling["sample_count"])
    rng = np.random.RandomState(int(sampling["seed"]))
    d_nm = rng.uniform(dims["diameter_nm"]["low"], dims["diameter_nm"]["high"], n)
    h_nm = rng.uniform(dims["height_nm"]["low"], dims["height_nm"]["high"], n)
    p_candidate = rng.uniform(
        dims["period_candidate_nm"]["low"], dims["period_candidate_nm"]["high"], n)
    p_nm = np.maximum(p_candidate, 1.2 * d_nm)
    angle_deg = rng.uniform(dims["angle_deg"]["low"], dims["angle_deg"]["high"], n)
    pol = rng.randint(
        dims["polarization_code"]["low_inclusive"],
        dims["polarization_code"]["high_exclusive"], n)
    material = rng.randint(
        dims["material_code"]["low_inclusive"],
        dims["material_code"]["high_exclusive"], n)
    substrate = rng.randint(
        dims["substrate_code"]["low_inclusive"],
        dims["substrate_code"]["high_exclusive"], n)
    values = np.column_stack((
        (d_nm - 50.0) / 300.0,
        (h_nm - 80.0) / 520.0,
        (p_nm - 200.0) / 400.0,
        angle_deg / 80.0,
        pol,
        material,
        substrate,
    )).astype(np.float32, copy=False)
    expected_shape = tuple(int(v) for v in sampling["input_shape"])
    if values.shape != expected_shape or not values.flags.c_contiguous:
        raise ValueError("generated input violates shape/order contract")
    input_sha256 = hashlib.sha256(values.tobytes(order="C")).hexdigest()
    if input_sha256 != sampling["input_sha256"]:
        raise ValueError("generated input SHA256 does not match protocol")
    return values


def _load_pt_model(path: Path):
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    class ResidualBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(),
                nn.Linear(dim, dim), nn.BatchNorm1d(dim),
            )

        def forward(self, values):
            return functional.relu(self.net(values) + values)

    class DeepResMLPSub(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_proj = nn.Sequential(
                nn.Linear(7, 256), nn.ReLU(), nn.BatchNorm1d(256))
            self.blocks = nn.Sequential(*(ResidualBlock(256) for _ in range(4)))
            self.output = nn.Sequential(nn.Linear(256, 81), nn.Sigmoid())

        def forward(self, values):
            return self.output(self.blocks(self.input_proj(values)))

    model = DeepResMLPSub()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def _recompute(protocol_path: Path, protocol: dict[str, Any]) -> dict[str, Any]:
    import onnxruntime as ort
    import torch

    root = protocol_path.resolve().parents[1]
    artifacts = protocol["artifacts"]
    resolved: dict[str, Path] = {}
    artifact_records: dict[str, dict[str, str]] = {}
    for key in ("source_pt", "onnx_graph", "onnx_external_data"):
        record = artifacts[key]
        path = _resolve_local(root, record["path"])
        if not path.is_file():
            raise FileNotFoundError(path)
        actual_hash = _sha256_file(path)
        if actual_hash != record["sha256"]:
            raise ValueError(f"{key} SHA256 mismatch")
        resolved[key] = path
        artifact_records[key] = {"path": record["path"], "sha256": actual_hash}

    audit_script_path = _resolve_local(root, artifacts["audit_script"]["path"])
    if not audit_script_path.is_file():
        raise FileNotFoundError(audit_script_path)
    artifact_records["audit_script"] = {
        "path": artifacts["audit_script"]["path"],
        "sha256": _sha256_file(audit_script_path),
    }

    values = _generate_input(protocol)
    pt_model = _load_pt_model(resolved["source_pt"])
    with torch.no_grad():
        pt_output = pt_model(torch.from_numpy(values)).detach().cpu().numpy()
    session = ort.InferenceSession(
        str(resolved["onnx_graph"]), providers=[protocol["inference"]["onnx_provider"]])
    onnx_output = session.run(
        [protocol["inference"]["onnx_output_name"]],
        {protocol["inference"]["onnx_input_name"]: values},
    )[0]
    expected_output_shape = tuple(int(v) for v in protocol["inference"]["output_shape"])
    for name, output in (("pt", pt_output), ("onnx", onnx_output)):
        if output.shape != expected_output_shape:
            raise ValueError(f"{name} output shape mismatch")
        if output.dtype != np.float32 or not np.all(np.isfinite(output)):
            raise ValueError(f"{name} output dtype/finite check failed")
    max_abs = float(np.max(np.abs(pt_output - onnx_output)))
    tolerance = float(protocol["acceptance"]["max_abs_tolerance"])
    passed = bool(math.isfinite(max_abs) and max_abs <= tolerance)
    return {
        "schema_version": 1,
        "protocol_id": protocol["protocol_id"],
        "protocol_path": str(protocol_path.resolve().relative_to(root)).replace("\\", "/"),
        "protocol_sha256": _canonical_json_sha256(protocol),
        "training_commit": protocol["training_commit"],
        "conversion_commit": protocol["conversion_commit"],
        "artifacts": artifact_records,
        "sampling": {
            "seed": int(protocol["sampling"]["seed"]),
            "sample_count": int(protocol["sampling"]["sample_count"]),
            "dtype": str(values.dtype),
            "input_shape": list(values.shape),
            "input_sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
        },
        "inference": {
            "device": "cpu",
            "onnx_provider": protocol["inference"]["onnx_provider"],
            "pt_output_shape": list(pt_output.shape),
            "onnx_output_shape": list(onnx_output.shape),
            "output_dtype": str(pt_output.dtype),
        },
        "metric": {
            "name": "max_abs",
            "value": max_abs,
            "tolerance": tolerance,
        },
        "passed": passed,
    }


def _validate_recorded(
    protocol: dict[str, Any], recomputed: dict[str, Any], recorded: dict[str, Any],
) -> None:
    if recorded.get("schema_version") != 1:
        raise ValueError("unsupported result schema_version")
    required_equal = (
        "protocol_id", "protocol_path", "protocol_sha256", "training_commit",
        "conversion_commit", "artifacts", "sampling", "inference",
    )
    for field in required_equal:
        if recorded.get(field) != recomputed.get(field):
            raise ValueError(f"recorded {field} does not match recomputation")
    for field in ("name", "tolerance"):
        if recorded.get("metric", {}).get(field) != recomputed["metric"][field]:
            raise ValueError(f"recorded metric.{field} does not match recomputation")
    recorded_value = float(recorded.get("metric", {}).get("value", math.nan))
    recomputed_value = float(recomputed["metric"]["value"])
    value_tolerance = float(protocol["acceptance"]["recorded_value_abs_tolerance"])
    if not math.isfinite(recorded_value) or abs(recorded_value - recomputed_value) > value_tolerance:
        raise ValueError("recorded max_abs does not match recomputation")
    if recorded.get("passed") is not True or recomputed.get("passed") is not True:
        raise ValueError("conversion evidence did not pass")


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--write-result", action="store_true")
    args = parser.parse_args(argv)
    protocol_path = args.protocol.resolve()
    try:
        protocol = _read_json(protocol_path)
        _validate_protocol(protocol)
        root = protocol_path.parents[1]
        result_path = (
            args.result.resolve() if args.result is not None
            else _resolve_local(root, protocol["result"]["path"])
        )
        recomputed = _recompute(protocol_path, protocol)
        if args.write_result:
            _atomic_write_json(result_path, recomputed)
        if not result_path.is_file():
            raise FileNotFoundError(f"versioned result missing: {result_path}")
        recorded = _read_json(result_path)
        _validate_recorded(protocol, recomputed, recorded)
    except Exception as exc:
        print(f"conversion audit failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({
        "classification": "conversion_equivalent",
        "passed": True,
        "sample_count": recomputed["sampling"]["sample_count"],
        "input_sha256": recomputed["sampling"]["input_sha256"],
        "max_abs": recomputed["metric"]["value"],
        "tolerance": recomputed["metric"]["tolerance"],
        "result": str(result_path),
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
