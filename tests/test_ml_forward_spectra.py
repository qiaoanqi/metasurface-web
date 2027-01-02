from types import SimpleNamespace

import numpy as np
import pytest

import ml_module
from ui_forward_routes import normalize_forward_result


@pytest.mark.parametrize(
    ("inputs", "output", "options", "expected_name"),
    [
        pytest.param(np.zeros((1, 7)), np.zeros((1, 81)), {}, "features", id="single"),
        pytest.param(np.zeros((81, 7)), np.zeros((81, 1)), {"batched": True}, "features", id="batch"),
        pytest.param(np.zeros((1, 8)), np.zeros((1, 81)), {"input_name": "input"}, "input", id="explicit-input"),
    ],
)
def test_onnx_runner_preserves_input_name_and_batch_outputs(inputs, output, options, expected_name):
    def run(output_names, feed):
        assert output_names is None
        assert list(feed) == [expected_name]
        assert feed[expected_name] is inputs
        return [output]

    session = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="features")], run=run)
    expected = output if options.get("batched") else output[0]
    np.testing.assert_array_equal(ml_module._run_onnx(session, inputs, **options), expected)


@pytest.mark.parametrize("route", ["generic", "dual", "rcwa-wavelength", "rcwa-ensemble"])
@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        pytest.param(np.full(81, -np.inf), False, id="negative-infinity"),
        pytest.param(np.r_[-np.inf, np.full(80, 0.5)], False, id="mixed-negative-infinity"),
        pytest.param(np.full(81, np.inf), False, id="positive-infinity"),
        pytest.param(np.full(81, np.nan), False, id="nan"),
        pytest.param(np.zeros(81), True, id="zero"),
        pytest.param(np.linspace(-0.5, 0.5, 81), True, id="finite-with-negatives"),
        pytest.param(None, False, id="no-output"),
        pytest.param(RuntimeError("ONNX failed"), False, id="runtime-error"),
    ],
)
def test_forward_routes_validate_raw_onnx_before_clipping(route, raw, valid, monkeypatch):
    material = "TiO2 (anatase)"
    substrate = "SiO2 (fused silica)"
    session = object()
    first_member = object()
    column_batch = route == "rcwa-wavelength"
    use_ensemble = route == "rcwa-ensemble"
    calls = []

    def run_onnx(bound_session, x, *, batched=False, input_name=None):
        calls.append(bound_session)
        assert x.dtype == np.float32
        assert x.shape == ((81, 7) if column_batch else (1, 7))
        assert batched is column_batch
        assert input_name == ("input" if route == "dual" else None)
        if bound_session is first_member:
            return np.zeros(81)
        assert bound_session is session
        if isinstance(raw, RuntimeError):
            raise raw
        return raw[:, None] if column_batch and raw is not None else raw

    monkeypatch.setattr(ml_module, "_run_onnx", run_onnx)
    if route == "generic":
        monkeypatch.setattr(ml_module, "_ORT_AVAILABLE", True)
        monkeypatch.setattr(ml_module, "_ORT_SESSION", session)
        monkeypatch.setattr(ml_module, "_ORT_IS_V8", True)
        predict, geometry = ml_module.predict_generic_spectrum, (140, 280, 407)
    elif route == "dual":
        monkeypatch.setattr(ml_module, "_DUAL_ORT_AVAILABLE", True)
        monkeypatch.setattr(ml_module, "_DUAL_ORT_SESSION", session)
        monkeypatch.setattr(ml_module, "_DUAL_IS_V3", False)
        predict, geometry = ml_module.predict_dual_spectrum, (140, 280, 120, 260, 407)
    else:
        monkeypatch.setattr(ml_module, "_RCWA_WL_SESSIONS", {material: session} if column_batch else {})
        monkeypatch.setattr(ml_module, "_RCWA_SESSIONS", {material: [first_member, session]} if use_ensemble else {})
        predict = ml_module.freeze_rcwa_spectrum_predictor(material, substrate)
        geometry = (140, 280, 407)

    if isinstance(raw, RuntimeError):
        with pytest.raises(RuntimeError, match="ONNX failed"):
            predict(*geometry)
        return

    spectrum = predict(*geometry)
    assert calls == ([first_member, session] if use_ensemble else [session])
    if raw is None:
        assert spectrum is None
        return

    if valid:
        expected = np.maximum(raw / 2 if use_ensemble else raw, 0)
        np.testing.assert_array_equal(spectrum, expected)
    else:
        assert spectrum is not None
        np.testing.assert_array_equal(spectrum, raw)
    assert normalize_forward_result(ml_module.WL, spectrum, {}).spectrum_available is valid
