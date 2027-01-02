from types import SimpleNamespace

import numpy as np
import pytest

import ml_module
from ui_forward_routes import normalize_forward_result


@pytest.mark.parametrize(
    ("inputs", "output", "options", "expected_name"),
    [
        pytest.param(np.zeros((1, 7)), np.zeros((1, 81)), {}, "features", id="single"),
        pytest.param(np.zeros((1, 7)), np.zeros(81), {}, "features", id="vector"),
        pytest.param(np.zeros((2, 7)), np.zeros((2, 81)), {}, "features", id="multiple-samples"),
        pytest.param(np.zeros((81, 7)), np.zeros((81, 1)), {"batched": True}, "features", id="batch"),
        pytest.param(np.zeros((81, 7)), np.zeros(81), {"batched": True}, "features", id="flat-wavelength-batch"),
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
    expected = output[0] if output.shape == (1, 81) else output
    np.testing.assert_array_equal(ml_module._run_onnx(session, inputs, **options), expected)


@pytest.mark.parametrize("route", ["generic", "dual", "rcwa-wavelength", "rcwa-ensemble"])
@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        pytest.param(np.full(81, -np.inf), False, id="negative-infinity"),
        pytest.param(np.r_[-np.inf, np.full(80, 0.5)], False, id="mixed-negative-infinity"),
        pytest.param(np.full(81, np.inf), False, id="positive-infinity"),
        pytest.param(np.full(81, np.nan), False, id="nan"),
        pytest.param(np.vstack([np.full(81, 0.5), np.full(81, -np.inf)]), False, id="extra-row-negative-infinity"),
        pytest.param(np.full((2, 81), 0.5), False, id="extra-row-finite"),
        pytest.param(np.zeros(81), True, id="zero"),
        pytest.param(np.linspace(-0.5, 0.5, 81), True, id="finite-with-negatives"),
        pytest.param(None, False, id="no-output"),
        pytest.param(RuntimeError("ONNX failed"), False, id="runtime-error"),
    ],
)
def test_forward_routes_validate_raw_onnx_before_clipping(route, raw, valid, monkeypatch):
    material = "TiO2 (anatase)"
    substrate = "SiO2 (fused silica)"
    column_batch = route == "rcwa-wavelength"
    use_ensemble = route == "rcwa-ensemble"
    calls = []

    def check_call(name, output_names, feed):
        calls.append(name)
        assert output_names is None
        input_name = "input" if route == "dual" else "features"
        assert list(feed) == [input_name]
        x = feed[input_name]
        assert x.dtype == np.float32
        assert x.shape == ((81, 7) if column_batch else (1, 7))

    def run(output_names, feed):
        check_call("selected", output_names, feed)
        if isinstance(raw, RuntimeError):
            raise raw
        output = raw.reshape(-1, 1) if column_batch and raw is not None else raw
        return [output]

    def run_first_member(output_names, feed):
        check_call("first-member", output_names, feed)
        return [np.zeros((1, 81))]

    input_metadata = SimpleNamespace(name="features")
    session = SimpleNamespace(get_inputs=lambda: [input_metadata], run=run)
    first_member = SimpleNamespace(get_inputs=lambda: [input_metadata], run=run_first_member)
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
    assert calls == (["first-member", "selected"] if use_ensemble else ["selected"])
    if raw is None:
        assert spectrum is None
        return

    if valid:
        expected = np.maximum(raw / 2 if use_ensemble else raw, 0)
        np.testing.assert_array_equal(spectrum, expected)
    else:
        assert spectrum is not None
        np.testing.assert_array_equal(spectrum, raw.flatten() if column_batch else raw)
    assert normalize_forward_result(ml_module.WL, spectrum, {}).spectrum_available is valid
