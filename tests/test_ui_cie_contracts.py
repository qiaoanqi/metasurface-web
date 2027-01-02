import ast
from copy import copy
from pathlib import Path

import numpy as np

from paper2_colorimetry import spectrum_to_labels_d65
from ui_cie_contracts import (
    D65_WHITE_XY,
    GamutSamples,
    build_cie_plot_data,
    cie_colour_image,
    current_cie_point,
    evaluate_gamut,
    forward_provenance_caption,
)
from ui_forward_routes import (
    ForwardResult,
    make_result_provenance,
    normalize_forward_result,
)


def _provenance(*, material="TiO2 (anatase)", substrate="SiO2 (fused silica)"):
    return make_result_provenance(
        "fp_tmm", "FP cavity TMM", ["FP TMM", "CIE D65 colorimetry"],
        "薄膜腔 TMM", "none", "fp_cavity.py", material, substrate,
        "TE (s-pol)", 15.0, "未启用", 0.0,
    )


def _available_forward(provenance=None):
    wavelengths = np.linspace(380.0, 780.0, 81)
    reflectance = np.linspace(0.1, 0.8, 81)
    return normalize_forward_result(
        wavelengths, reflectance, provenance or _provenance())


def test_cie_background_preserves_closed_mask_and_legacy_display_pixels():
    from matplotlib.path import Path as PolygonPath

    from color_utils import CIE_WAVELENGTHS, CIE_X, CIE_Y, CIE_Z

    locus = build_cie_plot_data(_available_forward(), CIE_X, CIE_Y, CIE_Z).spectral_locus_xy
    rgb, mask = cie_colour_image(*locus.T, CIE_WAVELENGTHS.tolist(), D65_WHITE_XY)
    x, y = np.meshgrid(np.linspace(0, 0.8, 750), np.linspace(0, 0.9, 750))
    closed_locus = PolygonPath(np.vstack([locus, locus[0]]))
    expected_mask = closed_locus.contains_points(
        np.column_stack([x.ravel(), y.ravel()])).reshape(750, 750)
    np.testing.assert_array_equal(mask, expected_mask)
    assert mask.sum() == 260401

    # Baseline 750x750 image bytes. The groups cover the six spectral bands,
    # the line of purples, and an outside/inside transition along the locus.
    pixels = np.array([
        [15, 166], [43, 134], [441, 19], [614, 218], [309, 575], [224, 670],
        [46, 244], [118, 421], [190, 598],
        [100, 90], [100, 91], [100, 92],
    ])
    expected_rgb = np.array([
        [105, 10, 210], [10, 119, 254], [9, 242, 132], [145, 254, 9], [254, 134, 9], [228, 10, 10],
        [136, 10, 114], [144, 9, 71], [153, 9, 28],
        [255, 255, 255], [0, 177, 254], [1, 177, 254],
    ])
    observed = (np.clip(rgb[tuple(pixels.T)], 0, 1) * 255).astype(int)
    assert np.max(np.abs(observed - expected_rgb)) <= 1
    assert not mask[100, 90] and mask[100, 91]
    assert np.all(rgb[~mask] == 1.0)


def test_unavailable_forward_has_no_current_point_or_fake_xy(monkeypatch):
    import color_utils

    calls = {"rgb_to_xy": 0}

    def forbidden_rgb_to_xy(*_args, **_kwargs):
        calls["rgb_to_xy"] += 1
        raise AssertionError("rgb_to_xy must not be called for an unavailable result")

    monkeypatch.setattr(color_utils, "rgb_to_xy", forbidden_rgb_to_xy)
    forward = ForwardResult(
        None, None, None, _provenance(), False, "model output unavailable")
    point = current_cie_point(forward)
    plot = build_cie_plot_data(
        forward,
        np.array([0.1, 0.2, 0.3]),
        np.array([0.2, 0.3, 0.2]),
        np.array([0.7, 0.5, 0.5]),
    )

    assert point.available is False
    assert point.xy is None
    assert point.rgb is None
    assert "unavailable" in point.reason
    assert plot.current.xy is None
    assert calls == {"rgb_to_xy": 0}


def test_preview_uses_d65_and_checks_wavelength_order():
    wl = np.arange(380, 781, 5)
    r = np.linspace(0.05, 0.9, 81)
    result = normalize_forward_result(wl, r, {})
    np.testing.assert_allclose(result.rgb, spectrum_to_labels_d65(r)["srgb_display"])
    assert not normalize_forward_result(wl[::-1], r, {}).spectrum_available


def test_plot_startup_refreshes_the_font_manager_used_by_agg(monkeypatch):
    import matplotlib as mpl
    from matplotlib import font_manager as fm
    from matplotlib.backends import backend_agg

    path = Path("app.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    startup = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_get_plt")
    startup.decorator_list.clear()
    namespace = {}
    exec(compile(ast.Module(body=[startup], type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102

    dejavu = next(font for font in fm.fontManager.ttflist if font.name == "DejaVu Sans")
    cached = copy(fm.fontManager)
    cached.ttflist = [dejavu]
    fresh = copy(cached)
    cjk_path = str(Path(mpl.get_data_path()) / "fonts/ttf/DejaVuSans-Bold.ttf")
    fresh.ttflist = [dejavu, fm.FontEntry(fname=cjk_path, name="WenQuanYi Micro Hei")]
    monkeypatch.setattr(fm, "fontManager", cached)
    monkeypatch.setattr(backend_agg, "_fontManager", cached)

    def rebuild(*, try_read_cache):
        assert not try_read_cache
        return fresh

    monkeypatch.setattr(fm, "_load_fontmanager", rebuild)
    with mpl.rc_context():
        plt = namespace["_get_plt"]()
        assert plt.rcParams["font.sans-serif"][0] == "WenQuanYi Micro Hei"
        selected = backend_agg._fontManager.findfont(
            fm.FontProperties(family="WenQuanYi Micro Hei"), fallback_to_default=False)
        assert Path(selected).samefile(cjk_path)


def test_available_point_comes_from_the_canonical_spectrum():
    forward = _available_forward()
    point = current_cie_point(forward)

    assert point.available is True
    assert point.xy is not None
    assert len(point.xy) == 2
    assert np.all(np.isfinite(point.xy))
    assert np.array_equal(point.rgb, forward.rgb)


def test_d65_against_independent_cie_tables():
    from color_utils import delta_e2000, rgb_255, rgb_to_xy
    from ui_forward_routes import reflectance_color_d65, xyz_to_spectral_xy

    # CIE D65 (10.25039/CIE.DS.hjfjmt59) and 2° CMFs
    # (10.25039/CIE.DS.xvudnb9b), sampled at 5 nm with scalar trapezoids.
    # The repository CMFs differ by at most 6e-5, 4e-7 and 1e-7 in X/Y/Z.
    # Limits cover the resulting fixture differences: 3.18e-6 XYZ,
    # 7.16e-7 xy and 7.21e-5 Lab for the cases asserted below.
    wl = np.arange(380, 781, 5)
    rows = np.array([np.ones_like(wl), wl == 480, np.isin(wl, [480, 580])], dtype=float)
    colors = reflectance_color_d65(wl, rows)
    np.testing.assert_allclose(colors["xyz"][0], [0.9504135247229524, 1.0, 1.0887250342690895],
                               rtol=0, atol=4e-6)
    np.testing.assert_allclose(colors["xyz"][1], [0.005245857264414, 0.007625251745073, 0.044590340732862],
                               rtol=0, atol=5e-9)
    xy = xyz_to_spectral_xy(colors["xyz"])
    np.testing.assert_allclose(xy, [[0.312724644261750, 0.329040608247772],
                                   [0.091293507002271, 0.132702042486990],
                                   [0.337735926838634, 0.339764429199174]], rtol=0, atol=8e-7)
    np.testing.assert_allclose(colors["lab"][1], [6.887861659651527, -8.198579341067852, -29.47810243202496],
                               rtol=0, atol=8e-5)
    assert delta_e2000(colors["lab"][0], [100, 0, 0]) < 1e-10
    assert rgb_255(colors["srgb_display"][0]) == (255, 255, 255)
    assert xy[1, 0] < 0.10
    assert rgb_to_xy(colors["srgb_display"][1])[0] >= 0.15


def test_forward_fine_grid_white_gray_and_black():
    from ui_forward_routes import reflectance_color_d65

    wl = np.arange(380, 781)
    reflectance = np.ones_like(wl, dtype=float)
    fine = normalize_forward_result(wl, reflectance, {})
    coarse = normalize_forward_result(wl[::5], reflectance[::5], {})
    np.testing.assert_array_equal(fine.wavelengths_nm, wl)
    np.testing.assert_array_equal(fine.reflectance, reflectance)
    np.testing.assert_array_equal(fine.rgb, coarse.rgb)
    assert current_cie_point(fine).xy == current_cie_point(coarse).xy
    gray, black, high = reflectance_color_d65(wl, np.array(
        [0.18 * reflectance, -reflectance, 1.2 * reflectance]))["xyz"]
    np.testing.assert_allclose(gray, 0.18 * fine.xyz, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(black, np.zeros(3))
    assert high[1] > 1.0
    np.testing.assert_allclose(
        reflectance_color_d65(wl, 0.18 * reflectance)["lab"], [49.49610761011958, 0, 0], atol=1e-10)
    black_forward = normalize_forward_result(wl, 0 * reflectance, {})
    assert black_forward.spectrum_available
    np.testing.assert_array_equal(black_forward.rgb, np.zeros(3))
    assert current_cie_point(black_forward).xy is None


def test_forward_d65_rejects_invalid_grid_and_shape():
    import pytest
    from ui_forward_routes import reflectance_color_d65

    wl = np.arange(380, 781, 5)
    r = np.ones_like(wl, dtype=float)
    for axis, samples in [
        (wl[::-1], r), (np.r_[wl[:2], wl[1:-1]], r), (wl + 1, r), (wl[:-1], r),
        (wl, r[:, None]), (wl, np.where(wl == 480, np.nan, r)), (wl + np.inf, r),
    ]:
        with pytest.raises(ValueError):
            reflectance_color_d65(axis, samples)
        assert not normalize_forward_result(axis, samples, {}).spectrum_available


def test_model_difference_compares_spectral_lab_in_batch_order():
    from types import SimpleNamespace
    import pytest
    from color_utils import delta_e2000
    from ui_model_difference_contracts import GENERIC_ONNX_ROUTE, evaluate_fano_vs_generic
    from ui_forward_routes import reflectance_color_d65

    wl = np.arange(380, 781, 5)
    first = (wl == 480).astype(float)
    second = first + (wl == 580)
    geometry = np.array([[160, 260, 400], [180, 300, 420]])
    calls = []

    def predict(values, **_kwargs):
        calls.append(values.copy())
        return np.array([second, second])

    evaluator = SimpleNamespace(contract=GENERIC_ONNX_ROUTE, predict_spectra=predict)
    fano = np.array([first, second])
    result = evaluate_fano_vs_generic(
        evaluator, geometry, fano, material="TiO2 (anatase)", substrate="SiO2 (fused silica)",
        polarization="TE (s-pol)", angle_deg=0,
    )
    assert result.available
    assert len(calls) == 1
    np.testing.assert_array_equal(calls[0], geometry)
    expected = delta_e2000([6.88786166, -8.19857934, -29.47810243], [25.87907296, 2.72016111, 3.22684688])
    assert result.delta_e2000 == pytest.approx([expected, 0], abs=2e-4)
    np.testing.assert_allclose(result.fano_rgb, reflectance_color_d65(wl, fano)["srgb_display"])


def test_fp_dbr_and_ag_captions_use_only_canonical_provenance():
    dbr = forward_provenance_caption(_provenance(
        material="TiO2 (cavity layer)",
        substrate="SiO2 (DBR mirror stack)",
    ))
    ag = forward_provenance_caption(_provenance(
        material="TiO2 (cavity layer)",
        substrate="Ag (metal mirrors)",
    ))

    assert "材料：TiO2 (cavity layer)" in dbr
    assert "衬底：SiO2 (DBR mirror stack)" in dbr
    assert "材料：TiO2 (cavity layer)" in ag
    assert "衬底：Ag (metal mirrors)" in ag
    for caption in (dbr, ag):
        assert "偏振：TE (s-pol)" in caption
        assert "入射角：15 deg" in caption
        assert "路线：FP cavity TMM" in caption
        assert "模型：fp_cavity.py" in caption


def test_caption_does_not_backfill_missing_structure_from_external_state():
    provenance = _provenance()
    assert provenance["structure_type"] == "unknown"
    assert provenance["geometry_summary"] == "unknown"

    caption = forward_provenance_caption(provenance)

    assert "结构：unknown" in caption
    assert "几何：unknown" in caption
    assert "D=" not in caption


def test_gamut_failure_and_partial_failure_are_explicit():
    failed = evaluate_gamut(
        "Lorentz/Fano analytical approximation", "TiO2 / SiO2",
        lambda: (_ for _ in ()).throw(RuntimeError("route failed")),
    )
    partial = evaluate_gamut(
        "FP-TMM", "TiO2 cavity / Ag mirrors",
        lambda: GamutSamples(
            np.array([[0.2, 0.3], [0.3, 0.4], [0.4, 0.2]]), 2),
    )

    assert failed.available is False
    assert failed.points_xy.shape == (0, 2)
    assert "RuntimeError" in failed.error
    assert partial.available is True
    assert "2 个采样点计算失败" in partial.warning


def test_cie_gamut_source_has_no_fake_engine_or_bare_except():
    source = Path("app.py").read_text(encoding="utf-8")
    assert "MetaEngine" not in source
    assert "_physical_gamut_xy" not in source
    assert "Lorentz/Fano analytical approximation" in source
    assert "不是直接 RCWA、代理模型精度或实验色域" in source
    assert "当前 CIE 点不可用，未绘制占位点" in source
    assert "canonical JSON SHA-256" in Path(
        "ui_model_difference_contracts.py").read_text(encoding="utf-8")

    affected = source[
        source.index("# Tab 5: Spectrum"):
        source.index("    def _benchmark_methods()")
    ]
    tree = ast.parse(affected)
    assert all(handler.type is not None for handler in (
        node for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler)
    ))
    assert "st.warning(" in affected
    assert "st.error(" in affected
