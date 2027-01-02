"""Fail-closed contracts for CIE plots and model-gamut presentation."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from paper2_colorimetry import d65_white_xyz
from ui_analysis_snapshots import source_artifact_identity
from ui_forward_routes import WEB_COLORIMETRY, ForwardResult, reflectance_color_d65, xyz_to_spectral_xy


SRGB_TRIANGLE_XY = np.array(
    [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06], [0.64, 0.33]],
    dtype=float,
)
D65_WHITE_XY = tuple(xyz_to_spectral_xy(d65_white_xyz()))
_GAMUT_COLORIMETRY_ROOT = Path(__file__).resolve().parent
_GAMUT_COLORIMETRY_SOURCES = ("paper2_colorimetry.py", "color_utils.py", "ui_forward_routes.py")


@lru_cache(maxsize=1)
def _gamut_source_version(root: Path, source_stats: tuple) -> str:
    """Memoize the content identity until a source's file metadata changes."""
    return source_artifact_identity(root, _GAMUT_COLORIMETRY_SOURCES).version


def gamut_colorimetry_cache_key() -> str:
    """Return a stable colour contract and source identity for gamut samples."""
    root = _GAMUT_COLORIMETRY_ROOT
    source_stats = []
    for name in _GAMUT_COLORIMETRY_SOURCES:
        try:
            stat = (root / name).stat()
            source_stats.append((stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            source_stats.append(None)
    return f"{WEB_COLORIMETRY} / {_gamut_source_version(root, tuple(source_stats))}"


@dataclass(frozen=True)
class CurrentCIEPoint:
    """One chromaticity point derived from an available canonical spectrum."""

    available: bool
    xy: tuple[float, float] | None
    rgb: np.ndarray | None
    reason: str
    provenance_caption: str


@dataclass(frozen=True)
class CIEPlotData:
    """Validated standard plot data plus an optional canonical current point."""

    spectral_locus_xy: np.ndarray
    srgb_triangle_xy: np.ndarray
    current: CurrentCIEPoint


@dataclass(frozen=True)
class GamutResult:
    """A named model-route gamut result with explicit partial/failure evidence."""

    route_label: str
    system_label: str
    points_xy: np.ndarray
    available: bool
    warning: str = ""
    error: str = ""


@dataclass(frozen=True)
class GamutSamples:
    """Raw xy samples plus an explicit count of failed sampling calls."""

    points_xy: Any
    failed_samples: int = 0


def forward_provenance_caption(provenance: Mapping[str, Any]) -> str:
    """Render result identity only from the canonical provenance mapping."""
    material = str(provenance.get("material") or "未记录")
    substrate = str(provenance.get("substrate") or "未记录")
    polarization = str(provenance.get("polarization") or "未记录")
    route = str(provenance.get("route_label") or "未知路线")
    model = str(provenance.get("model_version") or "未记录")
    structure = str(provenance.get("structure_label") or "unknown")
    geometry_summary = str(provenance.get("geometry_summary") or "unknown")
    angle = provenance.get("angle_deg", "未记录")
    na = provenance.get("na", "未启用")
    theta_obs = provenance.get("theta_obs_deg", 0.0)
    try:
        angle_text = f"{float(angle):g} deg"
    except (TypeError, ValueError):
        angle_text = str(angle)
    try:
        theta_text = f"{float(theta_obs):g} deg"
    except (TypeError, ValueError):
        theta_text = str(theta_obs)
    return (
        f"结构：{structure}；几何：{geometry_summary}；"
        f"材料：{material}；衬底：{substrate}；偏振：{polarization}；"
        f"入射角：{angle_text}；NA：{na}；观察角：{theta_text}；"
        f"路线：{route}；模型：{model}"
    )


def current_cie_point(forward: ForwardResult) -> CurrentCIEPoint:
    """Derive xy from the canonical spectrum; unavailable results stay empty."""
    caption = forward_provenance_caption(getattr(forward, "provenance", {}))
    if not isinstance(forward, ForwardResult):
        return CurrentCIEPoint(False, None, None, "当前结果不是 ForwardResult", caption)
    if not forward.spectrum_available:
        return CurrentCIEPoint(
            False, None, None, forward.error or "当前路线没有可用光谱", caption)
    if forward.wavelengths_nm is None or forward.reflectance is None or forward.rgb is None:
        return CurrentCIEPoint(False, None, None, "当前可用结果缺少光谱或 RGB", caption)
    try:
        xyz = forward.xyz
        if xyz is None:
            xyz = reflectance_color_d65(forward.wavelengths_nm, forward.reflectance)["xyz"]
        xy = xyz_to_spectral_xy(xyz)
        rgb = np.asarray(forward.rgb, dtype=float)
    except Exception as exc:
        return CurrentCIEPoint(
            False, None, None, f"当前光谱的 CIE 坐标计算失败：{type(exc).__name__}", caption)
    if xy.shape == (2,) and not np.isfinite(xy).all():
        return CurrentCIEPoint(False, None, None, "当前光谱没有可定义的色度坐标", caption)
    if xy.shape != (2,) or rgb.shape != (3,) or not np.all(np.isfinite(rgb)):
        return CurrentCIEPoint(False, None, None, "当前 CIE 点未通过形状或有限值校验", caption)
    return CurrentCIEPoint(True, (float(xy[0]), float(xy[1])), rgb.copy(), "", caption)


def build_cie_plot_data(
    forward: ForwardResult,
    cie_x: Any,
    cie_y: Any,
    cie_z: Any,
) -> CIEPlotData:
    """Build standard locus data and the optional current point."""
    x_bar = np.asarray(cie_x, dtype=float).reshape(-1)
    y_bar = np.asarray(cie_y, dtype=float).reshape(-1)
    z_bar = np.asarray(cie_z, dtype=float).reshape(-1)
    if x_bar.shape != y_bar.shape or x_bar.shape != z_bar.shape or x_bar.size < 3:
        raise ValueError("CIE CMF arrays must have one matching non-empty shape")
    denominator = x_bar + y_bar + z_bar
    valid = np.isfinite(denominator) & (denominator > 0)
    if np.count_nonzero(valid) < 3:
        raise ValueError("CIE CMF arrays do not contain a valid spectral locus")
    locus = np.column_stack((x_bar[valid] / denominator[valid], y_bar[valid] / denominator[valid]))
    if not np.all(np.isfinite(locus)):
        raise ValueError("CIE spectral locus contains non-finite coordinates")
    return CIEPlotData(locus, SRGB_TRIANGLE_XY.copy(), current_cie_point(forward))


def _wavelength_rgb(wavelengths):
    w = np.clip(np.asarray(wavelengths, dtype=float), 380.0, 780.0)
    rgb = np.zeros((w.size, 3))

    band = w < 440
    t = (w[band]-380)/60
    rgb[band, 0] = 0.5*(1-t) + 0.3*t**0.8
    rgb[band, 2] = 1 - 0.5*(1-t)

    band = (440 <= w) & (w < 490)
    t = (w[band]-440)/50
    rgb[band, 1] = t*0.9
    rgb[band, 2] = 1.0

    band = (490 <= w) & (w < 510)
    t = (w[band]-490)/20
    rgb[band, 1] = 0.9 + 0.1*t
    rgb[band, 2] = 1-t

    band = (510 <= w) & (w < 580)
    t = (w[band]-510)/70
    rgb[band, 0] = t**0.7
    rgb[band, 1] = 1.0

    band = (580 <= w) & (w < 645)
    t = (w[band]-580)/65
    rgb[band, 0] = 1.0
    rgb[band, 1] = 1 - t**0.6

    band = w >= 645
    t = (w[band]-645)/135
    rgb[band, 0] = 1 - 0.4*t
    return rgb


def cie_colour_image(cx_h, cy_h, wl_h, white_xy):
    """Paint the schematic CIE background inside the explicitly closed locus."""
    from matplotlib.path import Path

    wl_h = np.asarray(wl_h, dtype=float)
    cx_cl = np.append(cx_h, cx_h[0])
    cy_cl = np.append(cy_h, cy_h[0])
    lp = Path(np.column_stack([cx_cl, cy_cl]))
    wx, wy = white_xy
    res = 750
    gxv = np.linspace(0, 0.80, res)
    gyv = np.linspace(0, 0.90, res)
    gx_m, gy_m = np.meshgrid(gxv, gyv)
    pts = np.column_stack([gx_m.ravel(), gy_m.ravel()])
    inside = lp.contains_points(pts).reshape(res, res)

    rgb = np.ones((res, res, 3))
    iy, ix = np.where(inside)
    ni = len(iy)
    if ni == 0:
        return rgb, inside
    dx = gxv[ix] - wx
    dy = gyv[iy] - wy
    dp = np.sqrt(dx*dx + dy*dy)
    dp[dp < 1e-12] = 1e-12
    dx /= dp; dy /= dp
    best_t = np.full(ni, np.inf)
    best_w = np.full(ni, 550.0)
    for k in range(len(wl_h) - 1):
        x1, y1 = cx_h[k], cy_h[k]
        x2, y2 = cx_h[k+1], cy_h[k+1]
        det = dx*(y1-y2) - dy*(x1-x2)
        ok = np.abs(det) > 1e-12
        if not ok.any():
            continue
        t = np.full(ni, np.inf)
        s = np.full(ni, -1.0)
        det_o = det[ok]
        t[ok] = ((x1-wx)*(y1-y2)-(y1-wy)*(x1-x2)) / det_o
        s[ok] = (dx[ok]*(y1-wy)-dy[ok]*(x1-wx)) / det_o
        better = (t > 0) & (s >= 0) & (s <= 1) & (t < best_t)
        if better.any():
            best_t[better] = t[better]
            best_w[better] = wl_h[k] + s[better]*(wl_h[k+1]-wl_h[k])
    nohit = np.isinf(best_t)
    if nohit.any():
        x1, y1 = cx_h[0], cy_h[0]
        x2, y2 = cx_h[-1], cy_h[-1]
        no_idx = np.flatnonzero(nohit)
        det = dx[no_idx]*(y1-y2) - dy[no_idx]*(x1-x2)
        nonparallel = np.abs(det) > 1e-12
        no_idx = no_idx[nonparallel]
        det = det[nonparallel]
        t = ((x1-wx)*(y1-y2) - (y1-wy)*(x1-x2)) / det
        s = (dx[no_idx]*(y1-wy) - dy[no_idx]*(x1-wx)) / det
        on_purple_edge = (t > 0) & (s >= 0) & (s <= 1)
        indices = no_idx[on_purple_edge]
        fraction = s[on_purple_edge, None]
        start_rgb, end_rgb = _wavelength_rgb(wl_h[[0, -1]])
        edge_rgb = (1-fraction)*start_rgb + fraction*end_rgb
        purity = (dp[indices] / t[on_purple_edge])[:, None]
        rgb[iy[indices], ix[indices]] = purity*edge_rgb + (1-purity)*0.98

    hit = np.flatnonzero(~nohit)
    purity = (dp[hit] / best_t[hit])[:, None]
    rgb[iy[hit], ix[hit]] = purity*_wavelength_rgb(best_w[hit]) + (1-purity)*0.98
    return rgb, inside


def evaluate_gamut(
    route_label: str,
    system_label: str,
    evaluator: Callable[[], Any],
    *,
    sample_failures: int = 0,
) -> GamutResult:
    """Evaluate and validate one declared route without inventing fallback points."""
    try:
        evaluated = evaluator()
    except Exception as exc:
        return GamutResult(
            route_label, system_label, np.zeros((0, 2), dtype=float), False,
            error=f"{system_label} 色域计算失败：{type(exc).__name__}: {exc}",
        )
    try:
        if isinstance(evaluated, GamutSamples):
            raw_points = evaluated.points_xy
            sample_failures += max(0, int(evaluated.failed_samples))
        else:
            raw_points = evaluated
        points = np.asarray(raw_points, dtype=float)
    except (TypeError, ValueError) as exc:
        return GamutResult(
            route_label, system_label, np.zeros((0, 2), dtype=float), False,
            error=f"{system_label} 色域结果无法转换：{type(exc).__name__}",
        )
    if points.ndim != 2 or points.shape[1:] != (2,) or points.shape[0] < 3:
        return GamutResult(
            route_label, system_label, np.zeros((0, 2), dtype=float), False,
            error=f"{system_label} 色域点不足或形状错误",
        )
    finite_rows = np.all(np.isfinite(points), axis=1)
    if not np.all(finite_rows):
        return GamutResult(
            route_label, system_label, np.zeros((0, 2), dtype=float), False,
            error=f"{system_label} 色域含 NaN/Inf",
        )
    warning = (
        f"{system_label} 有 {int(sample_failures)} 个采样点计算失败；"
        "图中仅显示已成功样本。"
        if sample_failures else ""
    )
    return GamutResult(route_label, system_label, points, True, warning=warning)
