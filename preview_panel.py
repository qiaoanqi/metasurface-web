"""Geometry schematic and spectrum from the active preview."""
from html import escape

import numpy as np
import streamlit as st


def spectrum_chart(wavelengths, reflectance):
    wl = np.asarray(wavelengths, dtype=float)
    values = np.asarray(reflectance, dtype=float)
    if (wl.ndim != 1 or wl.size < 2 or wl.shape != values.shape
            or not np.isfinite([wl, values]).all() or not (np.diff(wl) > 0).all()):
        return "光谱数据不可用"
    peak = int(values.argmax())
    upper = max(0.1, np.ceil(values.max() * 10) / 10)
    lower = min(0, np.floor(values.min() * 10) / 10)
    x = 58 + 904 * (wl - wl[0]) / (wl[-1] - wl[0])
    y = 18 + 142 * (upper - values) / (upper - lower)
    points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
    grid = []
    for t in np.linspace(0, 1, 5):
        row = 18 + t * 142
        grid.append(f'<path d="M58 {row}H962" stroke="#dce2ee" stroke-dasharray="4 4"/>'
                    f'<text x="46" y="{row+4}" text-anchor="end">{upper-t*(upper-lower):.1%}</text>')
    for t in np.linspace(0, 1, 9):
        tick = wl[0] + t * (wl[-1] - wl[0])
        grid.append(f'<text x="{58+904*t}" y="187" text-anchor="middle">{tick:.0f}</text>')
    colors = ["#6637d4", "#4156ed", "#1aa7ed", "#08b79e", "#81bb34",
              "#ecbc18", "#fb8546", "#eb484f", "#b22c66"]
    stops = "".join(f'<stop offset="{i/8}" stop-color="{c}"/>' for i, c in enumerate(colors))
    return f"""<div class="lab-heading"><b>反射光谱</b><small>波长 / nm</small>
    <span>峰值反射率 <strong>{values[peak]:.1%}</strong> · {wl[peak]:g} nm</span></div>
    <div class="curve"><svg viewBox="0 0 1000 200" role="img" aria-label="反射光谱，横轴为波长，单位纳米">
    <defs><linearGradient id="band">{stops}</linearGradient>
    <linearGradient id="fade" x2="0" y2="1"><stop stop-color="white"/><stop offset="1" stop-color="white" stop-opacity=".05"/></linearGradient>
    <mask id="wash"><rect width="1000" height="165" fill="url(#fade)"/></mask></defs>
    <g font-size="13" fill="#64738c" font-family="Arial">{''.join(grid)}</g>
    <polygon points="58,160 {points} 962,160" mask="url(#wash)" fill="url(#band)" opacity=".48"/>
    <polyline points="{points}" stroke="url(#band)" stroke-width="3" stroke-linejoin="round" fill="none"/>
    <path d="M{x[peak]} {y[peak]}V160" stroke="#56617b" stroke-dasharray="4 4"/>
    <circle cx="{x[peak]}" cy="{y[peak]}" r="5" fill="#fff" stroke="#263855" stroke-width="2.5"/>
    </svg></div>"""


def structure_scene(geometry):
    """Axonometric schematic. Vertical scale is compressed to fit the viewport."""
    layers = []
    if "T_nm" in geometry:
        thickness = 12 + 0.11 * geometry["T_nm"]
        mirrors = (10, 6) if "top_pairs" in geometry else (1, 1)
        levels = [6] * mirrors[0] + [thickness] + [6] * mirrors[1]
        y = 135 + sum(levels) / 2
        for i, depth in enumerate(levels):
            fill = "#93d6fe" if i == mirrors[0] else ("#5566ab" if i % 2 else "#b9c8fc")
            layers.append(f'<path d="M80 {y}l194 76 194 -76v-{depth}l-194 76 -194 -76Z" fill="{fill}"/>')
            y -= depth
        layers.append(f'<path d="M80 {y}l194 76 194 -76 -194 -76Z" fill="url(#plate)"/>')
    else:
        scale = 62 / geometry["P_nm"]
        pillars = [(geometry["D_nm"], geometry["H_nm"], 0)] if "D_nm" in geometry else [
            (geometry["D1_nm"], geometry["H1_nm"], -0.24),
            (geometry["D2_nm"], geometry["H2_nm"], 0.24)]
        height_scale = min(scale, 100 / max(h for _, h, _ in pillars))
        center = 129 + max(h for _, h, _ in pillars) * height_scale / 2
        layers.append(f'<g transform="translate(274 {center})">'
                      '<path d="M-220 0L0 90 220 0V14L0 104 -220 14Z" fill="url(#edge)"/>'
                      '<path d="M-220 0L0 90 220 0 0 -90Z" fill="url(#plate)" stroke="#acccff"/>')
        for k in range(1, 5):
            layers.append(f'<path d="M{-220+44*k} {-18*k}l220 90 M{220-44*k} {-18*k}l-220 90" stroke="#f0f8ff" opacity=".28"/>')
        for row in range(9):
            for i in range(5):
                j = row - i
                if not 0 <= j < 5:
                    continue
                for diameter, height, offset in pillars:
                    x, y = (i-j+offset)*44, (row-4+offset)*18
                    r = diameter * scale / 2
                    h = height * height_scale
                    ry = r * 0.41
                    layers.append(f'<g transform="translate({x} {y})">'
                                  f'<ellipse cx="{r*.35}" cy="2" rx="{1.4*r}" ry="{ry*1.3}" fill="url(#shadow)"/>'
                                  f'<path d="M{-r} 0a{r} {ry} 0 0 0 {2*r} 0V{-h}H{-r}Z" fill="url(#metal)"/>'
                                  f'<ellipse cy="{-h}" rx="{r}" ry="{ry}" fill="url(#cap)" stroke="#d3f4ff" stroke-width=".9"/></g>')
        layers.append("</g>")
    return f"""<svg viewBox="0 0 548 276" role="img" aria-label="结构示意，非等比例">
    <defs>
    <linearGradient id="plate" x2="1" y2="1"><stop stop-color="#d7eeff"/><stop offset=".5" stop-color="#7995ee"/><stop offset="1" stop-color="#55e0e0"/></linearGradient>
    <linearGradient id="edge"><stop stop-color="#536ece"/><stop offset=".5" stop-color="#677adc"/><stop offset=".501" stop-color="#264298"/><stop offset="1" stop-color="#5686db"/></linearGradient>
    <linearGradient id="metal"><stop stop-color="#5b7cec"/><stop offset=".12" stop-color="#8ecfff"/><stop offset=".23" stop-color="#cdfbff"/><stop offset=".38" stop-color="#7dabfe"/><stop offset=".68" stop-color="#405ac4"/><stop offset=".91" stop-color="#263787"/><stop offset="1" stop-color="#9898fc"/></linearGradient>
    <linearGradient id="cap" x2=".6" y2="1"><stop stop-color="#fff"/><stop offset="1" stop-color="#79caff"/></linearGradient>
    <radialGradient id="shadow"><stop stop-color="#0b1b66" stop-opacity=".8"/><stop offset="1" stop-color="#0b1b66" stop-opacity="0"/></radialGradient>
    </defs>{''.join(layers)}</svg>"""


def render_preview(forward, color, channels, geometry, structure, material, substrate, angle, polarization):
    available = forward.spectrum_available and forward.rgb is not None
    chart = spectrum_chart(forward.wavelengths_nm, forward.reflectance) if forward.spectrum_available else "光谱不可用"
    label = color.upper() if available else "颜色不可用"
    rgb = "RGB  " + " / ".join(map(str, channels)) if available else ""
    context = f"{material.split()[0]} / {substrate.split()[0]}" if "P_nm" in geometry else structure
    dimensions = "".join(
        f'<span>{key[:-3]} <b>{value:g}</b> nm</span>' for key, value in geometry.items()
        if key.endswith("_nm"))
    route = forward.provenance.get("route_id", "")
    routes = {"rcwa_surrogate": "RCWA 训练代理", "ml_surrogate": "ML 代理",
              "lorentz_fano_fallback": "Lorentz / Fano", "fp_tmm": "薄膜 TMM",
              "far_field_postprocessing": "远场后处理"}
    source = routes.get(route, forward.provenance.get("route_label", "当前路线"))
    st.markdown(f"""<div class="workbench">
    <div class="lab-scene">
    <div class="lab-heading"><b>{escape(structure)}结构示意</b><small>非等比例</small></div>
    {structure_scene(geometry)}
    <div class="dims">{dimensions}</div></div>
    <div class="lab-result">
    <div class="lab-heading"><b>结构色预览</b><small>{escape(str(source))}</small></div>
    <div class="swatch" style="background:{color}"></div>
    <div class="color-code">{label}</div><div class="rgb-code">{rgb}</div>
    <div class="conditions"><span>{escape(context)}</span><span>{escape(polarization.split()[0])} · {angle:g}°</span></div></div>
    <div class="lab-spectrum">{chart}</div>
    </div>""", unsafe_allow_html=True)
