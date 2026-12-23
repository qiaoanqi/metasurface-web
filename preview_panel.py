"""Responsive chart of the actual preview spectrum."""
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
    x = 54 + 520 * (wl - wl[0]) / (wl[-1] - wl[0])
    y = 22 + 170 * (upper - values) / (upper - lower)
    points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(x, y))
    grid = []
    for t in np.linspace(0, 1, 5):
        row = 22 + t * 170
        tick = wl[0] + t * (wl[-1] - wl[0])
        grid.append(f'<path d="M54 {row}h520" stroke="#304153" stroke-dasharray="3 4"/>'
                    f'<text x="44" y="{row+4}" text-anchor="end">{upper-t*(upper-lower):.1%}</text>'
                    f'<text x="{54+520*t}" y="218" text-anchor="middle">{tick:.0f}</text>')
    return f"""<div class="legend"><strong>反射光谱</strong>
    <span>峰值 {values[peak]:.1%} · {wl[peak]:.0f} nm</span></div>
    <svg viewBox="0 0 604 234" role="img" aria-label="反射率随波长变化，横轴单位纳米">
    <defs><linearGradient id="spectralFill" x1="0" x2="0" y1="0" y2="1">
    <stop stop-color="#60e2cd" stop-opacity=".30"/><stop offset="1" stop-color="#60e2cd" stop-opacity="0"/>
    </linearGradient></defs>
    <g font-size="12" fill="#a8bbcf" font-family="monospace">{''.join(grid)}</g>
    <polygon points="54,192 {points} 574,192" fill="url(#spectralFill)"/>
    <polyline points="{points}" stroke="#6ce6cf" stroke-width="2.6" stroke-linejoin="round" fill="none"/>
    <circle cx="{x[peak]}" cy="{y[peak]}" r="4" fill="#fff" stroke="#6ce6cf" stroke-width="2"/>
    </svg>"""


def render_preview(forward, color, channels, geometry, material, substrate, angle, polarization):
    available = forward.spectrum_available and forward.rgb is not None
    chart = spectrum_chart(forward.wavelengths_nm, forward.reflectance) if forward.spectrum_available else "光谱不可用"
    label = color.upper() if available else "颜色不可用"
    rgb = f"RGB {channels}" if available else ""
    context = f"{material} / {substrate} · {polarization} · {angle:g}°"
    if forward.provenance.get("structure_type") == "fp":
        context = f"{polarization} · {angle:g}°"
    st.markdown(f"""<div class="optics">
    <section><div class="sample" style="background:{color}"></div>
    <div class="readout"><b>{label}</b>{rgb}<br>{escape(geometry)}</div></section>
    <section class="chart">{chart}<div style="color:#adc0d4;font-size:13px">{escape(context)}</div></section>
    </div>""", unsafe_allow_html=True)
