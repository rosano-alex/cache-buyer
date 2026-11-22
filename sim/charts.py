"""Plain SVG line charts, no plotting library."""

from __future__ import annotations

from pathlib import Path

import numpy as np

COLORS = {"ttl_30m": "#c0392b", "ttl_180m": "#e67e22", "shopper": "#2e86c1", "oracle": "#7f8c8d"}


def bucket_share(num: np.ndarray, *parts: np.ndarray, bucket: int = 10) -> np.ndarray:
    n = len(num) // bucket
    num_b = num[: n * bucket].reshape(n, bucket).sum(1)
    den_b = sum(p[: n * bucket].reshape(n, bucket).sum(1) for p in parts)
    return 100.0 * num_b / np.maximum(den_b, 1)


def bucket_mean(x: np.ndarray, bucket: int = 10) -> np.ndarray:
    n = len(x) // bucket
    return x[: n * bucket].reshape(n, bucket).mean(1)


def line_chart(
    path: Path,
    title: str,
    series: dict[str, np.ndarray],
    *,
    seconds_per_point: float,
    shade: tuple[float, float] | None = None,
    shade_label: str = "origin down",
    y_label: str = "",
    log_y: bool = False,
    width: int = 960,
    height: int = 300,
) -> None:
    left, right, top, bottom = 60, 20, 40, 50
    pw, ph = width - left - right, height - top - bottom
    n = max(len(s) for s in series.values())
    total_s = n * seconds_per_point
    ymax = max(float(np.nanmax(s)) for s in series.values()) or 1.0
    ymin = min(float(np.nanmin(s)) for s in series.values()) if log_y else 0.0
    if log_y:
        ymin = max(ymin, 1e-3)
        ymax = max(ymax, ymin * 10)

    def sx(t: float) -> float:
        return left + pw * t / total_s

    def sy(v: float) -> float:
        if log_y:
            v = max(v, ymin)
            frac = (np.log10(v) - np.log10(ymin)) / (np.log10(ymax) - np.log10(ymin))
        else:
            frac = v / ymax
        return top + ph * (1 - frac)

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif" font-size="12">',
             f'<rect width="{width}" height="{height}" fill="white"/>',
             f'<text x="{left}" y="22" font-size="14" font-weight="bold">{title}</text>']
    if shade:
        a, b = shade
        parts.append(f'<rect x="{sx(a):.1f}" y="{top}" width="{sx(b) - sx(a):.1f}" height="{ph}" fill="#e74c3c" fill-opacity="0.12"/>')
        parts.append(f'<text x="{sx(a) + 4:.1f}" y="{top + 14}" fill="#c0392b">{shade_label}</text>')
    parts.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}" stroke="#999"/>')
    parts.append(f'<line x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}" stroke="#999"/>')
    ticks = [ymin, ymax] if log_y else [0, ymax / 2, ymax]
    for v in ticks:
        parts.append(f'<text x="{left - 6}" y="{sy(v) + 4:.1f}" text-anchor="end" fill="#555">{v:.3g}</text>')
        parts.append(f'<line x1="{left}" y1="{sy(v):.1f}" x2="{left + pw}" y2="{sy(v):.1f}" stroke="#eee"/>')
    for h in range(int(total_s // 3600) + 1):
        parts.append(f'<text x="{sx(h * 3600):.1f}" y="{top + ph + 16}" text-anchor="middle" fill="#555">{h}h</text>')
    if y_label:
        parts.append(f'<text x="{left + pw}" y="{top + ph + 32}" text-anchor="end" fill="#777">{y_label}</text>')
    for name, s in series.items():
        pts = " ".join(f"{sx(i * seconds_per_point):.1f},{sy(float(v)):.1f}" for i, v in enumerate(s) if np.isfinite(v))
        parts.append(f'<polyline fill="none" stroke="{COLORS.get(name, "#333")}" stroke-width="1.2" points="{pts}"/>')
    x = left
    for name in series:
        parts.append(f'<rect x="{x}" y="{height - 14}" width="10" height="10" fill="{COLORS.get(name, "#333")}"/>')
        parts.append(f'<text x="{x + 14}" y="{height - 5}">{name}</text>')
        x += 14 + 8 * len(name) + 24
    parts.append("</svg>")
    path.write_text("\n".join(parts))
