"""Self-contained interactive HTML report generator for UNIVERSAL_LOG."""

from __future__ import annotations

import html
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _is_finite(val: Any) -> bool:
    try:
        return val is not None and math.isfinite(float(val))
    except (TypeError, ValueError):
        return False


def _fmt(val: Any, fmt_spec: str = ".4g", fallback: str = "N/A") -> str:
    if not _is_finite(val):
        return fallback
    return format(float(val), fmt_spec)


def _downsample_xy(
    x: np.ndarray,
    y: np.ndarray,
    max_points: int = 800,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic min-max bucket downsampling preserving spikes and endpoints."""
    n = len(x)
    if n <= max_points or max_points < 4:
        return x, y
    n_buckets = max(2, max_points // 2)
    edges = np.linspace(0, n, n_buckets + 1, dtype=int)
    keep: List[int] = [0]
    for i in range(n_buckets):
        a, b = int(edges[i]), int(edges[i + 1])
        if b <= a:
            continue
        seg = y[a:b]
        fin = np.where(np.isfinite(seg))[0]
        if len(fin) == 0:
            continue
        i_min = a + int(fin[int(np.argmin(seg[fin]))])
        i_max = a + int(fin[int(np.argmax(seg[fin]))])
        for idx in sorted({i_min, i_max}):
            if idx != keep[-1]:
                keep.append(idx)
    if keep[-1] != n - 1:
        keep.append(n - 1)
    idx_arr = np.asarray(keep, dtype=int)
    return x[idx_arr], y[idx_arr]


def _series_svg(
    ctrl: np.ndarray,
    vals: np.ndarray,
    *,
    svg_id: str,
    title: str,
    control_name: str,
    y_label: str,
    t0_val: Optional[float],
    cascade_marks: List[Tuple[str, float]],
    mean_pre: Optional[float] = None,
    mean_post: Optional[float] = None,
    stroke_color: str = "#1d4ed8",
) -> str:
    mask = np.isfinite(ctrl) & np.isfinite(vals)
    if int(np.sum(mask)) < 2:
        return f"<div class='empty-box'>Insufficient finite points for {_esc(title)}</div>"

    cx = np.asarray(ctrl[mask], dtype=float)
    cy = np.asarray(vals[mask], dtype=float)
    order = np.argsort(cx, kind="mergesort")
    cx, cy = cx[order], cy[order]
    dx, dy = _downsample_xy(cx, cy, max_points=800)

    width, height = 920.0, 310.0
    pad_l, pad_r, pad_t, pad_b = 64.0, 24.0, 28.0, 40.0
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xmin, xmax = float(np.min(cx)), float(np.max(cx))
    if xmax <= xmin:
        xmax = xmin + 1.0
    ymin, ymax = float(np.min(cy)), float(np.max(cy))
    if ymax <= ymin:
        ymin -= 1.0
        ymax += 1.0
    ymargin = 0.08 * (ymax - ymin)
    ymin -= ymargin
    ymax += ymargin

    def sx(v: float) -> float:
        return pad_l + (v - xmin) / (xmax - xmin) * pw

    def sy(v: float) -> float:
        return pad_t + (ymax - v) / (ymax - ymin) * ph

    pts = " ".join(f"{sx(float(x)):.2f},{sy(float(y)):.2f}" for x, y in zip(dx, dy))
    area_pts = (
        f"{sx(float(dx[0])):.2f},{(pad_t + ph):.2f} "
        + pts
        + f" {sx(float(dx[-1])):.2f},{(pad_t + ph):.2f}"
    )

    grid_lines: List[str] = []
    for k in range(5):
        frac = k / 4.0
        yg = pad_t + frac * ph
        yval = ymax - frac * (ymax - ymin)
        grid_lines.append(
            f"<line x1='{pad_l:.1f}' y1='{yg:.1f}' x2='{(width - pad_r):.1f}' y2='{yg:.1f}' "
            f"stroke='#e2e8f0' stroke-width='1'/>"
            f"<text x='{(pad_l - 8):.1f}' y='{(yg + 4):.1f}' text-anchor='end' "
            f"class='svg-tick'>{_fmt(yval, '.3g')}</text>"
        )
    for k in range(6):
        frac = k / 5.0
        xg = pad_l + frac * pw
        xval = xmin + frac * (xmax - xmin)
        grid_lines.append(
            f"<line x1='{xg:.1f}' y1='{pad_t:.1f}' x2='{xg:.1f}' y2='{(height - pad_b):.1f}' "
            f"stroke='#f1f5f9' stroke-width='1'/>"
            f"<text x='{xg:.1f}' y='{(height - pad_b + 16):.1f}' text-anchor='middle' "
            f"class='svg-tick'>{_fmt(xval, '.4g')}</text>"
        )

    means_svg = ""
    if _is_finite(t0_val) and xmin <= float(t0_val) <= xmax:
        xt0 = sx(float(t0_val))
        if _is_finite(mean_pre):
            ypre = max(pad_t, min(pad_t + ph, sy(float(mean_pre))))
            means_svg += (
                f"<line x1='{pad_l:.1f}' y1='{ypre:.1f}' x2='{xt0:.1f}' y2='{ypre:.1f}' "
                f"stroke='#0284c7' stroke-width='1.8' stroke-dasharray='6,4'/>"
            )
        if _is_finite(mean_post):
            ypost = max(pad_t, min(pad_t + ph, sy(float(mean_post))))
            means_svg += (
                f"<line x1='{xt0:.1f}' y1='{ypost:.1f}' x2='{(width - pad_r):.1f}' y2='{ypost:.1f}' "
                f"stroke='#ea580c' stroke-width='1.8' stroke-dasharray='6,4'/>"
            )

    cascade_svg = ""
    label_offsets = {"T-2": 12, "T-1": 24, "T+1": 24, "T+2": 12}
    for label, cval in cascade_marks:
        if _is_finite(cval) and xmin <= float(cval) <= xmax:
            xc = sx(float(cval))
            dy_off = label_offsets.get(label, 14)
            cascade_svg += (
                f"<line x1='{xc:.1f}' y1='{pad_t:.1f}' x2='{xc:.1f}' y2='{(height - pad_b):.1f}' "
                f"stroke='#94a3b8' stroke-width='1.2' stroke-dasharray='3,3'/>"
                f"<text x='{(xc + 3):.1f}' y='{(pad_t + dy_off):.1f}' class='svg-cas'>{_esc(label)}</text>"
            )

    t0_svg = ""
    if _is_finite(t0_val) and xmin <= float(t0_val) <= xmax:
        xt0 = sx(float(t0_val))
        t0_svg = (
            f"<line x1='{xt0:.1f}' y1='{(pad_t - 4):.1f}' x2='{xt0:.1f}' y2='{(height - pad_b):.1f}' "
            f"stroke='#dc2626' stroke-width='2.3'/>"
            f"<rect x='{min(width - pad_r - 92, max(pad_l, xt0 - 46)):.1f}' y='4' width='92' height='19' rx='4' fill='#dc2626'/>"
            f"<text x='{min(width - pad_r - 46, max(pad_l + 46, xt0)):.1f}' y='17' text-anchor='middle' "
            f"fill='#ffffff' font-size='11' font-weight='700'>T0={_fmt(t0_val, '.4g')}</text>"
        )

    payload_pts = json.dumps(
        [[round(float(x), 6), round(float(y), 6)] for x, y in zip(dx, dy)],
        separators=(",", ":"),
    )

    return f"""
<div class="chart-wrap">
  <div class="chart-head">
    <span class="chart-title">{_esc(title)}</span>
    <span class="chart-tooltip" id="{_esc(svg_id)}_tip">Hover over chart to inspect values</span>
  </div>
  <svg id="{_esc(svg_id)}" viewBox="0 0 {int(width)} {int(height)}" class="series-svg"
       data-xmin="{xmin}" data-xmax="{xmax}" data-padl="{pad_l}" data-pw="{pw}"
       data-pts='{payload_pts}'>
    <defs>
      <linearGradient id="{_esc(svg_id)}_grad" x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stop-color="{stroke_color}" stop-opacity="0.18"/>
        <stop offset="100%" stop-color="{stroke_color}" stop-opacity="0.01"/>
      </linearGradient>
    </defs>
    <rect x="{pad_l:.1f}" y="{pad_t:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#ffffff" stroke="#cbd5e1"/>
    {''.join(grid_lines)}
    <polygon points="{area_pts}" fill="url(#{_esc(svg_id)}_grad)"/>
    <polyline fill="none" stroke="{stroke_color}" stroke-width="1.8" points="{pts}"/>
    {means_svg}
    {cascade_svg}
    {t0_svg}
    <line id="{_esc(svg_id)}_cross" x1="0" y1="{pad_t:.1f}" x2="0" y2="{(height - pad_b):.1f}"
          stroke="#0f172a" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>
    <text x="{(pad_l + pw / 2):.1f}" y="{(height - 5):.1f}" text-anchor="middle" class="svg-axis">{_esc(control_name)}</text>
    <text x="16" y="{(pad_t + ph / 2):.1f}" text-anchor="middle" transform="rotate(-90 16 {(pad_t + ph / 2):.1f})" class="svg-axis">{_esc(y_label)}</text>
  </svg>
</div>
"""


def _null_bars_svg(observed_d: float, falsif: Dict[str, Any]) -> str:
    wn = falsif.get("white_noise_null", {}) if isinstance(falsif, dict) else {}
    sh = falsif.get("shuffled_target_null", {}) if isinstance(falsif, dict) else {}
    pc = falsif.get("permuted_control_same_cut", {}) if isinstance(falsif, dict) else {}
    ar1 = falsif.get("ar1_surrogate_null", {}) if isinstance(falsif, dict) else {}

    items = [
        ("Observed |d|", abs(observed_d) if _is_finite(observed_d) else 0.0, "#1d4ed8"),
        ("AR(1) Null p95 |d|", float(ar1.get("ar1_null_p95_abs_d")) if _is_finite(ar1.get("ar1_null_p95_abs_d")) else 0.0, "#64748b"),
        ("White-Noise Null |d|", abs(float(wn.get("cohen_d"))) if _is_finite(wn.get("cohen_d")) else 0.0, "#64748b"),
        ("Shuffled Null |d|", abs(float(sh.get("cohen_d"))) if _is_finite(sh.get("cohen_d")) else 0.0, "#64748b"),
        ("Permuted Cut Med |d|", abs(float(pc.get("d_permuted_median"))) if _is_finite(pc.get("d_permuted_median")) else 0.0, "#94a3b8"),
    ]
    vmax = max([v for _, v, _ in items] + [0.5]) * 1.12
    w, h = 440.0, 195.0
    pad_l, pad_r, pad_t = 152.0, 56.0, 14.0
    bw = w - pad_l - pad_r
    rows_svg: List[str] = []
    for idx, (label, val, color) in enumerate(items):
        y = pad_t + idx * 34.0
        bar_w = max(2.0, (val / vmax) * bw) if vmax > 0 else 2.0
        rows_svg.append(
            f"<text x='{(pad_l - 8):.1f}' y='{(y + 16):.1f}' text-anchor='end' class='svg-tick'>{_esc(label)}</text>"
            f"<rect x='{pad_l:.1f}' y='{y + 3:.1f}' width='{bw:.1f}' height='18' rx='4' fill='#f1f5f9'/>"
            f"<rect x='{pad_l:.1f}' y='{y + 3:.1f}' width='{bar_w:.1f}' height='18' rx='4' fill='{color}'/>"
            f"<text x='{(pad_l + bar_w + 6):.1f}' y='{(y + 16):.1f}' class='svg-tick-bold'>{val:.3f}</text>"
        )
    if _is_finite(observed_d) and abs(observed_d) > 0:
        half_x = pad_l + (0.5 * abs(observed_d) / vmax) * bw
        rows_svg.append(
            f"<line x1='{half_x:.1f}' y1='{pad_t:.1f}' x2='{half_x:.1f}' y2='{(h - 14):.1f}' "
            f"stroke='#dc2626' stroke-width='1.3' stroke-dasharray='4,3'/>"
            f"<text x='{half_x:.1f}' y='{(h - 2):.1f}' text-anchor='middle' fill='#dc2626' font-size='10'>0.5 * |d_obs|</text>"
        )
    return f"<svg viewBox='0 0 {int(w)} {int(h)}' class='bar-svg'>{''.join(rows_svg)}</svg>"


def _multi_window_svg(falsif: Dict[str, Any], ctrl: np.ndarray) -> str:
    mw = falsif.get("multi_window", {}) if isinstance(falsif, dict) else {}
    vals = [float(v) for v in mw.get("threshold_values", []) if _is_finite(v)]
    if len(vals) == 0 or len(ctrl) == 0:
        return "<div class='empty-box'>No multi-window thresholds recorded.</div>"
    xmin, xmax = float(np.nanmin(ctrl)), float(np.nanmax(ctrl))
    if xmax <= xmin:
        xmax = xmin + 1.0
    w, h = 440.0, 120.0
    pad_l, pad_r = 28.0, 28.0
    pw = w - pad_l - pad_r
    dots: List[str] = []
    for i, v in enumerate(vals):
        x = pad_l + max(0.0, min(1.0, (v - xmin) / (xmax - xmin))) * pw
        y = 34.0 + i * 18.0
        dots.append(
            f"<circle cx='{x:.1f}' cy='{y:.1f}' r='5.5' fill='#0284c7'/>"
            f"<text x='{(x + 9):.1f}' y='{(y + 4):.1f}' class='svg-tick'>w#{i+1}: {_fmt(v, '.4g')}</text>"
        )
    return (
        f"<svg viewBox='0 0 {int(w)} {int(h)}' class='bar-svg'>"
        f"<line x1='{pad_l:.1f}' y1='96' x2='{(w - pad_r):.1f}' y2='96' stroke='#94a3b8' stroke-width='2'/>"
        f"<text x='{pad_l:.1f}' y='112' class='svg-tick'>{_fmt(xmin, '.4g')}</text>"
        f"<text x='{(w - pad_r):.1f}' y='112' text-anchor='end' class='svg-tick'>{_fmt(xmax, '.4g')}</text>"
        f"{''.join(dots)}</svg>"
    )


def render_html_report(
    result: Dict[str, Any],
    control: Sequence[float],
    target: Sequence[float],
    active_control: Optional[Sequence[float]] = None,
    active_target: Optional[Sequence[float]] = None,
) -> str:
    """Render a completely standalone interactive HTML5/SVG report from analyze() output."""
    uc = result.get("universal_contract", {})
    scan = result.get("scan", {})
    level_scan = result.get("level_shift_scan", {})
    structural = result.get("structural_scans", {})
    mv = result.get("multivariate_scan", {})
    mt = result.get("multi_thresholds", {})
    cascade = result.get("cascade", {})
    levels = result.get("levels", {})
    falsif = result.get("falsification", {})
    wf = result.get("walk_forward", {})
    grade_info = result.get("grade", {})
    tlog = result.get("t_log_target", {})
    manifest = result.get("manifest", {})
    invar = result.get("invariance_rename_test", {})

    ctrl_arr = np.asarray(control, dtype=float)
    tgt_arr = np.asarray(target, dtype=float)
    control_name = str(uc.get("control", "control"))
    target_name = str(uc.get("target", "target"))
    grade = str(grade_info.get("grade", "D"))
    verdict = str(grade_info.get("verdict", ""))
    detector = str(scan.get("detector", "level_shift"))
    t0_val = scan.get("control_value") if scan.get("status") == "ok" else None

    cascade_marks: List[Tuple[str, float]] = []
    if isinstance(cascade, dict):
        for key, label in [
            ("T_minus2", "T-2"),
            ("T_minus1", "T-1"),
            ("T_plus1", "T+1"),
            ("T_plus2", "T+2"),
        ]:
            c_item = cascade.get(key, {})
            if isinstance(c_item, dict) and _is_finite(c_item.get("control_value")):
                cascade_marks.append((label, float(c_item["control_value"])))

    raw_svg = _series_svg(
        ctrl_arr,
        tgt_arr,
        svg_id="raw_chart",
        title=f"Raw Series: {target_name} vs {control_name}",
        control_name=control_name,
        y_label=target_name,
        t0_val=float(t0_val) if _is_finite(t0_val) else None,
        cascade_marks=cascade_marks,
        mean_pre=scan.get("mean_pre") if detector == "level_shift" else None,
        mean_post=scan.get("mean_post") if detector == "level_shift" else None,
        stroke_color="#1d4ed8",
    )

    active_svg_block = ""
    if active_target is not None and detector in ("deseasonalized_shift", "volatility_shift"):
        act_c = np.asarray(active_control if active_control is not None else ctrl_arr, dtype=float)
        act_y = np.asarray(active_target, dtype=float)
        if len(act_c) == len(act_y) and len(act_y) >= 2:
            active_svg_block = _series_svg(
                act_c,
                act_y,
                svg_id="active_chart",
                title=f"Active Channel ({detector}): Transformed Signal + Threshold T0",
                control_name=control_name,
                y_label=f"{target_name} ({detector})",
                t0_val=float(t0_val) if _is_finite(t0_val) else None,
                cascade_marks=cascade_marks,
                mean_pre=scan.get("mean_pre"),
                mean_post=scan.get("mean_post"),
                stroke_color="#0f766e",
            )

    grade_palette = {
        "A": ("#15803d", "#dcfce7", "#86efac"),
        "B": ("#0369a1", "#e0f2fe", "#7dd3fc"),
        "C": ("#b45309", "#fef3c7", "#fcd34d"),
        "D": ("#b91c1c", "#fee2e2", "#fca5a5"),
    }.get(grade, ("#475569", "#f1f5f9", "#cbd5e1"))

    reasons = grade_info.get("reasons", []) or []
    reasons_html = (
        "<ul>" + "".join(f"<li>{_esc(r)}</li>" for r in reasons) + "</ul>"
        if reasons
        else "<p class='ok-msg'>All quantitative and falsification criteria satisfied under this protocol.</p>"
    )

    checks = grade_info.get("checks", {}) or {}
    checks_html = "".join(
        f"<span class='chk {'chk-ok' if ok else 'chk-fail'}'>"
        f"{'&#10003;' if ok else '&#10007;'} {_esc(k)}</span>"
        for k, ok in checks.items()
    )

    null_svg = _null_bars_svg(float(scan.get("cohen_d", 0.0)) if _is_finite(scan.get("cohen_d")) else 0.0, falsif)
    mw_svg = _multi_window_svg(falsif, ctrl_arr)

    # Structural channels table rows
    chan_rows: List[str] = []
    channels = [
        ("level_shift", level_scan, "cohen_d"),
        ("detrended_jump", structural.get("detrended_jump", {}), "effect_d"),
        ("slope_break", structural.get("slope_break", {}), "t_stat"),
        ("volatility_shift", structural.get("volatility_shift", {}), "cohen_d"),
        ("deseasonalized_shift", structural.get("deseasonalized_shift", {}), "cohen_d"),
    ]
    for cname, cdata, stat_key in channels:
        if not isinstance(cdata, dict):
            continue
        is_selected = cname == detector and scan.get("status") == "ok"
        badge = "<span class='pill-primary'>PRIMARY</span>" if is_selected else ""
        extra_parts: List[str] = []
        if cdata.get("null_model"):
            extra_parts.append(str(cdata["null_model"]))
        if cname == "deseasonalized_shift" and _is_finite(cdata.get("dominant_power_fraction")):
            extra_parts.append(f"dom_fft={_fmt(cdata.get('dominant_power_fraction'), '.3f')}")
        elif "note" in cdata and cdata.get("status") != "ok":
            extra_parts.append(str(cdata.get("note", "")))
        p_raw_c = cdata.get("p_channel_raw", cdata.get("p_scan_null"))
        p_scr_c = cdata.get("p_screen")
        p_ref_c = cdata.get("p_refined")
        p_adj_c = cdata.get("p_channel_adjusted")
        chan_rows.append(
            f"<tr class='{'row-active' if is_selected else ''}'>"
            f"<td><code>{_esc(cname)}</code> {badge}</td>"
            f"<td>{_esc(cdata.get('status', 'N/A'))}</td>"
            f"<td>{_fmt(cdata.get('control_value'), '.4g')}</td>"
            f"<td><code>{_esc(stat_key)}</code>={_fmt(cdata.get(stat_key), '.3f')}</td>"
            f"<td>{_fmt(p_scr_c, '.4f')}</td>"
            f"<td>{_fmt(p_ref_c, '.4f')}</td>"
            f"<td>{_fmt(p_adj_c if p_adj_c is not None else p_raw_c, '.4f')}</td>"
            f"<td class='muted'>{_esc(' · '.join(extra_parts))}</td>"
            f"</tr>"
        )

    # Cascade table rows
    cas_rows: List[str] = []
    for key in ["T_minus2", "T_minus1", "T_plus1", "T_plus2"]:
        item = cascade.get(key, {}) if isinstance(cascade, dict) else {}
        if isinstance(item, dict):
            cas_rows.append(
                f"<tr><td><code>{_esc(key)}</code></td>"
                f"<td>{_fmt(item.get('control_value'), '.4g')}</td>"
                f"<td>{_esc(item.get('idx', 'N/A'))}</td></tr>"
            )

    # Levels L1..L7 summary cards
    l1 = levels.get("L1_direction", {})
    l2 = levels.get("L2_magnitude", {})
    l3 = levels.get("L3_regime", {})
    l4 = levels.get("L4_signal", {})
    l5 = levels.get("L5_complexity", {})
    l6 = levels.get("L6_prediction", {})
    l7 = levels.get("L7_interactions", {})
    l7_sum = l7.get("summary", {}) if isinstance(l7, dict) else {}

    # Top estimators from target (exploratory opt-in) or L5 single-pass contrast (default)
    raw_est = result.get("estimators_by_flux", {}) or {}
    est_target = raw_est.get(target_name, {}) if isinstance(raw_est.get(target_name), dict) else {}
    est_items = [(k, v) for k, v in est_target.items() if _is_finite(v)]

    # Build L5 roughness contrast table (shown on default path)
    l5_contrast = l5.get("contrast", {}) if l5.get("status") == "ok" else {}
    l5_dim_items = [(k, v) for k, v in l5_contrast.items() if v.get("is_dimension_estimator") and _is_finite(v.get("delta"))]
    l5_dim_items.sort(key=lambda x: abs(x[1]["delta"]), reverse=True)
    if l5_dim_items:
        l5_rows_html = (
            "<table class='tbl'><tr><th>Estimator</th><th>Left of T₀</th><th>Right of T₀</th><th>Δ</th></tr>"
            + "".join(
                f"<tr><td>{_esc(k)}</td><td>{_fmt(v['value_left'], '.4f')}</td>"
                f"<td>{_fmt(v['value_right'], '.4f')}</td>"
                f"<td style='color:{('var(--up)' if v['delta']>0 else 'var(--dn)')}'>{_fmt(v['delta'], '+.4f')}</td></tr>"
                for k, v in l5_dim_items
            )
            + "</table>"
            + f"<p class='muted'>Single-pass roughness description ({l5.get('n_left')}/{l5.get('n_right')} pts). Does not vote in grade.</p>"
        )
    else:
        l5_rows_html = "<div class='empty-box'>L5 roughness contrast not available (segments too short).</div>"

    if est_items:
        est_rows = "<div class='est-grid'>" + "".join(
            f"<div class='est-item'><span class='est-k'>{_esc(k)}</span>"
            f"<span class='est-v'>{_fmt(v, '.4f')}</span></div>"
            for k, v in est_items
        ) + "</div>"
    else:
        est_rows = (
            "<div class='empty-box'>Full 29 complexity estimators disabled on default path "
            "(enable with <code>run_complexity_diagnostics=True</code> or <code>--complexity-diagnostics</code>).</div>"
        )

    mw_info = falsif.get("multi_window", {}) if isinstance(falsif, dict) else {}
    ar1_info = falsif.get("ar1_surrogate_null", {}) if isinstance(falsif, dict) else {}
    trend_info = falsif.get("trend_spearman", {}) if isinstance(falsif, dict) else {}

    multi_thr_list = mt.get("thresholds", []) if isinstance(mt, dict) else []
    mt_html = (
        ", ".join(f"{_fmt(t.get('control_value'), '.4g')} (d={_fmt(t.get('cohen_d'), '.2f')})" for t in multi_thr_list)
        if multi_thr_list
        else "Single / none detected"
    )

    # Calibrated falsified multi-regime section (v7.7.0+)
    mr = result.get("multi_regime", {}) if isinstance(result.get("multi_regime"), dict) else {}
    mr_verdict = str(mr.get("verdict", "disabled"))
    mr_bps = mr.get("breakpoints", []) or []
    mr_regs = mr.get("regimes", []) or []
    mr_svg_html = ""
    if mr_bps and len(ctrl_arr) >= 2:
        # Render interactive SVG with alternating shaded regime bands + plateau means + vertical breaks
        mr_ctrl = np.asarray(active_control if active_control is not None else ctrl_arr, dtype=float)
        mr_vals = np.asarray(active_target if active_target is not None else tgt_arr, dtype=float)
        mmask = np.isfinite(mr_ctrl) & np.isfinite(mr_vals)
        if int(np.sum(mmask)) >= 2:
            mcx = mr_ctrl[mmask]
            mcy = mr_vals[mmask]
            mord = np.argsort(mcx, kind="mergesort")
            mcx, mcy = mcx[mord], mcy[mord]
            mdx, mdy = _downsample_xy(mcx, mcy, max_points=800)
            mw_w, mw_h = 920.0, 290.0
            mpl, mpr, mpt, mpb = 64.0, 24.0, 28.0, 38.0
            mpw, mph = mw_w - mpl - mpr, mw_h - mpt - mpb
            mxmin, mxmax = float(np.min(mcx)), float(np.max(mcx))
            if mxmax <= mxmin:
                mxmax = mxmin + 1.0
            mymin, mymax = float(np.min(mcy)), float(np.max(mcy))
            if mymax <= mymin:
                mymin -= 1.0
                mymax += 1.0
            mym = 0.08 * (mymax - mymin)
            mymin -= mym
            mymax += mym
            msx = lambda v: mpl + (v - mxmin) / (mxmax - mxmin) * mpw
            msy = lambda v: mpt + (mymax - v) / (mymax - mymin) * mph
            band_colors = ["rgba(59,130,246,0.08)", "rgba(16,185,129,0.09)", "rgba(245,158,11,0.09)", "rgba(139,92,246,0.08)", "rgba(236,72,153,0.08)"]
            bands_svg = []
            for ri, reg in enumerate(mr_regs):
                x0_r = max(mxmin, float(reg.get("start_control", mxmin)))
                x1_r = min(mxmax, float(reg.get("end_control", mxmax)))
                rx0, rx1 = msx(x0_r), msx(x1_r)
                rmean = reg.get("mean")
                col_b = band_colors[ri % len(band_colors)]
                bands_svg.append(f"<rect x='{rx0:.1f}' y='{mpt:.1f}' width='{max(1.0, rx1-rx0):.1f}' height='{mph:.1f}' fill='{col_b}'/>")
                if _is_finite(rmean):
                    ry = msy(float(rmean))
                    bands_svg.append(f"<line x1='{rx0:.1f}' y1='{ry:.1f}' x2='{rx1:.1f}' y2='{ry:.1f}' stroke='#0f766e' stroke-width='2' stroke-dasharray='6 3'/>")
                    bands_svg.append(f"<text x='{(rx0+rx1)/2:.1f}' y='{max(mpt+12, ry-5):.1f}' text-anchor='middle' class='svg-cas'>R{ri+1}: {_fmt(rmean, '.3g')}</text>")
            bp_lines = []
            for bi, bp in enumerate(mr_bps):
                bv = float(bp.get("control_value", mxmin))
                bx = msx(bv)
                bp_lines.append(
                    f"<line x1='{bx:.1f}' y1='{mpt:.1f}' x2='{bx:.1f}' y2='{mpt+mph:.1f}' stroke='#dc2626' stroke-width='2' stroke-dasharray='4 3'/>"
                    f"<text x='{bx:.1f}' y='{mpt-8:.1f}' text-anchor='middle' class='svg-tick-bold' fill='#dc2626'>B{bi+1}={_fmt(bv, '.4g')}</text>"
                )
            mpts = " ".join(f"{msx(float(x)):.2f},{msy(float(y)):.2f}" for x, y in zip(mdx, mdy))
            mr_svg_html = (
                f"<div class='chart-wrap'>"
                f"<div class='chart-head'><span class='chart-title'>Calibrated Multi-Regime Segmentation ({len(mr_bps)} confirmed breaks, {len(mr_regs)} regimes)</span>"
                f"<span class='chart-tooltip'>Marriott-Pope AR(1)/ARIMA surrogates + Holm</span></div>"
                f"<svg id='svg_multi_regime' viewBox='0 0 {mw_w:.0f} {mw_h:.0f}' class='series-svg' style='background:#fff;border:1px solid #e2e8f0;border-radius:8px;'>"
                f"{''.join(bands_svg)}"
                f"<polyline fill='none' stroke='#1d4ed8' stroke-width='1.8' points='{mpts}'/>"
                f"{''.join(bp_lines)}"
                f"<line x1='{mpl:.1f}' y1='{mpt+mph:.1f}' x2='{mpl+mpw:.1f}' y2='{mpt+mph:.1f}' stroke='#94a3b8' stroke-width='1'/>"
                f"<text x='{mpl:.1f}' y='{mw_h-10:.1f}' class='svg-tick'>{_fmt(mxmin, '.4g')}</text>"
                f"<text x='{mpl+mpw:.1f}' y='{mw_h-10:.1f}' text-anchor='end' class='svg-tick'>{_fmt(mxmax, '.4g')}</text>"
                f"</svg></div>"
            )

    if mr_bps:
        mr_bp_rows = "".join(
            f"<tr><td><code>B{i+1}</code></td><td><strong>{_fmt(bp.get('control_value'), '.4g')}</strong> (idx={_esc(bp.get('idx'))})</td>"
            f"<td>{_fmt(bp.get('cohen_d'), '+.2f')}</td><td><code>{_esc(bp.get('surrogate_model'))}</code></td>"
            f"<td>{_fmt(bp.get('p_scan_holm'), '.4f')}</td><td>{_fmt(bp.get('p_surrogate_holm'), '.4f')}</td></tr>"
            for i, bp in enumerate(mr_bps)
        )
        mr_table_html = (
            "<table><thead><tr><th>Break</th><th>Control Value</th><th>Cohen's d</th><th>Surrogate</th><th>p scan (Holm)</th><th>p surr (Holm)</th></tr></thead>"
            f"<tbody>{mr_bp_rows}</tbody></table>"
        )
    else:
        mr_table_html = (
            f"<div class='empty-box'>Multi-regime verdict: <code>{_esc(mr_verdict)}</code> "
            f"(proposed={_esc(mr.get('n_candidates_proposed', 0))}, pruned={_esc(mr.get('n_candidates_pruned', 0))}, confirmed=0).</div>"
        )

    length_policy = uc.get("length_policy", {}) if isinstance(uc.get("length_policy"), dict) else {}
    length_warn_html = ""
    if length_policy.get("below_min_length"):
        length_warn_html = (
            "<div class='warn-banner'>"
            f"<strong>Exploratory sample-size warning:</strong> n={_esc(length_policy.get('n', uc.get('n')))} "
            f"&lt; min_length={_esc(length_policy.get('min_length'))}. "
            "Threshold grades and stability metrics on short series should be treated as exploratory."
            "</div>"
        )

    mv_surr = mv.get("multivariate_surrogate_null", {}) if isinstance(mv, dict) else {}
    mv_summary_html = (
        f"<strong>Multivariate scan (v7.8.0):</strong> status={_esc(mv.get('status', 'N/A'))}, "
        f"verdict=<code>{_esc(mv.get('verdict', 'N/A'))}</code>, T0={_fmt(mv.get('control_value'), '.4g')}, "
        f"composite_d={_fmt(mv.get('composite_effect'), '.3f')}, p_perm={_fmt(mv.get('p_permutation_scan_corrected'), '.4f')}, "
        f"p_surr={_fmt(mv.get('p_multivariate_surrogate'), '.4f')} "
        f"(mean|r|={_fmt(mv_surr.get('mean_abs_cross_corr'), '.2f')})"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>UNIVERSAL_LOG Report — {_esc(target_name)} vs {_esc(control_name)} (Grade {_esc(grade)})</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --border: #e2e8f0;
    --text: #0f172a; --muted: #64748b; --accent: #1d4ed8;
    --grade-fg: {grade_palette[0]}; --grade-bg: {grade_palette[1]}; --grade-bd: {grade_palette[2]};
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1180px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  .hero {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 20px 24px; display: flex; flex-wrap: wrap; justify-content: space-between;
    align-items: center; gap: 16px; box-shadow: 0 1px 3px rgba(15,23,42,0.05);
  }}
  .hero h1 {{ margin: 0 0 4px 0; font-size: 1.35rem; letter-spacing: -0.01em; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; margin: 0; }}
  .grade-box {{
    display: flex; align-items: center; gap: 14px; padding: 10px 16px; border-radius: 12px;
    background: var(--grade-bg); border: 1.5px solid var(--grade-bd); color: var(--grade-fg);
  }}
  .grade-letter {{ font-size: 2.1rem; font-weight: 800; line-height: 1; }}
  .grade-meta {{ font-size: 0.85rem; max-width: 340px; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(165px, 1fr)); gap: 12px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .kpi-label {{ font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .kpi-val {{ font-size: 1.18rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }}
  .kpi-sub {{ font-size: 0.78rem; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 1px 2px rgba(15,23,42,0.03);
  }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 1.05rem; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(430px, 1fr)); gap: 16px; }}
  .chart-wrap {{ margin-bottom: 14px; }}
  .chart-head {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; font-size: 0.88rem; }}
  .chart-title {{ font-weight: 600; }}
  .chart-tooltip {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.8rem; color: var(--muted); }}
  .series-svg, .bar-svg {{ width: 100%; height: auto; display: block; }}
  .svg-tick {{ font-size: 10.5px; fill: #475569; font-family: ui-monospace, monospace; }}
  .svg-tick-bold {{ font-size: 10.5px; fill: #0f172a; font-weight: 700; font-family: ui-monospace, monospace; }}
  .svg-axis {{ font-size: 11px; fill: #334155; font-weight: 600; }}
  .svg-cas {{ font-size: 10px; fill: #475569; font-weight: 700; }}
  .checks {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0; }}
  .chk {{ font-size: 0.78rem; padding: 3px 9px; border-radius: 999px; font-weight: 600; }}
  .chk-ok {{ background: #dcfce7; color: #166534; }}
  .chk-fail {{ background: #fee2e2; color: #991b1b; }}
  .ok-msg {{ color: #166534; font-weight: 600; margin: 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 0.78rem; text-transform: uppercase; }}
  .row-active {{ background: #eff6ff; }}
  .pill-primary {{ background: #1d4ed8; color: #fff; font-size: 0.68rem; padding: 2px 6px; border-radius: 4px; font-weight: 700; }}
  .muted {{ color: var(--muted); font-size: 0.82rem; }}
  .levels-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }}
  .lvl {{ border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; background: #fcfdff; }}
  .lvl strong {{ display: block; font-size: 0.84rem; margin-bottom: 4px; color: #1e293b; }}
  .lvl span {{ font-size: 0.82rem; color: #475569; }}
  .est-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); gap: 6px; max-height: 260px; overflow-y: auto; }}
  .est-item {{ display: flex; justify-content: space-between; font-size: 0.8rem; padding: 4px 8px; background: #f8fafc; border-radius: 6px; }}
  .est-k {{ color: #334155; }}
  .est-v {{ font-family: ui-monospace, monospace; font-weight: 600; }}
  .empty-box {{ padding: 16px; background: #f1f5f9; border-radius: 8px; color: var(--muted); font-size: 0.86rem; }}
  .warn-banner {{ padding: 11px 16px; background: #fef3c7; border: 1px solid #f59e0b; border-radius: 10px; color: #92400e; font-size: 0.86rem; }}
  code {{ font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.84em; background: #f1f5f9; padding: 1px 4px; border-radius: 4px; }}
  footer {{ text-align: center; color: var(--muted); font-size: 0.78rem; padding: 8px 0 18px; }}
</style>
</head>
<body>
<div class="container">
  <section class="hero">
    <div>
      <h1>UNIVERSAL_LOG <code>v{_esc(result.get('version', '7.9.0'))}</code></h1>
      <p class="subtitle">
        Control: <strong>{_esc(control_name)}</strong> &middot;
        Target: <strong>{_esc(target_name)}</strong> &middot;
        n = <strong>{_esc(uc.get('n'))}</strong> &middot;
        Fluxes: <strong>{_esc(len(uc.get('fluxes', [])))}</strong> &middot;
        Mode: <strong>{_esc(manifest.get('mode'))}</strong>
      </p>
    </div>
    <div class="grade-box">
      <div class="grade-letter">{_esc(grade)}</div>
      <div class="grade-meta">
        <strong>Evidence Grade {_esc(grade)}</strong><br/>
        {_esc(verdict)}<br/>
        Checks passed: {_esc(grade_info.get('n_checks_passed'))}/5
      </div>
    </div>
  </section>
  {length_warn_html}

  <section class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Primary Detector</div><div class="kpi-val">{_esc(detector)}</div><div class="kpi-sub">status: {_esc(scan.get('status'))} &middot; {_esc(scan.get('stat_kind', 'mean'))}</div></div>
    <div class="kpi"><div class="kpi-label">Threshold T0</div><div class="kpi-val">{_fmt(t0_val, '.4g')}</div><div class="kpi-sub">idx = {_esc(scan.get('idx', 'N/A'))}</div></div>
    <div class="kpi"><div class="kpi-label">Effect Size</div><div class="kpi-val">{_fmt(scan.get('cohen_d'), '.3f')}</div><div class="kpi-sub">CI95% [{_fmt(scan.get('cohen_d_ci_low'), '.3f')}, {_fmt(scan.get('cohen_d_ci_high'), '.3f')}]</div></div>
    <div class="kpi"><div class="kpi-label">p Holm (m={_esc(scan.get('n_channels_family', 1))})</div><div class="kpi-val">{_fmt(scan.get('p_channel_adjusted', scan.get('p_scan_null')), '.4f')}</div><div class="kpi-sub">p_screen={_fmt(scan.get('p_screen'), '.4f')} &middot; p_refined={_fmt(scan.get('p_refined'), '.4f')} ({_esc(scan.get('null_model', 'N/A'))})</div></div>
    <div class="kpi"><div class="kpi-label">Walk-Forward Persistence</div><div class="kpi-val">{_fmt(wf.get('persistence_rate', wf.get('mean_f1')), '.3f')}</div><div class="kpi-sub">strictly causal (past-only) &middot; conservative = {_fmt(wf.get('persistence_rate_conservative', wf.get('mean_f1_conservative')), '.3f')} (voted={_esc(wf.get('n_voted', wf.get('n_splits_used', 0)))}, abst={_esc(wf.get('n_abstained', wf.get('n_abstentions', 0)))})</div></div>
    <div class="kpi"><div class="kpi-label">Window Stability</div><div class="kpi-val">{_fmt(mw_info.get('stability'), '.3f')}</div><div class="kpi-sub">Spearman rho = {_fmt(trend_info.get('rho_control_target'), '.3f')}</div></div>
  </section>

  <section class="card">
    <h2>1. Series, Central Threshold T0 &amp; 5-Point Cascade</h2>
    {raw_svg}
    {active_svg_block}
  </section>

  <section class="card">
    <h2>2. Falsification &amp; Grading Diagnostics</h2>
    {reasons_html}
    <div class="checks">{checks_html}</div>
    <div class="two-col" style="margin-top:12px;">
      <div>
        <h3 style="font-size:0.9rem;margin:0 0 6px;">Null Models vs Observed |d|</h3>
        {null_svg}
        <p class="muted">AR(1) within-regime phi={_fmt(ar1_info.get('phi_within'), '.3f')}, simulated phi={_fmt(ar1_info.get('phi_simulated'), '.3f')}, p_ar1={_fmt(ar1_info.get('p_ar1_scan_corrected'), '.4f')}</p>
      </div>
      <div>
        <h3 style="font-size:0.9rem;margin:0 0 6px;">Multi-Window Threshold Consistency</h3>
        {mw_svg}
        <p class="muted">Windows evaluated: {_esc(mw_info.get('n_windows', 0))} &middot; std={_fmt(mw_info.get('std_thresholds'), '.4g')}</p>
      </div>
    </div>
  </section>

  <section class="two-col">
    <div class="card">
      <h2>3. Structural Detection Channels (m={_esc(scan.get('n_channels_family', '?'))})</h2>
      <table>
        <thead><tr><th>Channel</th><th>Status</th><th>T0 Value</th><th>Statistic</th><th>p screen</th><th>p refined</th><th>p Holm</th><th>Null Model / Notes</th></tr></thead>
        <tbody>{''.join(chan_rows)}</tbody>
      </table>
      <p class="muted" style="margin-top:10px;">
        {mv_summary_html}<br/>
        <strong>Multi-threshold splits:</strong> {_esc(mt_html)}
      </p>
    </div>
    <div class="card">
      <h2>4. 5-Point Threshold Cascade</h2>
      <table>
        <thead><tr><th>Point</th><th>Control Value</th><th>Index</th></tr></thead>
        <tbody>
          <tr class="row-active"><td><code>T0_central</code></td><td>{_fmt(t0_val, '.4g')}</td><td>{_esc(scan.get('idx', 'N/A'))}</td></tr>
          {''.join(cas_rows)}
        </tbody>
      </table>
      <p class="muted" style="margin-top:10px;">
        <strong>{'Slope (' + _esc(scan.get('slope_units', uc.get('slope_units', 'per_control_unit'))) + ')' if scan.get('stat_kind') in ('slope_per_step', 'slope_per_control_unit') else _esc(scan.get('stat_kind', 'mean'))}:</strong>
        pre = {_fmt(scan.get('pre_stat', scan.get('mean_pre')), '.4g')} &middot;
        post = {_fmt(scan.get('post_stat', scan.get('mean_post')), '.4g')} &middot;
        <strong>Axis:</strong> {_esc(uc.get('axis_regularity', 'unknown'))} (dt_cv={_fmt(uc.get('dt_cv'), '.3f')})
      </p>
    </div>
  </section>

  <section class="card">
    <h2>4b. Calibrated Falsified Multi-Regime Segmentation (<code>{_esc(mr_verdict)}</code>)</h2>
    {mr_svg_html}
    {mr_table_html}
  </section>

  <section class="card">
    <h2>5. Universal Levels L1–L4 &amp; L5 Roughness Contrast</h2>
    <div class="levels-grid">
      <div class="lvl"><strong>L1 Direction</strong><span>{_esc(l1.get('direction', l1.get('status')))} (d={_fmt(l1.get('cohen_d'), '.3f')})</span></div>
      <div class="lvl"><strong>L2 Magnitude</strong><span>|d|={_fmt(l2.get('abs_cohen_d'), '.3f')} &middot; rel={_fmt(l2.get('relative_change'), '.3f')}</span></div>
      <div class="lvl"><strong>L3 Regime</strong><span>{_esc(l3.get('state', l3.get('status')))} (post={_fmt(l3.get('fraction_post_threshold'), '.2f')})</span></div>
      <div class="lvl"><strong>L4 Signal</strong><span>{_esc(l4.get('level', l4.get('status')))} (p_adj={_fmt(l4.get('p_channel_adjusted', l4.get('p_scan_null')), '.4f')})</span></div>
      <div class="lvl"><strong>L5 Roughness</strong><span>{f"{l5.get('n_estimators_evaluated', 0)} estimators, {l5.get('n_dimension_estimators_finite', 0)} finite dimension contrasts" if l5.get('status') == 'ok' else _esc(l5.get('status', 'N/A'))}</span></div>
      <div class="lvl"><strong>L6 Prediction Gate</strong><span>Locked outside analyze() — use predict_universal() (&ge;5 Grade A/B replications + L7 exploratory enabled)</span></div>
      <div class="lvl"><strong>L7 Interactions (Pre-Holdout Opt-In)</strong><span>{_esc(l7.get('status', 'N/A')) if l7.get('status') != 'ok' else f"pairs={_esc(l7_sum.get('total_complementary_pairs', 'N/A'))}, segs={_esc(l7_sum.get('n_segments', 'N/A'))}"}</span></div>
    </div>
    {l5_rows_html}
  </section>

  <section class="card">
    <h2>6b. Triangulation Holographique (Voie 2 &mdash; 29 Agents)</h2>
    <p class="muted" style="margin:0 0 8px 0;">Note : les indices <code>tlog_*</code> bas&eacute;s sur <code>d=4</code> sont purement descriptifs (non utilis&eacute;s comme r&egrave;gle de classification).</p>
    {"".join([
        '<p class="muted">Statut: <code>' + _esc(result.get("holographic_vo2", {}).get("status", "N/A")) + '</code></p>'
    ]) if result.get("holographic_vo2", {}).get("status") != "ok" else (
        '<table><thead><tr><th>Segment</th><th>n</th><th>d_sat (C1)</th><th>d_crit (C2)</th><th>d_div (C3)</th><th>d_null (C4)</th><th>Tension Gap (&Delta;)</th><th>Signature</th></tr></thead><tbody>'
        + "".join(
            f'<tr><td><strong>{lbl}</strong></td><td>{seg["n_points"]}</td>'
            f'<td>{_fmt(seg.get("d_sat"), ".2f")}</td><td>{_fmt(seg.get("d_crit"), ".2f")}</td>'
            f'<td>{_fmt(seg.get("d_div"), ".2f")}</td><td>{_fmt(seg.get("d_null_score"), ".2f")}</td>'
            f'<td>{_fmt(seg.get("tension_gap"), ".2f")}</td><td><code>{_esc(seg.get("regime_signature"))}</code></td></tr>'
            for lbl, seg in [
                ("Full", result["holographic_vo2"].get("full")),
                ("Pre-Transition", result["holographic_vo2"].get("pre")),
                ("Post-Transition", result["holographic_vo2"].get("post")),
            ] if isinstance(seg, dict)
        )
        + '</tbody></table>'
    )}
  </section>

  <section class="card">
    <h2>6c. Guide d'Interpr&eacute;tation Multi-Vues (Contr&ocirc;le, Cible, Flux &amp; Grades)</h2>
    {"".join([
        '<p style="margin:4px 0;"><strong>Lecture Grade :</strong> ' + _esc(result.get("user_guidance", {}).get("grade_explanation", "N/A")) + '</p>',
        '<p style="margin:4px 0;"><strong>Lecture G&eacute;om&eacute;trique (Sat/Crit/Div) :</strong> ' + _esc(result.get("user_guidance", {}).get("geometry_explanation", "N/A")) + '</p>',
        '<p class="muted" style="margin:4px 0 10px 0;">' + _esc(result.get("user_guidance", {}).get("axis_guidance", "")) + '</p>',
        '<table><thead><tr><th>Flux</th><th>Target?</th><th>d @ T0</th><th>d_sat</th><th>d_crit</th><th>d_div</th><th>Gap (&Delta;)</th><th>Signature</th><th>R&ocirc;le Flux</th></tr></thead><tbody>'
        + "".join(
            f'<tr><td><strong>{_esc(fp.get("flux"))}</strong></td>'
            f'<td>{"Oui" if fp.get("is_target") else "Non"}</td>'
            f'<td>{_fmt(fp.get("cohen_d_at_T0"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_sat"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_crit"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("d_div"), ".2f")}</td>'
            f'<td>{_fmt(fp.get("tension_gap"), ".2f")}</td>'
            f'<td><code>{_esc(fp.get("regime_signature"))}</code></td>'
            f'<td><code>{_esc(fp.get("flux_role"))}</code></td></tr>'
            for fp in result.get("user_guidance", {}).get("flux_profiles", [])
        )
        + '</tbody></table>'
    ])}
  </section>

  <section class="card">
    <h2>6. Target Flux Complexity Estimators (Exploratory: {len(est_items)})</h2>
    {est_rows}
  </section>

  <section class="card">
    <h2>7. Reproducibility Manifest &amp; Invariance</h2>
    <p class="muted" style="margin:0;">
      <strong>Source:</strong> <code>{_esc(manifest.get('data_source'))}</code> &middot;
      <strong>File SHA-256:</strong> <code>{_esc(manifest.get('data_hash_sha256'))}</code><br/>
      <strong>Values SHA-256 (P3):</strong> <code>{_esc(manifest.get('values_hash_sha256'))}</code><br/>
      <strong>Seed:</strong> {_esc(manifest.get('seed'))} &middot;
      <strong>Elapsed:</strong> {_fmt(manifest.get('elapsed_seconds'), '.2f')}s &middot;
      <strong>Rename Invariance (P3):</strong> {_esc(invar.get('passed'))} &middot;
      <strong>Python:</strong> {_esc(str(manifest.get('python', '')).split()[0])} &middot;
      <strong>NumPy:</strong> {_esc(manifest.get('numpy'))} &middot;
      <strong>Pandas:</strong> {_esc(manifest.get('pandas'))} &middot;
      <strong>SciPy:</strong> {_esc(manifest.get('scipy'))}
    </p>
  </section>

  <footer>
    Generated offline by UNIVERSAL_LOG v{_esc(str(result.get('version', '7.9.0')).lstrip('v'))}. Detection and falsification only; independent replication required prior to deployment.
  </footer>
</div>
<script>
(function() {{
  document.querySelectorAll("svg.series-svg").forEach(function(svg) {{
    var pts = JSON.parse(svg.getAttribute("data-pts") || "[]");
    if (!pts.length) return;
    var xmin = parseFloat(svg.getAttribute("data-xmin"));
    var xmax = parseFloat(svg.getAttribute("data-xmax"));
    var padl = parseFloat(svg.getAttribute("data-padl"));
    var pw = parseFloat(svg.getAttribute("data-pw"));
    var tip = document.getElementById(svg.id + "_tip");
    var cross = document.getElementById(svg.id + "_cross");
    svg.addEventListener("mousemove", function(e) {{
      var rect = svg.getBoundingClientRect();
      var svgX = ((e.clientX - rect.left) / rect.width) * 920.0;
      var frac = Math.max(0, Math.min(1, (svgX - padl) / pw));
      var xTarget = xmin + frac * (xmax - xmin);
      var best = pts[0], bestDist = Math.abs(pts[0][0] - xTarget);
      for (var i = 1; i < pts.length; i++) {{
        var d = Math.abs(pts[i][0] - xTarget);
        if (d < bestDist) {{ bestDist = d; best = pts[i]; }}
      }}
      var cx = padl + ((best[0] - xmin) / (xmax - xmin || 1)) * pw;
      if (cross) {{
        cross.setAttribute("x1", cx.toFixed(1));
        cross.setAttribute("x2", cx.toFixed(1));
        cross.setAttribute("visibility", "visible");
      }}
      if (tip) {{
        tip.textContent = "x=" + best[0].toPrecision(5) + " | y=" + best[1].toPrecision(5);
      }}
    }});
    svg.addEventListener("mouseleave", function() {{
      if (cross) cross.setAttribute("visibility", "hidden");
      if (tip) tip.textContent = "Hover over chart to inspect values";
    }});
  }});
}})();
</script>
</body>
</html>
"""

