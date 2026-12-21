#!/usr/bin/env python3
"""Dependency-free SVG figures for the v2 paper (P1-9).

Figures generated from local artifacts:
  fig1_b1_sweep_curves.svg   B1 rank / module / LR selection curves
  fig2_finalist_curves.svg   finalist seed curves on the locked 100-sample
  fig3_adapter_gap.svg       per-layer rounding margins (adapter-kernel gap)

Pure Python (no matplotlib), so it runs on any host. Missing artifacts emit a
PENDING placeholder rather than inventing numbers.
"""
import argparse
import glob
import json
import os
from pathlib import Path

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]
W, H = 640, 380
PAD_L, PAD_R, PAD_T, PAD_B = 70, 160, 40, 50


def _esc(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;"))


def _panel_svg(series, title, y_label, ylim=(0, 100), xmax=3):
    """series: list of (label, [y1,y2,y3]) where y may be None."""
    lo, hi = ylim
    pw = W - PAD_L - PAD_R
    ph = H - PAD_T - PAD_B

    def sx(x):
        return PAD_L + (0 if xmax <= 1 else (x - 1) / (xmax - 1) * pw)

    def sy(y):
        return PAD_T + ph - (y - lo) / (hi - lo) * ph

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="Arial, sans-serif" font-size="12">',
             f'<rect width="{W}" height="{H}" fill="white"/>',
             f'<text x="{W/2}" y="22" text-anchor="middle" font-size="15" '
             f'font-weight="bold">{_esc(title)}</text>']
    # grid + y ticks
    for k in range(5):
        yv = lo + (hi - lo) * k / 4
        yp = sy(yv)
        parts.append(f'<line x1="{PAD_L}" y1="{yp:.1f}" x2="{PAD_L+pw}" '
                     f'y2="{yp:.1f}" stroke="#dddddd"/>')
        parts.append(f'<text x="{PAD_L-8}" y="{yp+4:.1f}" text-anchor="end">'
                     f'{yv:.0f}</text>')
    for e in range(1, xmax + 1):
        xp = sx(e)
        parts.append(f'<line x1="{xp:.1f}" y1="{PAD_T}" x2="{xp:.1f}" '
                     f'y2="{PAD_T+ph}" stroke="#f0f0f0"/>')
        parts.append(f'<text x="{xp:.1f}" y="{PAD_T+ph+18}" '
                     f'text-anchor="middle">ep {e}</text>')
    parts.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" '
                 f'y2="{PAD_T+ph}" stroke="#333"/>')
    parts.append(f'<line x1="{PAD_L}" y1="{PAD_T+ph}" x2="{PAD_L+pw}" '
                 f'y2="{PAD_T+ph}" stroke="#333"/>')
    parts.append(f'<text transform="translate(18,{PAD_T+ph/2}) rotate(-90)" '
                 f'text-anchor="middle">{_esc(y_label)}</text>')
    # series
    for i, (label, vals) in enumerate(series):
        color = COLORS[i % len(COLORS)]
        seg = []
        for j, v in enumerate(vals):
            if v is None:
                if len(seg) > 1:
                    parts.append(f'<polyline fill="none" stroke="{color}" '
                                 f'stroke-width="2" points="{" ".join(seg)}"/>')
                seg = []
                continue
            pt = f"{sx(j+1):.1f},{sy(v):.1f}"
            seg.append(pt)
            parts.append(f'<circle cx="{sx(j+1):.1f}" cy="{sy(v):.1f}" '
                         f'r="3" fill="{color}"/>')
            parts.append(f'<text x="{sx(j+1):.1f}" y="{sy(v)-7:.1f}" '
                         f'text-anchor="middle" font-size="9">{v:g}</text>')
        if len(seg) > 1:
            parts.append(f'<polyline fill="none" stroke="{color}" '
                         f'stroke-width="2" points="{" ".join(seg)}"/>')
        # legend
        ly = PAD_T + 12 + i * 18
        parts.append(f'<line x1="{PAD_L+pw+12}" y1="{ly}" '
                     f'x2="{PAD_L+pw+28}" y2="{ly}" stroke="{color}" '
                     f'stroke-width="2"/>')
        parts.append(f'<text x="{PAD_L+pw+33}" y="{ly+4}" font-size="11">'
                     f'{_esc(label)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _curves_from_histories(hist_root):
    """{run: [y_epoch1, y_epoch2, y_epoch3]} (missing epochs -> None)."""
    out = {}
    for d in sorted(glob.glob(os.path.join(str(hist_root), "*"))):
        h = os.path.join(d, "eval_history.json")
        if not os.path.isfile(h):
            continue
        try:
            rows = json.load(open(h, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        vals = [None, None, None]
        for r in rows:
            try:
                e = int(r.get("epoch"))
                if 1 <= e <= 3 and r.get("val_ex") is not None:
                    vals[e - 1] = float(r["val_ex"])
            except (TypeError, ValueError):
                continue
        out[os.path.basename(d)] = vals
    return out


def build_b1_figure(hist_root, out_path):
    c = _curves_from_histories(hist_root)
    series = []
    for r in (4, 8, 16, 32):
        label = f"bitnet_r{r}_all_lr1e4"
        if label in c:
            series.append((f"rank r={r}", c[label]))
    for mod in ("all", "attn", "mlp"):
        label = f"bitnet_r4_{mod}_lr1e4"
        if label in c:
            series.append((f"r4 {mod}", c[label]))
    for lr, tag in (("5e-5", "lr5e5"), ("1e-4", "lr1e4"),
                    ("2e-4", "lr2e4"), ("5e-4", "lr5e4")):
        label = f"bitnet_r4_attn_{tag}"
        if label in c:
            series.append((f"r4-attn lr {lr}", c[label]))
    if not series:
        svg = _panel_svg([], "B1 sweep curves (PENDING)", "val EX (n=100)")
    else:
        # two panels side by side is overkill; plot rank+module+lr groups as
        # separate small figures would be clearer; keep one figure with rank
        # curves only and write extra panels if data exists
        rank_series = [(l, v) for l, v in series if l.startswith("rank")]
        mod_series = [(l, v) for l, v in series if l.startswith("r4 ") and "lr" not in l]
        lr_series = [(l, v) for l, v in series if "lr " in l]
        svg = _panel_svg(rank_series, "B1 rank sweep (all modules, lr 1e-4)",
                         "val EX (n=100)")
        if mod_series:
            mod_svg = _panel_svg(mod_series,
                                 "B1 module ablation (r=4, lr 1e-4)",
                                 "val EX (n=100)")
            Path(str(out_path).replace(".svg", "_modules.svg")).write_text(mod_svg)
        if lr_series:
            lr_svg = _panel_svg(lr_series, "B1 LR sweep (r4-attn)",
                                "val EX (n=100)")
            Path(str(out_path).replace(".svg", "_lr.svg")).write_text(lr_svg)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(svg)
    return out_path


def build_finalist_figure(hist_root, out_path):
    c = _curves_from_histories(hist_root)
    labels = [
        ("bitnet_r32_all_lr1e4", "BitNet seed42"),
        ("bitnet_best_all_r32_1e-4_seed123", "BitNet seed123"),
        ("bitnet_best_all_r32_1e-4_seed456", "BitNet seed456"),
        ("qwen_4bit_seed42", "Qwen seed42"),
        ("qwen_4bit_seed123", "Qwen seed123"),
        ("qwen_4bit_seed456", "Qwen seed456"),
    ]
    series = [(name, c[key]) for key, name in labels if key in c]
    svg = _panel_svg(series or [], "Finalist selection curves (n=100/epoch)",
                     "val EX (n=100)")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(svg)
    return out_path


def build_adapter_gap_figure(gap_path, out_path):
    margins = []
    if os.path.isfile(gap_path):
        try:
            d = json.load(open(gap_path, encoding="utf-8"))
            per = ((d.get("adapter_survival") or {}).get("per_layer") or {})
            margins = [v.get("margin") for v in per.values()
                       if isinstance(v, dict) and v.get("margin") is not None]
        except Exception:  # noqa: BLE001
            margins = []
    if not margins:
        svg = _panel_svg([], "Adapter-kernel gap (PENDING)", "margin")
    else:
        # scatter over layer index, log-ish y axis 0..1 with threshold 1
        pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
        lo, hi = 0.0, 1.0
        pts = []
        for i, m in enumerate(sorted(margins)):
            x = PAD_L + (i / max(1, len(margins) - 1)) * pw
            y = PAD_T + ph - (min(hi, max(lo, m)) - lo) / (hi - lo) * ph
            pts.append((x, y, m))
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" '
                 f'height="{H}" font-family="Arial, sans-serif" font-size="12">',
                 f'<rect width="{W}" height="{H}" fill="white"/>',
                 f'<text x="{W/2}" y="22" text-anchor="middle" font-size="15" '
                 f'font-weight="bold">Adapter-kernel gap: per-layer margin '
                 f'max|dW|/(gamma/2)</text>']
        for k in range(5):
            yv = lo + (hi - lo) * k / 4
            yp = PAD_T + ph - k / 4 * ph
            parts.append(f'<line x1="{PAD_L}" y1="{yp:.1f}" '
                         f'x2="{PAD_L+pw}" y2="{yp:.1f}" stroke="#dddddd"/>')
            parts.append(f'<text x="{PAD_L-8}" y="{yp+4:.1f}" '
                         f'text-anchor="end">{yv:.2f}</text>')
        parts.append(f'<line x1="{PAD_L}" y1="{PAD_T+ph}" x2="{PAD_L+pw}" '
                     f'y2="{PAD_T+ph}" stroke="#333"/>')
        parts.append(f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" '
                     f'y2="{PAD_T+ph}" stroke="#333"/>')
        parts.append(f'<text x="{PAD_L+pw+8}" y="{PAD_T+8}" fill="#d62728">'
                     f'threshold 1.0 (collapse)</text>')
        parts.append(f'<text x="{PAD_L+pw+8}" y="{PAD_T+28}">'
                     f'n={len(margins)} layers</text>')
        parts.append(f'<text x="{PAD_L+pw+8}" y="{PAD_T+46}">'
                     f'max={max(margins):.4f}</text>')
        for x, y, m in pts:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2" '
                         f'fill="#1f77b4"/>')
        parts.append("</svg>")
        svg = "\n".join(parts)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(svg)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_dir", default="results/v2")
    ap.add_argument("--out_dir", default="docs/figures")
    a = ap.parse_args()
    hist = os.path.join(a.results_dir, "b1_histories")
    os.makedirs(a.out_dir, exist_ok=True)
    out = [
        build_b1_figure(hist, os.path.join(a.out_dir, "fig1_b1_rank_curves.svg")),
        build_finalist_figure(hist, os.path.join(a.out_dir,
                                                 "fig2_finalist_curves.svg")),
        build_adapter_gap_figure(os.path.join(a.results_dir, "adapter_gap.json"),
                                 os.path.join(a.out_dir,
                                              "fig3_adapter_gap.svg")),
    ]
    print("wrote", ", ".join(out))


if __name__ == "__main__":
    main()
