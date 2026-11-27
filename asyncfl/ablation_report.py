"""Builds the ablation-study PDF (tables + charts) from the per-run JSON files that
run_ablation.py writes. Colors follow plots.py: blue = Async, orange = Sync.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, NullFormatter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

from .plots import BLUE, GRID, INK, MUTED, ORANGE, SEC_INK, SURFACE, _style_axis

pdfmetrics.registerFont(TTFont("Arial", "C:/Windows/Fonts/arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", "C:/Windows/Fonts/arialbd.ttf"))
registerFontFamily("Arial", normal="Arial", bold="Arial-Bold")

# Fixed colors for the 5 core configs: C1 (Sync) orange and C2 (Async) blue, matching the
# Sync/Async colors of every other chart; the privacy variants take the next categorical slots.
SERIES = [ORANGE, BLUE, "#1baf7a", "#eda100", "#e87ba4"]

# (key, header, scale, decimals, higher_is_better)
METRICS = [
    ("accuracy", "Accuracy (%)", 100, 2, True),
    ("f1", "F1 (weighted)", 1, 4, True),
    ("total_time_s", "Total time (s)", 1, 1, False),
    ("latency_per_update_s", "Latency / update (s)", 1, 3, False),
    ("energy_j", "Energy (J)", 1, 0, False),
    ("payload_kb", "Payload / update (KB)", 1, 1, False),
    ("crypto_ms", "Crypto / update (ms)", 1, 2, False),
    ("mean_staleness", "Mean staleness", 1, 2, False),
]


def _load(out_dir: Path, configs, seeds):
    runs = {}
    for cid, *_ in configs:
        recs = [json.loads((out_dir / f"{cid}_seed{s}.json").read_text())
                for s in seeds if (out_dir / f"{cid}_seed{s}.json").exists()]
        if recs:
            runs[cid] = recs
    return runs


def _stat(recs, key, scale=1):
    vals = np.array([r["summary"][key] * scale for r in recs], dtype=float)
    return vals.mean(), vals.std(ddof=1) if len(vals) > 1 else 0.0


def _fmt(mean, std, dec):
    return f"{mean:,.{dec}f} ± {std:,.{dec}f}"


def _styles():
    ss = getSampleStyleSheet()
    for name in ("Title", "Heading2", "BodyText"):
        ss[name].fontName = "Arial-Bold" if name != "BodyText" else "Arial"
    return {
        "title": ParagraphStyle("t", parent=ss["Title"], fontSize=18, textColor=colors.HexColor(INK),
                                alignment=TA_LEFT, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, textColor=colors.HexColor(INK),
                             spaceBefore=10, spaceAfter=4),
        "body": ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=12.5,
                               textColor=colors.HexColor(SEC_INK)),
        "small": ParagraphStyle("s", parent=ss["BodyText"], fontSize=7.5, leading=10,
                                textColor=colors.HexColor(MUTED)),
        "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=8, leading=10),
        "cellb": ParagraphStyle("cb", parent=ss["BodyText"], fontSize=8, leading=10, fontName="Arial-Bold"),
    }


_HEADER = ParagraphStyle("hdr", fontName="Arial-Bold", fontSize=7.5, leading=9,
                         textColor=colors.white, alignment=TA_CENTER)


def _table(rows, col_widths, highlight_row=None):
    # Header cells become Paragraphs so long column names wrap instead of overlapping.
    rows = [[Paragraph(h, _HEADER) if isinstance(h, str) else h for h in rows[0]]] + rows[1:]
    t = Table(rows, colWidths=col_widths, repeatRows=1)
    style = [
        ("FONT", (0, 0), (-1, 0), "Arial-Bold", 7.5),
        ("FONT", (0, 1), (-1, -1), "Arial", 7.5),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f2e2b")),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f3ef")]),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, colors.HexColor(GRID)),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if highlight_row is not None:
        style.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#dde9f8")))
    t.setStyle(TableStyle(style))
    return t


def _metric_table(runs, ids, labels, st, highlight=None):
    header = ["ID", "Configuration"] + [m[1] for m in METRICS]
    rows = [header]
    for cid in ids:
        recs = runs[cid]
        row = [cid, Paragraph(labels[cid], st["cell"])]
        for key, _, scale, dec, _ in METRICS:
            row.append(_fmt(*_stat(recs, key, scale), dec))
        rows.append(row)
    widths = [1.0 * cm, 4.6 * cm] + [2.75 * cm] * len(METRICS)
    hl = ids.index(highlight) + 1 if highlight in ids else None
    return _table(rows, widths, hl)


def _delta_rows(runs, steps, st):
    """Marginal effect of adding one component: mean(B) - mean(A), plus relative change."""
    keys = [("accuracy", "Δ Accuracy (pts)", 100, 2), ("f1", "Δ F1", 1, 4),
            ("total_time_s", "Δ Total time", 1, 1), ("energy_j", "Δ Energy", 1, 0),
            ("payload_kb", "Δ Payload", 1, 1)]
    rows = [["Step", "What changes"] + [k[1] for k in keys]]
    for a, b, what in steps:
        if a not in runs or b not in runs:
            continue
        row = [f"{a} → {b}", Paragraph(what, st["cell"])]
        for key, _, scale, dec in keys:
            ma, _ = _stat(runs[a], key, scale)
            mb, _ = _stat(runs[b], key, scale)
            d = mb - ma
            if key in ("accuracy", "f1"):
                row.append(f"{d:+,.{dec}f}")
            else:
                rel = (d / ma * 100) if ma else 0.0
                row.append(f"{d:+,.{dec}f} ({rel:+.0f}%)")
        rows.append(row)
    widths = [2.0 * cm, 7.2 * cm] + [3.6 * cm] * len(keys)
    return _table(rows, widths)


def _bar_chart(runs, ids, key, scale, ylabel, title, path, log=False, dec=1):
    fig, ax = plt.subplots(figsize=(5.6, 3.2), facecolor=SURFACE)
    means, stds, cols = [], [], []
    for cid in ids:
        m, s = _stat(runs[cid], key, scale)
        means.append(m)
        stds.append(s)
        cols.append(ORANGE if runs[cid][0]["mode"] == "sync" else BLUE)
    x = np.arange(len(ids))
    bars = ax.bar(x, means, yerr=stds, color=cols, width=0.62, zorder=3,
                  error_kw=dict(ecolor=SEC_INK, elinewidth=1, capsize=3))
    for b, m in zip(bars, means):
        ax.text(b.get_x() + b.get_width() / 2, m, f"{m:,.{dec}f}", ha="center", va="bottom",
                fontsize=7, color=INK)
    ax.set_xticks(x, ids)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, color=INK)
    _style_axis(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="Async"), Patch(color=ORANGE, label="Sync")],
              frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def _curve_chart(runs, ids, labels, x_key, xlabel, title, path):
    fig, ax = plt.subplots(figsize=(5.6, 3.4), facecolor=SURFACE)
    for color, cid in zip(SERIES, ids):
        hists = [r["eval_history"] for r in runs[cid]]
        n = min(len(h) for h in hists)
        acc = np.mean([[h[i]["accuracy"] * 100 for i in range(n)] for h in hists], axis=0)
        if x_key == "elapsed_s":
            xs = np.mean([[h[i]["elapsed_s"] for i in range(n)] for h in hists], axis=0)
        else:  # client updates consumed (sync: 5 per round)
            xs = [(h.get("update") or h.get("round") * 5) for h in hists[0][:n]]
        ax.plot(xs, acc, color=color, linewidth=2, label=f"{cid} {labels[cid]}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title, fontsize=9.5, color=INK)
    if x_key == "elapsed_s":
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    _style_axis(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


# (privacy level, Sync config, Async config)
LEVELS = [
    ("No privacy", "C1", "C2"),
    ("+ DP", "S4", "C3"),
    ("+ DP + HE", "S5", "C4"),
    ("+ DP + HE + Quant", "S1", "C5"),
]


def _pair_table(runs, st):
    """One row per privacy level: Sync and Async side by side, plus Async − Sync."""
    header = ["Privacy level", "Sync acc (%)", "Async acc (%)", "Δ acc (pts)",
              "Sync time (s)", "Async time (s)", "Δ time", "Sync energy (J)", "Async energy (J)",
              "Payload (KB)"]
    rows = [header]
    for level, sid, aid in LEVELS:
        if sid not in runs or aid not in runs:
            continue
        sa, ss_ = _stat(runs[sid], "accuracy", 100)
        aa, as_ = _stat(runs[aid], "accuracy", 100)
        stt, sts = _stat(runs[sid], "total_time_s")
        at, ats = _stat(runs[aid], "total_time_s")
        se, ses = _stat(runs[sid], "energy_j")
        ae, aes = _stat(runs[aid], "energy_j")
        pk, _ = _stat(runs[sid], "payload_kb")
        rows.append([f"{level}  ({sid} / {aid})", _fmt(sa, ss_, 2), _fmt(aa, as_, 2), f"{aa - sa:+.2f}",
                     _fmt(stt, sts, 1), _fmt(at, ats, 1), f"{(at - stt) / stt * 100:+.0f}%",
                     _fmt(se, ses, 0), _fmt(ae, aes, 0), f"{pk:,.1f}"])
    widths = [4.4 * cm, 2.6 * cm, 2.6 * cm, 1.9 * cm, 2.6 * cm, 2.6 * cm, 1.6 * cm, 2.8 * cm, 2.8 * cm, 2.0 * cm]
    return _table(rows, widths)


def _grouped_chart(runs, key, scale, ylabel, title, path, log=False, dec=1):
    levels = [(lv, s, a) for lv, s, a in LEVELS if s in runs and a in runs]
    fig, ax = plt.subplots(figsize=(5.6, 3.2), facecolor=SURFACE)
    x = np.arange(len(levels))
    wd = 0.36
    for off, idx, color, name in ((-wd / 2 - 0.01, 1, ORANGE, "Sync"), (wd / 2 + 0.01, 2, BLUE, "Async")):
        stats = [_stat(runs[lv[idx]], key, scale) for lv in levels]
        means = [m for m, _ in stats]
        bars = ax.bar(x + off, means, wd, yerr=[sd for _, sd in stats], color=color, zorder=3,
                      label=name, error_kw=dict(ecolor=SEC_INK, elinewidth=1, capsize=3))
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m, f"{m:,.{dec}f}", ha="center", va="bottom",
                    fontsize=6.5, color=INK)
    ax.set_xticks(x, [lv[0] for lv in levels], fontsize=7)
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9.5, color=INK)
    _style_axis(ax)
    ax.legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


LATENCY_COLS = [
    # key, header, scale, decimals
    ("lat_compute_s", "Compute (s)", 1, 3),
    ("lat_crypto_ms", "Crypto (ms)", 1, 2),
    ("lat_tx_s", "Transmit (s)", 1, 3),
    ("lat_client_s", "Client total (s)", 1, 3),
    ("lat_wait_s", "Barrier wait (s)", 1, 3),
    ("lat_e2e_s", "End-to-end mean (s)", 1, 3),
    ("lat_e2e_p95_s", "End-to-end p95 (s)", 1, 3),
    ("model_update_interval_s", "Model update every (s)", 1, 3),
]


def _time_to(recs, key):
    hits = [r["summary"].get(key) for r in recs]
    got = [h for h in hits if h is not None]
    if not got:
        return f"not reached (0/{len(hits)})"
    txt = f"{np.mean(got):,.1f}"
    return txt if len(got) == len(hits) else f"{txt} ({len(got)}/{len(hits)} seeds)"


def _latency_table(runs, ids, labels, st):
    header = ["ID", "Configuration"] + [c[1] for c in LATENCY_COLS] + ["Time to 85% acc (s)"]
    rows = [header]
    for cid in ids:
        row = [cid, Paragraph(labels[cid], st["cell"])]
        for key, _, scale, dec in LATENCY_COLS:
            row.append(_fmt(*_stat(runs[cid], key, scale), dec))
        row.append(_time_to(runs[cid], "time_to_85_s"))
        rows.append(row)
    widths = [0.9 * cm, 4.0 * cm] + [2.35 * cm] * len(LATENCY_COLS) + [2.8 * cm]
    return _table(rows, widths)


def _latency_stack_chart(runs, ids, path):
    """Stacked mean end-to-end latency per update: compute | crypto | transmit | barrier wait."""
    parts = [("lat_compute_s", 1, "Compute", "#1baf7a"), ("lat_crypto_ms", 1e-3, "Crypto", "#eda100"),
             ("lat_tx_s", 1, "Transmit", "#e87ba4"), ("lat_wait_s", 1, "Barrier wait", MUTED)]
    fig, ax = plt.subplots(figsize=(11.2, 3.4), facecolor=SURFACE)
    y = np.arange(len(ids))
    left = np.zeros(len(ids))
    for key, scale, name, color in parts:
        vals = np.array([_stat(runs[c], key, scale)[0] for c in ids])
        ax.barh(y, vals, left=left, color=color, height=0.6, label=name, zorder=3,
                edgecolor=SURFACE, linewidth=1)
        left += vals
    for yi, total in zip(y, left):
        ax.text(total, yi, f"  {total:.2f} s", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [f"{c} ({runs[c][0]['mode'].title()})" for c in ids], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Seconds per client update (mean)")
    ax.set_xlim(0, left.max() * 1.12)
    _style_axis(ax)
    ax.legend(frameon=False, fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def _parallelism(out_dir: Path) -> str:
    batches = [json.loads(b.read_text()) for b in sorted(out_dir.glob("batch_*.json"))]
    workers = sorted({b["workers"] for b in batches})
    if not workers:
        return "parallelism not recorded"
    if len(workers) == 1:
        return f"{workers[0]} runs in parallel, all in one batch" if len(batches) == 1             else f"{workers[0]} runs in parallel"
    return f"WARNING: rows come from batches with different parallelism ({workers}); timings not comparable"


def build_report(out_dir, configs, seeds, uplink_mbps) -> Path:
    out_dir = Path(out_dir)
    runs = _load(out_dir, configs, seeds)
    labels = {cid: label for cid, label, *_ in configs}
    core = [c for c in ["C1", "C2", "C3", "C4", "C5"] if c in runs]
    supp = [c for c in ["S1", "S4", "S5", "S2", "S3"] if c in runs]
    st = _styles()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)

    any_rec = next(iter(runs.values()))[0]
    cfg = any_rec["config"]
    n_seeds = len(next(iter(runs.values())))

    story = [
        Paragraph("Ablation Study — Privacy-Preserving Async FL for Crop Prediction", st["title"]),
        Paragraph(
            f"5 district clients (non-IID), budget of {cfg['total_updates']} client updates per run "
            f"(Sync: {cfg['sync_rounds']} rounds × 5 clients). Mean ± std over {n_seeds} training seeds "
            f"({', '.join(str(s) for s in seeds)}); identical data split in every run. "
            f"Uplink bandwidth model: {uplink_mbps:g} Mbps for all configurations. "
            f"DP: clip norm {cfg['dp_clip_norm']}, noise multiplier {cfg['dp_noise_multiplier']}. "
            f"FedAsync α<sub>0</sub>={cfg['alpha0']}, β={cfg['beta']}, e-wealth reliability weighting "
            f"{'on' if cfg['use_ewealth_weighting'] else 'off'}. "
            f"HE = real CKKS (TenSEAL, N=8192, scale 2<super>40</super>). Accuracy/F1 are final-model values on the "
            f"held-out test set.", st["body"]),
        Paragraph("Table 1 — Core ablation (C1 → C5)", st["h2"]),
        _metric_table(runs, core, labels, st, highlight="C5"),
        Spacer(1, 4),
        Paragraph("Latency / update = mean end-to-end latency per client update (full breakdown in "
                  "Table 7); under Sync this includes waiting at the round barrier for the slowest client. "
                  "Energy is a simulated proxy (device power × compute time + 0.02 J/KB transmitted).",
                  st["small"]),
        Paragraph("Table 2 — Marginal effect of each component (difference of means)", st["h2"]),
        _delta_rows(runs, [
            ("C1", "C2", "Asynchrony (FedAvg barrier → FedAsync staleness-weighted)"),
            ("C2", "C3", "Add local DP (clip + Gaussian noise on update delta)"),
            ("C3", "C4", "Add CKKS homomorphic encryption"),
            ("C4", "C5", "Add float16 quantization"),
            ("C1", "C5", "Whole pipeline vs. Sync no-privacy baseline"),
        ], st),
        Spacer(1, 4),
        Paragraph("With 3 seeds and per-config accuracy std of roughly 0.3–2.5 pts (Table 1), accuracy "
                  "differences under ~2 pts are within seed-to-seed noise and should not be reported "
                  "as effects. Energy is charged for compute and transmission only (idle waiting at the "
                  "Sync barrier is not charged), so C1 and C2 use equal energy for equal work.",
                  st["small"]),
    ]

    if supp:
        story += [
            PageBreak(),
            Paragraph("Table 3 — Supplementary configurations", st["h2"]),
            Paragraph("S4, S5 and S1 add DP, then HE, then quantization under Sync — the Sync mirror of "
                      "C3–C5, so the two engines can be compared at equal privacy. S2/S3 swap CKKS for "
                      "AES-256-GCM (transport encryption, the design currently in privacy.py).", st["body"]),
            Spacer(1, 4),
            _metric_table(runs, ["C1", "C5"] + supp, labels, st, highlight="C5"),
            Paragraph("Table 4 — Head-to-head comparisons", st["h2"]),
            _delta_rows(runs, [
                ("S1", "C5", "Async vs Sync, both with full DP + HE + Quant"),
                ("C4", "S2", "HE (CKKS) → AES-256-GCM, no quantization"),
                ("C5", "S3", "HE (CKKS) → AES-256-GCM, with quantization"),
            ], st),
        ]

    if all(c in runs for c in ("S4", "S5", "S1")):
        pg = {k: fig_dir / f"{k}.png" for k in ("pair_acc", "pair_time")}
        _grouped_chart(runs, "accuracy", 100, "Accuracy (%)", "Final test accuracy", pg["pair_acc"])
        _grouped_chart(runs, "total_time_s", 1, "Seconds (log)", "Total simulated training time",
                       pg["pair_time"], log=True)
        story += [
            PageBreak(),
            Paragraph("Table 5 — Sync vs Async at each privacy level (incl. homomorphic encryption)", st["h2"]),
            _pair_table(runs, st),
            Spacer(1, 4),
            Paragraph("Δ = Async − Sync. Payload is identical for both engines at a given privacy level.",
                      st["small"]),
            Paragraph("Table 6 — Sync FL ladder: marginal effect of each component under Sync", st["h2"]),
            _delta_rows(runs, [
                ("C1", "S4", "Add local DP (Sync)"),
                ("S4", "S5", "Add CKKS homomorphic encryption (Sync)"),
                ("S5", "S1", "Add float16 quantization (Sync)"),
                ("C1", "S1", "Whole pipeline vs. Sync no-privacy baseline"),
            ], st),
            Spacer(1, 6),
            Table([[Image(str(pg["pair_acc"]), 12.4 * cm, 7.1 * cm),
                    Image(str(pg["pair_time"]), 12.4 * cm, 7.1 * cm)]]),
        ]

    lat_ids = [c for c in ["C1", "S4", "S5", "S1", "C2", "C3", "C4", "C5", "S2", "S3"] if c in runs]
    if all("lat_e2e_s" in runs[c][0]["summary"] for c in lat_ids):
        lat_png = fig_dir / "latency_stack.png"
        _latency_stack_chart(runs, lat_ids, lat_png)
        story += [
            PageBreak(),
            Paragraph("Table 7 — Latency breakdown per configuration (per client update, mean ± std over seeds)",
                      st["h2"]),
            _latency_table(runs, lat_ids, labels, st),
            Spacer(1, 4),
            Paragraph("Compute = local training + simulated device delay; Crypto = encrypt + decrypt; "
                      f"Transmit = payload / {uplink_mbps:g} Mbps uplink; Client total = the three combined; "
                      "Barrier wait = time a finished update waits for the round's slowest client "
                      "(Sync only — Async applies each update on arrival); End-to-end = client total + wait, "
                      "i.e. from pulling the global model to the update being applied. Model update every = "
                      "mean time between successive global-model versions (Async: per update; Sync: per round). "
                      "Time to 85% = first evaluation point at which test accuracy reached 85%.", st["small"]),
            Paragraph("Figure 3 — End-to-end latency per update, by component", st["h2"]),
            Image(str(lat_png), 20.4 * cm, 6.2 * cm),
        ]

    # Charts
    bar_ids = core + [c for c in ["S4", "S5", "S1"] if c in runs]
    p = {k: fig_dir / f"{k}.png" for k in ("acc", "time", "energy", "payload", "curve_t", "curve_u")}
    _bar_chart(runs, bar_ids, "accuracy", 100, "Accuracy (%)", "Final test accuracy", p["acc"], dec=1)
    _bar_chart(runs, bar_ids, "total_time_s", 1, "Seconds (log)", "Total simulated training time",
               p["time"], log=True)
    _bar_chart(runs, bar_ids, "energy_j", 1, "Joules (log)", "Total energy (proxy)", p["energy"],
               log=True, dec=0)
    _bar_chart(runs, bar_ids, "payload_kb", 1, "KB (log)", "Payload per update", p["payload"], log=True)
    _curve_chart(runs, core, labels, "update", "Client updates consumed",
                 "Accuracy vs. client updates (mean of seeds)", p["curve_u"])
    _curve_chart(runs, core, labels, "elapsed_s", "Simulated time (s, log)",
                 "Accuracy vs. simulated time (mean of seeds)", p["curve_t"])

    w, h = 12.4 * cm, 7.1 * cm
    grid = Table([[Image(str(p["acc"]), w, h), Image(str(p["time"]), w, h)],
                  [Image(str(p["energy"]), w, h), Image(str(p["payload"]), w, h)]])
    story += [PageBreak(), Paragraph("Figure 1 — Per-configuration outcomes (error bars = std over seeds)",
                                     st["h2"]), grid]
    h2 = 7.6 * cm
    story += [PageBreak(), Paragraph("Figure 2 — Convergence", st["h2"]),
              Table([[Image(str(p["curve_u"]), w, h2), Image(str(p["curve_t"]), w, h2)]]),
              Spacer(1, 6),
              Paragraph("Left: accuracy against the number of client updates consumed — compares "
                        "statistical efficiency at equal work. Right: accuracy against simulated "
                        "wall-clock time — compares what a deployment would experience.", st["body"])]

    story += [
        Paragraph("Method notes and caveats", st["h2"]),
        *[Paragraph("• " + t, st["body"]) for t in [
            "Single-machine discrete-event simulation. Compute time is real (measured PyTorch training, "
            f"one CPU thread per run, {_parallelism(out_dir)}); device heterogeneity is a fixed simulated "
            "extra delay per profile (fast/medium/slow); transmission time = payload bits / uplink "
            "bandwidth. Energy is a proxy model, not a hardware measurement.",
            "CKKS: real encryption, serialization, deserialization and decryption of every update, with "
            "its real approximation error on the weights. Aggregation runs after decryption (homomorphic "
            "aggregation is not evaluated). CKKS ciphertext size depends on slot count, not input "
            "precision, so quantizing before CKKS does not shrink the payload.",
            "DP noise multiplier 0.05 is small; no formal (ε, δ) accounting is reported here. That belongs "
            "to the privacy-quantification experiment (roadmap Step 2, #2).",
            "Latency and energy use one timing model for both engines, so Async and Sync differ only in "
            "scheduling policy (non-blocking vs. barrier) and in the privacy components toggled.",
            f"Raw per-run JSON (all metrics, eval curves, staleness traces) is in {out_dir.name}/.",
        ]],
    ]

    pdf_path = out_dir / "ablation_report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=landscape(A4), leftMargin=1.2 * cm,
                            rightMargin=1.2 * cm, topMargin=1.1 * cm, bottomMargin=1.1 * cm,
                            title="Ablation Study — Async FL", author="AsyncFL")
    doc.build(story)
    return pdf_path
