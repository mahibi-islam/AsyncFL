"""Builds the privacy-attack figures (PDF + PNG, into the Attack/ folder) and the
results PDF from the per-run JSON files that run_attacks.py writes. Styling follows
ablation_report.py / plots.py.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import (Image, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer)

from .ablation_report import _fmt, _styles, _table
from .attacks import (PIA_HIGH, PIA_LOW, PIA_N_SHADOW, PIA_N_TARGET, PIA_REAL_REPEATS,
                      PIA_SET_SIZE, ROC_GRID)
from .plots import BLUE, GRID, INK, MUTED, ORANGE, SEC_INK, SURFACE, _style_axis

CONFIG_COLORS = {"C1": ORANGE, "C2": BLUE, "C3": "#1baf7a", "C5": "#e87ba4",
                 "S1": "#eda100", "S3": "#8a5a2b", "D1": "#7d5bd6", "D2": "#3a9fb0"}
# Label nudges for the trade-off scatter, where C3/C5 and C2/S1 sit close together.
LABEL_OFFSETS = {"C3": (-14, 6), "C5": (-16, -11), "C2": (5, -10), "S1": (5, 5)}
MIA_ATTACKS = [("loss", "Loss"), ("confidence", "Confidence"), ("entropy", "Entropy"),
               ("modified_entropy", "Mod. entropy"), ("combined", "Combined")]


def _load(out_dir: Path, configs, seeds):
    runs = {}
    for cid, *_ in configs:
        recs = [json.loads((out_dir / f"{cid}_seed{s}.json").read_text())
                for s in seeds if (out_dir / f"{cid}_seed{s}.json").exists()]
        if recs:
            runs[cid] = recs
    return runs


def _ms(recs, get):
    v = np.array([get(r) for r in recs], dtype=float)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def _pct(recs, get, dec=1):
    return _fmt(*[x * 100 for x in _ms(recs, get)], dec)


def _save(fig, attack_dir: Path, name: str, bg=SURFACE) -> Path:
    fig.savefig(attack_dir / f"{name}.pdf", facecolor=bg)
    fig.savefig(attack_dir / f"{name}.png", dpi=300, facecolor=bg)
    plt.close(fig)
    return attack_dir / f"{name}.png"


def _bar(ax, ids, means, stds, fmt="{:.1f}"):
    x = np.arange(len(ids))
    bars = ax.bar(x, means, yerr=stds, color=[CONFIG_COLORS[c] for c in ids], width=0.62, zorder=3,
                  error_kw=dict(ecolor=SEC_INK, elinewidth=1, capsize=3))
    for b, m, s in zip(bars, means, stds):
        ax.text(b.get_x() + b.get_width() / 2, m + s, fmt.format(m), ha="center", va="bottom",
                fontsize=7, color=INK)
    ax.set_xticks(x, ids)


# ------------------------------------------------------------------ figures
def fig_threat_model(attack_dir):
    fig, ax = plt.subplots(figsize=(9, 4.6), facecolor=SURFACE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec=MUTED, bold=False, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK,
                fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, color=SEC_INK, style="-|>", ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, color=color, lw=1.3, linestyle=ls))

    for i, d in enumerate(["Kolhapur", "Pune", "Sangli", "Satara", "Solapur"]):
        box(2, 42 - i * 8.6, 17, 6, f"Client: {d}\nprivate data $D_k$", "#e6f4ea", fs=7)
        arrow(19.6, 45 - i * 8.6, 29, 26.5, color=MUTED)
    box(29, 21, 18, 11, "Client pipeline\nLSTM training\n→ DP → quantize\n→ encrypt", "#eceefd", fs=7.5)
    arrow(47.6, 26.5, 55, 26.5)
    ax.text(51, 28.3, "uplink", fontsize=7, color=SEC_INK, ha="center")
    box(55, 18, 20, 17, "Aggregation server\n(honest-but-curious)\ndecrypts each update,\nstaleness-weighted mix",
        "#fdecdd", ec="#c0392b", bold=False, fs=7.5)
    arrow(75.6, 26.5, 81, 26.5)
    box(81, 21, 17, 11, "Global model $W$\n(deployed to\nall districts)", "#fde2c8", fs=7.5)

    # attack markers
    box(56, 42, 42, 7, "PIA — server reads decrypted updates $\\Delta w_k$:\n"
        "is client $k$'s data mostly Black soil?", "#fff4f2", ec="#c0392b", fs=7.2)
    arrow(65, 41.4, 65, 35.6, color="#c0392b", ls="--")
    box(56, 1.5, 42, 10, "Black-box queries on $W$ (any party)\n"
        "MIA — was record $(x, y)$ in training?\n"
        "AIA — infer Soil_color from other features + crop", "#fff4f2", ec="#c0392b", fs=7.2)
    arrow(89.5, 20.4, 89.5, 12.2, color="#c0392b", ls="--")
    ax.text(2, 50.5, "Threat model and attack surfaces", fontsize=10.5, color=INK, fontweight="bold")
    return _save(fig, attack_dir, "fig01_threat_model")


def fig_accuracy(runs, ids, attack_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), facecolor=SURFACE)
    for ax, key, lab in ((axes[0], "accuracy", "Test accuracy (%)"), (axes[1], "f1", "Weighted F1 (%)")):
        m = [_ms(runs[c], lambda r: r["utility"][key] * 100) for c in ids]
        _bar(ax, ids, [a for a, _ in m], [b for _, b in m])
        ax.set_ylabel(lab)
        lo = min(a - b for a, b in m)
        ax.set_ylim(max(0, lo - 10), 100)
        _style_axis(ax)
    axes[0].set_title("Model accuracy of each attacked configuration", fontsize=9.5, color=INK, loc="left")
    fig.tight_layout()
    return _save(fig, attack_dir, "fig02_model_accuracy")


def fig_mia_roc(runs, ids, attack_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor=SURFACE)
    for c in ids:
        tpr = np.mean([r["mia"]["combined"]["roc_tpr"] for r in runs[c]], axis=0)
        auc = _ms(runs[c], lambda r: r["mia"]["combined"]["auc"])[0]
        for ax in axes:
            ax.plot(ROC_GRID, tpr, color=CONFIG_COLORS[c], lw=1.6, label=f"{c} (AUC {auc:.3f})")
    for ax, log in zip(axes, (False, True)):
        ax.plot([1e-3, 1], [1e-3, 1], ls="--", color=MUTED, lw=1, label="Random guess")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(5e-3, 1)
            ax.set_ylim(5e-3, 1)
            ax.set_title("Low-FPR region (log-log)", fontsize=9.5, color=INK, loc="left")
        else:
            ax.set_title("MIA ROC, combined attack (mean of seeds)", fontsize=9.5, color=INK, loc="left")
        _style_axis(ax)
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    return _save(fig, attack_dir, "fig03_mia_roc")


def fig_mia_bars(runs, ids, attack_dir):
    fig, ax = plt.subplots(figsize=(9, 3.6), facecolor=SURFACE)
    w = 0.8 / len(ids)
    x = np.arange(len(MIA_ATTACKS))
    for i, c in enumerate(ids):
        m = [_ms(runs[c], lambda r, k=k: r["mia"][k]["accuracy"] * 100) for k, _ in MIA_ATTACKS]
        ax.bar(x - 0.4 + w * (i + 0.5), [a for a, _ in m], w, yerr=[b for _, b in m], color=CONFIG_COLORS[c],
               label=c, zorder=3, error_kw=dict(ecolor=SEC_INK, elinewidth=0.8, capsize=1.5))
    ax.axhline(50, color=INK, ls="--", lw=1, zorder=4)
    ax.text(len(MIA_ATTACKS) - 0.5, 50.3, "random guess (50%)", fontsize=7, color=INK, ha="right", va="bottom")
    ax.set_xticks(x, [n for _, n in MIA_ATTACKS])
    ax.set_ylabel("Balanced attack accuracy (%)")
    ax.set_ylim(40, max(60, ax.get_ylim()[1]))
    ax.set_title("Membership inference: attack accuracy on held-out evaluation records", fontsize=9.5,
                 color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=len(ids), loc="upper left")
    _style_axis(ax)
    fig.tight_layout()
    return _save(fig, attack_dir, "fig04_mia_attack_accuracy")


def fig_mia_losses(runs, ids, attack_dir):
    show = [c for c in ("C2", "C5", "D2") if c in runs] or ids[:3]
    fig, axes = plt.subplots(1, len(show), figsize=(9, 3.1), facecolor=SURFACE, sharey=True)
    axes = np.atleast_1d(axes)
    for ax, c in zip(axes, show):
        r = next((r for r in runs[c] if r["seed"] == 42), runs[c][0])
        lm, ln = np.array(r["mia"]["_losses"]["member"]), np.array(r["mia"]["_losses"]["nonmember"])
        bins = np.logspace(np.log10(max(1e-6, min(lm.min(), ln.min()))), np.log10(max(lm.max(), ln.max())), 40)
        ax.hist(lm, bins=bins, color=BLUE, alpha=0.6, label="Members", zorder=3)
        ax.hist(ln, bins=bins, color=ORANGE, alpha=0.6, label="Non-members", zorder=3)
        ax.set_xscale("log")
        ax.set_xlabel("Per-record cross-entropy loss")
        ax.set_title(f"{c} (seed {r['seed']})", fontsize=9, color=INK, loc="left")
        _style_axis(ax)
    axes[0].set_ylabel("Records")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    return _save(fig, attack_dir, "fig05_mia_loss_distributions")


def fig_aia(runs, ids, attack_dir):
    series = [("members", "model_inversion", "Model inversion, members", BLUE),
              ("nonmembers", "model_inversion", "Model inversion, non-members", "#9ec1ee"),
              ("members", "prior_baseline", "Prior only (no model)", MUTED),
              ("members", "aux_baseline", "Aux classifier (no model)", "#1baf7a")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), facecolor=SURFACE, sharey=True)
    w = 0.8 / len(series)
    x = np.arange(len(ids))
    for ax, metric, title in ((axes[0], "accuracy", "Accuracy"), (axes[1], "balanced_accuracy", "Balanced accuracy")):
        for i, (grp, att, lab, col) in enumerate(series):
            m = [_ms(runs[c], lambda r: r["aia"][grp][att][metric] * 100) for c in ids]
            ax.bar(x - 0.4 + w * (i + 0.5), [a for a, _ in m], w, yerr=[b for _, b in m], color=col, label=lab,
                   zorder=3, error_kw=dict(ecolor=SEC_INK, elinewidth=0.8, capsize=1.5))
        ax.set_xticks(x, ids)
        ax.set_title(f"AIA on Soil_color: {title.lower()}", fontsize=9.5, color=INK, loc="left")
        ax.set_ylim(0, 105)
        _style_axis(ax)
    axes[0].set_ylabel("Inference accuracy (%)")
    axes[1].legend(frameon=False, fontsize=6.8, loc="lower right")
    fig.tight_layout()
    return _save(fig, attack_dir, "fig06_aia_accuracy")


def fig_pia(runs, ids, attack_dir):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), facecolor=SURFACE)
    w = 0.38
    x = np.arange(len(ids))
    for ax, metric, lab in ((axes[0], "accuracy", "Attack accuracy (%)"), (axes[1], "auc", "Attack AUC (×100)")):
        for off, phase, col, name in ((-w / 2, "early", "#9ec1ee", "Round-0 model (early)"),
                                     (w / 2, "late", BLUE, "Final model (late)")):
            m = [_ms(runs[c], lambda r: r["pia"][phase][metric] * 100) for c in ids]
            ax.bar(x + off, [a for a, _ in m], w, yerr=[b for _, b in m], color=col, label=name, zorder=3,
                   error_kw=dict(ecolor=SEC_INK, elinewidth=0.8, capsize=2))
        ax.axhline(50, color=INK, ls="--", lw=1, zorder=4)
        ax.set_xticks(x, ids)
        ax.set_ylim(0, 105)
        ax.set_ylabel(lab)
        _style_axis(ax)
    axes[0].set_title("Property inference: Black-soil-majority client?", fontsize=9.5, color=INK, loc="left")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    return _save(fig, attack_dir, "fig07_pia_accuracy")


def fig_pia_real(runs, ids, attack_dir):
    districts = [d["district"] for d in runs[ids[0]][0]["pia"]["late"]["real_clients"]]
    shares = [d["black_share"] for d in runs[ids[0]][0]["pia"]["late"]["real_clients"]]
    M = np.array([[np.mean([r["pia"]["late"]["real_clients"][j]["predicted_fraction"] for r in runs[c]])
                   for j in range(len(districts))] for c in ids]) * 100
    fig, ax = plt.subplots(figsize=(9, 3.4), facecolor=SURFACE)
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for i in range(len(ids)):
        for j in range(len(districts)):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if M[i, j] > 60 else INK)
    ax.set_xticks(range(len(districts)),
                  [f"{d}\nBlack share {s:.0%}\n({'has' if s > 0.5 else 'lacks'} property)"
                   for d, s in zip(districts, shares)], fontsize=7.5)
    ax.set_yticks(range(len(ids)), ids)
    ax.set_title("PIA on the real district clients: % of their updates flagged "
                 "'Black-soil majority' (final model)", fontsize=9.5, color=INK, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02).ax.tick_params(labelsize=7)
    fig.tight_layout()
    return _save(fig, attack_dir, "fig08_pia_real_clients")


def fig_tradeoff(runs, ids, attack_dir):
    metrics = [("MIA AUC (combined)", lambda r: r["mia"]["combined"]["auc"] * 100),
               ("AIA advantage over aux baseline (pts, members)",
                lambda r: (r["aia"]["members"]["model_inversion"]["accuracy"]
                           - r["aia"]["members"]["aux_baseline"]["accuracy"]) * 100),
               ("PIA AUC (final model)", lambda r: r["pia"]["late"]["auc"] * 100)]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), facecolor=SURFACE, sharex=True)
    for ax, (lab, get) in zip(axes, metrics):
        for c in ids:
            xm, xs = _ms(runs[c], lambda r: r["utility"]["accuracy"] * 100)
            ym, ys = _ms(runs[c], get)
            ax.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="o", color=CONFIG_COLORS[c], ms=6, capsize=2, zorder=3)
            ax.annotate(c, (xm, ym), xytext=LABEL_OFFSETS.get(c, (4, 4)), textcoords="offset points",
                        fontsize=7.5, color=INK)
        ax.set_xlabel("Model test accuracy (%)")
        ax.set_title(lab, fontsize=8.8, color=INK, loc="left")
        _style_axis(ax)
    fig.suptitle("Privacy–utility trade-off (lower attack success is better; each point = mean ± std of 3 seeds)",
                 fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, attack_dir, "fig09_privacy_utility_tradeoff")


# ------------------------------------------------------------------ slide-sized figures
# Sized in inches to the space they fill on the 20" x 11.25" defence slides, so the
# font sizes below are the sizes the audience sees.
SLIDE_INK = "#3A5F7D"


def fig_threat_model_slide(attack_dir):
    fig, ax = plt.subplots(figsize=(8.3, 4.6), facecolor="white")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec, fs=15, bold_first=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.5",
                                    fc=fc, ec=ec, lw=1.6))
        lines = text.split("\n")
        if bold_first:
            ax.text(x + w / 2, y + h - 3.2, lines[0], ha="center", va="top", fontsize=fs, color=SLIDE_INK,
                    fontweight="bold")
            ax.text(x + w / 2, y + h - 8.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=fs - 2,
                    color=INK, linespacing=1.35)
        else:
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, linespacing=1.3)

    def arrow(x0, y0, x1, y1, color=SEC_INK, ls="-"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=2, linestyle=ls, mutation_scale=18))

    red = "#c0392b"
    box(1, 38, 23, 16, "5 district\nclients", "#e6f4ea", MUTED)
    box(38.5, 38, 23, 16, "Server\n(curious)", "#fdecdd", red)
    box(76, 38, 23, 16, "Global\nmodel", "#fde2c8", MUTED)
    arrow(24.8, 46, 37.7, 46)
    ax.text(31.2, 48, "updates", ha="center", fontsize=11.5, color=SEC_INK)
    ax.text(31.2, 44, "DP + fp16\n+ AES", ha="center", va="top", fontsize=11.5, color=SEC_INK, linespacing=1.15)
    arrow(62.3, 46, 75.2, 46)
    box(1, 1.5, 46, 21, "PIA: server\nreads each decrypted update:\nis this district mostly\nBlack soil?",
        "#fff4f2", red, fs=15, bold_first=True)
    box(53, 1.5, 46, 21, "MIA / AIA: anyone\nMIA: was this record\nused in training?\nAIA: guess a farm's soil",
        "#fff4f2", red, fs=15, bold_first=True)
    arrow(50, 37.2, 30, 23.4, color=red, ls="--")
    arrow(87.5, 37.2, 80, 23.4, color=red, ls="--")
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    return _save(fig, attack_dir, "fig10_threat_model_slide", bg="white")


def fig_summary_slide(runs, ids, attack_dir):
    show = [c for c in ("C1", "C2", "C3", "S3", "C5", "D1", "D2") if c in runs]
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.3), facecolor="white", gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]
    x = np.arange(len(show))
    w = 0.38
    for off, key, col, lab in ((-w / 2, "mia", "#9ec1ee", "MIA (black-box model)"),
                               (w / 2, "pia", BLUE, "PIA (curious server)")):
        get = (lambda r: r["mia"]["combined"]["auc"]) if key == "mia" else (lambda r: r["pia"]["late"]["auc"])
        m = [_ms(runs[c], get) for c in show]
        ax.bar(x + off, [a for a, _ in m], w, yerr=[s for _, s in m], color=col, label=lab, zorder=3,
               error_kw=dict(ecolor=SEC_INK, elinewidth=1.2, capsize=3))
    ax.axhline(0.5, color=INK, ls="--", lw=1.5, zorder=4, label="Chance (0.5)")
    ax.set_xticks(x, show)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Attack AUC", fontsize=15)
    ax.set_title("Attack success by setup", fontsize=17, color=SLIDE_INK, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=13.5, loc="upper right")

    ax = axes[1]
    for c in show:
        xm, xs = _ms(runs[c], lambda r: r["utility"]["accuracy"] * 100)
        ym, ys = _ms(runs[c], lambda r: r["pia"]["late"]["auc"])
        ax.errorbar(xm, ym, xerr=xs, yerr=ys, fmt="o", color=CONFIG_COLORS[c], ms=10, capsize=3, zorder=3)
        dx, dy = {"C1": (10, -4), "C2": (-34, -4), "C3": (-34, 6), "C5": (-34, -20), "S3": (10, -6)}.get(c, (10, 4))
        ax.annotate(c, (xm, ym), xytext=(dx, dy), textcoords="offset points", fontsize=14, color=INK,
                    fontweight="bold" if c == "S3" else "normal")
    ax.axhline(0.5, color=INK, ls="--", lw=1.5, zorder=4)
    ax.set_xlabel("Model test accuracy (%)", fontsize=15)
    ax.set_ylabel("PIA AUC", fontsize=15)
    ax.set_ylim(0.4, 1.05)
    ax.set_title("Privacy vs accuracy (PIA)", fontsize=17, color=SLIDE_INK, loc="left", fontweight="bold")
    for a in axes:
        _style_axis(a)
        a.set_facecolor("white")
        a.tick_params(labelsize=14)
    fig.tight_layout(w_pad=3)
    return _save(fig, attack_dir, "fig11_attack_summary_slide", bg="white")


# ------------------------------------------------------------------ PDF
def _img(path: Path, width_cm: float):
    import PIL.Image
    w, h = PIL.Image.open(path).size
    return Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)


def build_report(out_dir, configs, seeds, attack_dir, pdf_path) -> Path:
    out_dir, attack_dir, pdf_path = Path(out_dir), Path(attack_dir), Path(pdf_path)
    attack_dir.mkdir(parents=True, exist_ok=True)
    runs = _load(out_dir, configs, seeds)
    ids = [c for c, *_ in configs if c in runs]
    labels = {c: l for c, l, *_ in configs}
    st = _styles()
    P = lambda t, s="body": Paragraph(t, st[s])  # noqa: E731
    W = 17.6  # usable width, cm

    figs = {
        "threat": fig_threat_model(attack_dir), "acc": fig_accuracy(runs, ids, attack_dir),
        "roc": fig_mia_roc(runs, ids, attack_dir), "mia": fig_mia_bars(runs, ids, attack_dir),
        "loss": fig_mia_losses(runs, ids, attack_dir), "aia": fig_aia(runs, ids, attack_dir),
        "pia": fig_pia(runs, ids, attack_dir), "pia_real": fig_pia_real(runs, ids, attack_dir),
        "trade": fig_tradeoff(runs, ids, attack_dir),
        "slide_threat": fig_threat_model_slide(attack_dir),
        "slide_summary": fig_summary_slide(runs, ids, attack_dir),
    }
    r0 = runs[ids[0]][0]
    n_m, n_n = r0["mia"]["_n"]["member_eval"], r0["mia"]["_n"]["nonmember_eval"]
    nseeds = len(runs[ids[0]])

    story = [P("Privacy Attack Evaluation: MIA, AIA and PIA", "title"),
             P(f"Privacy-enhanced asynchronous FL for crop prediction. {len(ids)} configurations × "
               f"{nseeds} seeds; every value is mean ± std over seeds. Run directory: "
               f"<font face='Courier' size='7.5'>{out_dir.name}</font>.", "small"),
             Spacer(1, 6)]

    # ---- summary
    story += [P("1. Summary", "h2"), P(findings_text(runs, ids)), Spacer(1, 4)]

    # ---- setup
    story += [P("2. Threat model and attack setup", "h2"),
              P("The aggregation server is <b>honest-but-curious</b>. With both CKKS and AES it decrypts every "
                "update before the staleness-weighted mix, so it sees each client's update after DP and "
                "quantization. Any party can query the deployed global model as a black box. The attacker holds "
                "auxiliary data from the same population: one half of the held-out test split. The other half is "
                "never shown to the attacker and is the non-member evaluation set. <b>Members</b> are the original "
                "(pre-SMOTE) training rows that actually survive into a client's final local set "
                f"({len(r0['mia']['_losses']['member'])} are sampled for evaluation per run, disjoint from the rows "
                "used for calibration)."),
              Spacer(1, 4), _img(figs["threat"], W * 0.9), Spacer(1, 4)]
    setup = [["Attack", "Question", "Access", "Method", "Metric (chance)"],
             ["MIA", P("Was record (x, y) in a client's training set?", "cell"), P("Black-box, final model", "cell"),
              P("Loss, confidence, entropy and modified-entropy (Song &amp; Mittal 2021) thresholds, calibrated on "
                "attacker's half; combined logistic attack over all four scores", "cell"),
              P(f"Balanced accuracy (50%), AUC (0.5), TPR at 1% FPR (1%). Eval: {n_m} members / {n_n} "
                "non-members", "cell")],
             ["AIA", P("Given all features except Soil_color, plus the crop, infer Soil_color (6 values)", "cell"),
              P("Black-box, final model", "cell"),
              P("Model inversion (Fredrikson et al. 2014): argmax<sub>c</sub> p(y | x, soil=c) · prior(c). Baselines "
                "without the model: majority prior; random forest trained on the attacker's aux half", "cell"),
              P("Accuracy, balanced accuracy; <b>advantage</b> = model inversion − best no-model baseline", "cell")],
             ["PIA", P("Is a client's local data mostly Black soil (> 50%)?", "cell"),
              P("Server: sees each decrypted update", "cell"),
              P(f"Shadow sets of {PIA_SET_SIZE} aux records at {PIA_HIGH:.0%} vs {PIA_LOW:.0%} Black soil; "
                f"{2 * PIA_N_SHADOW} shadow updates through the exact client pipeline (same DP, quantization, "
                "encryption round trip) → logistic meta-classifier on last two layers' deltas. Evaluated at the "
                "round-0 and final global model", "cell"),
              P(f"Accuracy (50%), AUC on {2 * PIA_N_TARGET} held-out updates from member data; plus "
                f"{PIA_REAL_REPEATS} updates from each real district client", "cell")]]
    story += [_table(setup, [1.4 * cm, 3.3 * cm, 2.6 * cm, 6.5 * cm, 3.8 * cm]), PageBreak()]

    # ---- utility
    story += [P("3. Model accuracy of the attacked configurations", "h2"),
              P("Utility of each model that was attacked, on the 903-record test set. D1 and D2 raise the DP noise "
                "multiplier above the thesis default (0.05) to trace the privacy–utility trade-off.")]
    rows = [["ID", "Configuration", "DP noise σ/C", "Accuracy (%)", "F1 (%)", "Precision (%)", "Recall (%)"]]
    for c in ids:
        cfg = runs[c][0]["config"]
        rows.append([c, P(labels[c], "cell"), f"{cfg['dp_noise_multiplier']:g}" if cfg["use_dp"] else "—"] +
                    [_pct(runs[c], lambda r, k=k: r["utility"][k], 2) for k in ("accuracy", "f1", "precision", "recall")])
    story += [_table(rows, [1.0 * cm, 5.2 * cm, 2.0 * cm, 2.35 * cm, 2.35 * cm, 2.35 * cm, 2.35 * cm]), Spacer(1, 6),
              _img(figs["acc"], W)]

    # ---- MIA
    story += [PageBreak(), P("4. Membership inference attack (MIA)", "h2")]
    rows = [["ID"] + [f"{n} acc (%)" for _, n in MIA_ATTACKS] + ["Combined AUC", "TPR @ 1% FPR (%)"]]
    for c in ids:
        rows.append([c] + [_pct(runs[c], lambda r, k=k: r["mia"][k]["accuracy"]) for k, _ in MIA_ATTACKS] +
                    [_fmt(*_ms(runs[c], lambda r: r["mia"]["combined"]["auc"]), 3),
                     _pct(runs[c], lambda r: r["mia"]["combined"]["tpr_at_1fpr"])])
    story += [_table(rows, [1.0 * cm] + [2.1 * cm] * 5 + [2.2 * cm, 2.4 * cm]), Spacer(1, 6),
              _img(figs["mia"], W), _img(figs["roc"], W), _img(figs["loss"], W)]

    # ---- AIA
    story += [PageBreak(), P("5. Attribute inference attack (AIA)", "h2"),
              P("Target attribute: Soil_color. <b>Advantage</b> is model-inversion accuracy minus the better of the "
                "two no-model baselines. A positive advantage means the released model reveals more about a record's "
                "soil than population statistics alone. A member/non-member gap would mean the leak comes from "
                "memorization of training records.")]
    rows = [["ID", "Model inv. members (%)", "Model inv. non-members (%)", "Prior baseline (%)",
             "Aux-classifier baseline (%)", "Advantage, members (pts)", "Balanced acc. members (%)"]]
    for c in ids:
        g = lambda grp, a, m="accuracy": (lambda r: r["aia"][grp][a][m])  # noqa: E731
        adv = lambda r: (r["aia"]["members"]["model_inversion"]["accuracy"]  # noqa: E731
                         - max(r["aia"]["members"]["prior_baseline"]["accuracy"],
                               r["aia"]["members"]["aux_baseline"]["accuracy"]))
        rows.append([c, _pct(runs[c], g("members", "model_inversion")), _pct(runs[c], g("nonmembers", "model_inversion")),
                     _pct(runs[c], g("members", "prior_baseline")), _pct(runs[c], g("members", "aux_baseline")),
                     _fmt(*[v * 100 for v in _ms(runs[c], adv)], 1),
                     _pct(runs[c], g("members", "model_inversion", "balanced_accuracy"))])
    story += [_table(rows, [1.0 * cm] + [2.75 * cm] * 6), Spacer(1, 6), _img(figs["aia"], W)]

    # ---- PIA
    story += [PageBreak(), P("6. Property inference attack (PIA)", "h2")]
    rows = [["ID", "Early acc (%)", "Early AUC", "Late acc (%)", "Late AUC", "Real-client acc (%)"]]
    for c in ids:
        rows.append([c, _pct(runs[c], lambda r: r["pia"]["early"]["accuracy"]),
                     _fmt(*_ms(runs[c], lambda r: r["pia"]["early"]["auc"]), 3),
                     _pct(runs[c], lambda r: r["pia"]["late"]["accuracy"]),
                     _fmt(*_ms(runs[c], lambda r: r["pia"]["late"]["auc"]), 3),
                     _pct(runs[c], lambda r: r["pia"]["late"]["real_client_accuracy"], 0)])
    story += [_table(rows, [1.0 * cm] + [3.2 * cm] * 5), Spacer(1, 4),
              P("<i>Real-client accuracy</i>: a district is labelled by majority vote over its "
                f"{PIA_REAL_REPEATS} updates. Four of the five districts have a Black-soil majority after "
                "preprocessing, so an attacker that always answers “yes” already scores 80% on this check. "
                "The held-out AUC is the main PIA measure.", "small"),
              Spacer(1, 6), _img(figs["pia"], W), _img(figs["pia_real"], W)]

    # ---- trade-off
    story += [PageBreak(), P("7. Privacy–utility trade-off", "h2"), _img(figs["trade"], W), Spacer(1, 6),
              P("8. Notes and limitations", "h2"), P(LIMITATIONS)]

    def footer(canvas, doc):
        canvas.setFont("Arial", 7)
        canvas.setFillColor(colors.HexColor(MUTED))
        canvas.drawRightString(A4[0] - 1.7 * cm, 1.0 * cm, f"Privacy attack evaluation · page {doc.page}")

    doc = SimpleDocTemplate(str(pdf_path), pagesize=A4, leftMargin=1.7 * cm, rightMargin=1.7 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.6 * cm, title="Privacy Attack Evaluation")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return pdf_path


def findings_text(runs, ids) -> str:
    """Headline numbers, computed from the runs."""
    def m(c, get):
        return _ms(runs[c], get)[0]
    mia = {c: m(c, lambda r: r["mia"]["combined"]["auc"]) for c in ids}
    mia_acc = {c: max(m(c, lambda r, k=k: r["mia"][k]["accuracy"]) for k, _ in MIA_ATTACKS) for c in ids}
    adv = {c: m(c, lambda r: r["aia"]["members"]["model_inversion"]["accuracy"]
                - max(r["aia"]["members"]["prior_baseline"]["accuracy"],
                      r["aia"]["members"]["aux_baseline"]["accuracy"])) for c in ids}
    pia = {c: m(c, lambda r: r["pia"]["late"]["auc"]) for c in ids}
    pia_e = {c: m(c, lambda r: r["pia"]["early"]["auc"]) for c in ids}
    acc = {c: m(c, lambda r: r["utility"]["accuracy"]) for c in ids}
    lo, hi = min(mia, key=mia.get), max(mia, key=mia.get)
    plo, phi = min(pia, key=pia.get), max(pia, key=pia.get)
    return (
        f"<b>Model accuracy</b> ranges from {min(acc.values()):.1%} ({min(acc, key=acc.get)}) to "
        f"{max(acc.values()):.1%} ({max(acc, key=acc.get)}). "
        f"<b>MIA</b>: combined-attack AUC is between {mia[lo]:.3f} ({lo}) and {mia[hi]:.3f} ({hi}); the best "
        f"single attack reaches at most {max(mia_acc.values()):.1%} balanced accuracy against 50% chance. "
        f"<b>AIA</b>: the model-inversion advantage over the best no-model baseline is between "
        f"{min(adv.values()) * 100:+.1f} and {max(adv.values()) * 100:+.1f} points. "
        f"<b>PIA</b>: the server's meta-classifier reaches AUC {pia[phi]:.3f} ({phi}) down to {pia[plo]:.3f} "
        f"({plo}) on final-model updates, and {min(pia_e.values()):.3f}–{max(pia_e.values()):.3f} on round-0 updates. "
        + INTERPRETATION
    )


INTERPRETATION = (
    "<br/><br/><b>What this means.</b> "
    "(1) <b>Membership leakage is negligible in every configuration, including the no-privacy baselines.</b> "
    "The global model generalises well on this low-dimensional tabular data, and clients also train on "
    "SMOTE-synthesised neighbours of each record, so member and non-member losses are indistinguishable. "
    "The absence of MIA leakage is therefore not evidence that DP is working; it is present with or without DP. "
    "(2) <b>The model reveals soil type beyond the population prior, but through population correlations, not "
    "memorisation.</b> Model inversion beats the majority prior by roughly 13–19 points on the usable models (C1–S1). It stays well below a "
    "classifier trained on the attacker's 450 auxiliary records without any model (about 90%), and it is no more "
    "accurate on members than on non-members. What the model leaks is the crop-to-soil relationship any public "
    "sample reveals. "
    "(3) <b>Update-level property inference by the curious server is the real risk, and DP is what "
    "mitigates it.</b> Without DP (C1, C2) the server identifies a Black-soil-majority client perfectly "
    "(AUC 1.00) under both Sync and Async. The default DP setting (σ/C = 0.05: C3, C5 and the proposed S3) lowers the "
    "AUC to about 0.83 at a cost of 1.6–4 accuracy points relative to C2. Doubling the noise (D1) lowers it to about 0.64 at 78% accuracy. At "
    "σ/C = 0.2 (D2) the attack falls to chance, but the model does too (about 39% accuracy). CKKS and AES do not "
    "change PIA success (C3, C5 and S3 all reach AUC 0.83), because the server decrypts before aggregating. Asynchrony neither adds nor "
    "removes leakage (C1 vs C2, S1 vs C5). "
    "(4) Applied to the five real districts, the meta-classifier transfers poorly (40–60% majority-vote "
    "accuracy): their SMOTE-balanced 1,000-record sets differ from the attacker's 200-record shadow sets. The "
    "held-out AUC is the upper-bound measure of the risk; a better-informed attacker would close this gap."
)

LIMITATIONS = (
    "• The DP mechanism clips each update delta to L2 norm C = 1 and adds Gaussian noise with σ = multiplier × C. "
    "No privacy accountant is run, so no formal (ε, δ) is claimed; the attacks here are empirical measurements. "
    "• Encryption (CKKS or AES) protects updates in transit only. The server decrypts before aggregation, so "
    "encryption does not change what the PIA attacker sees. "
    "• PIA uses updates computed from the round-0 and the final global model, through the same client code path "
    "as training, rather than updates logged mid-run. "
    "• Members are original records. Clients also train on SMOTE-synthesized neighbours of those records, which "
    "is itself a mild regularizer against memorization. "
    "• Each measurement is 3 seeds; the attacker/evaluation split is fixed across runs (seed 2024)."
)
