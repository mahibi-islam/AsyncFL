"""Builds every data-driven figure (vector PDF) and results table (LaTeX) used in the
thesis report, straight from the saved experiment runs, so no number is transcribed
by hand.

Usage:
    .venv\\Scripts\\python.exe thesis_figures.py <ablation_dir> <extras_dir> <thesis_dir>
Writes <thesis_dir>/images/gen/*.pdf and <thesis_dir>/generated/*.tex.
"""
import collections
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from scipy import stats
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from asyncfl.data import load_federated_dataset

ROOT = Path(__file__).parent
CSV = ROOT / "data" / "raw" / "crop_and_fertilizer.csv"

SYNC, ASYNC = "#eb6834", "#2a78d6"
AQUA, YELLOW, MAGENTA, GREEN = "#1baf7a", "#eda100", "#e87ba4", "#008300"
INK, SEC, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
CORE_COLORS = {"C1": SYNC, "C2": ASYNC, "C3": AQUA, "C4": YELLOW, "C5": MAGENTA}

LABELS = {
    "C1": "Sync FL, no privacy", "C2": "Async FL, no privacy", "C3": "Async FL + DP",
    "C4": "Async FL + DP + HE", "C5": "Async FL + DP + HE + Quant (full)",
    "S1": "Sync FL + DP + HE + Quant", "S4": "Sync FL + DP", "S5": "Sync FL + DP + HE",
    "S2": "Async FL + DP + AES", "S3": "Async FL + DP + AES + Quant",
}
LEVELS = [("No privacy", "C1", "C2"), ("+ DP", "S4", "C3"),
          ("+ DP + HE", "S5", "C4"), ("+ DP + HE + Quant", "S1", "C5")]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": SEC, "xtick.color": SEC, "ytick.color": SEC,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
PLAIN = FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")


# ----------------------------------------------------------------------------- loading
def load_ablation(d):
    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(str(Path(d) / "*_seed*.json"))):
        r = json.loads(Path(f).read_text())
        runs[r["config_id"]].append(r)
    return runs


def load_extras(d):
    sweep, diag = collections.defaultdict(list), {}
    for f in sorted(glob.glob(str(Path(d) / "*.json"))):
        r = json.loads(Path(f).read_text())
        if r["name"].startswith("sweep_"):
            sweep[r["name"].rsplit("_seed", 1)[0]].append(r)
        else:
            diag[r["name"].split("_")[1]] = r
    return sweep, diag


def vals(recs, key, scale=1.0):
    return np.array([r["summary"][key] * scale for r in recs if r["summary"].get(key) is not None])


def ms(recs, key, scale=1.0):
    v = vals(recs, key, scale)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def pm(recs, key, scale=1.0, dec=2):
    m, s = ms(recs, key, scale)
    return f"${m:,.{dec}f} \\pm {s:,.{dec}f}$".replace(",", "{,}")


def num(x, dec=1):
    return f"{x:,.{dec}f}".replace(",", "{,}")


def save(fig, out, name):
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)


def write(tdir, name, body):
    (tdir / f"{name}.tex").write_text(body, encoding="utf-8")


# ----------------------------------------------------------------------------- data figures
def data_figures(img, tdir):
    df = pd.read_csv(CSV)
    df["Soil_color"] = df["Soil_color"].str.strip()
    df["Crop"] = df["Crop"].str.strip()
    ds = load_federated_dataset(str(CSV), seed=42)

    # Fig: district x crop heatmap of raw counts
    ct = pd.crosstab(df["District_Name"], df["Crop"])
    ct = ct[ct.sum().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.grid(False)
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct.shape[1]), ct.columns, rotation=55, ha="right")
    ax.set_yticks(range(ct.shape[0]), ct.index)
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            ax.text(j, i, "·" if v == 0 else str(v), ha="center", va="center", fontsize=6,
                    color="white" if v > ct.values.max() * 0.55 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=7)
    cb.set_label("Samples", fontsize=7)
    save(fig, img, "data_district_crop_heatmap")

    # Fig: overall class distribution
    counts = df["Crop"].value_counts()
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    bars = ax.bar(counts.index, counts.values, color=ASYNC, width=0.7, zorder=3)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, str(v), ha="center", va="bottom", fontsize=6.5, color=INK)
    ax.set_ylabel("Samples")
    ax.tick_params(axis="x", rotation=45)
    for t in ax.get_xticklabels():
        t.set_ha("right")
    save(fig, img, "data_class_distribution")

    # Fig: numeric feature distributions by district (small multiples)
    feats = ["Nitrogen", "Phosphorus", "Potassium", "pH", "Rainfall", "Temperature"]
    units = {"Nitrogen": "kg/ha", "Phosphorus": "kg/ha", "Potassium": "kg/ha", "pH": "",
             "Rainfall": "mm", "Temperature": "°C"}
    districts = sorted(df["District_Name"].unique())
    fig, axes = plt.subplots(2, 3, figsize=(6.3, 3.6))
    for ax, f in zip(axes.ravel(), feats):
        data = [df.loc[df["District_Name"] == d, f].values for d in districts]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                        medianprops=dict(color=INK, linewidth=1))
        for p in bp["boxes"]:
            p.set(facecolor="#cde2fb", edgecolor=ASYNC)
        for k in ("whiskers", "caps"):
            for w in bp[k]:
                w.set(color=MUTED)
        ax.set_xticks(range(1, len(districts) + 1), [d[:4] for d in districts], fontsize=7)
        ax.set_title(f + (f" ({units[f]})" if units[f] else ""), fontsize=8.5)
    fig.tight_layout()
    save(fig, img, "data_feature_boxplots")

    # Fig: non-IID severity per client
    names = [c.district for c in ds.clients]
    div = [c.divergence for c in ds.clients]
    ncls = [len(np.unique(c.y)) for c in ds.clients]
    fig, ax = plt.subplots(figsize=(4.6, 2.4))
    bars = ax.bar(names, div, color=ASYNC, width=0.6, zorder=3)
    for b, v, n in zip(bars, div, ncls):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}\n{n}/16 crops", ha="center",
                va="bottom", fontsize=6.5, color=INK)
    ax.set_ylabel("TV distance to global\nlabel distribution")
    ax.set_ylim(0, max(div) * 1.35)
    save(fig, img, "data_noniid_divergence")

    # Tables: dataset attributes, feature stats, partition stats
    rows = []
    for f in feats:
        s = df[f]
        rows.append(f"{f} & {units[f] or '--'} & {num(s.mean(), 2)} & {num(s.std(), 2)} & "
                    f"{num(s.min(), 1)} & {num(s.median(), 1)} & {num(s.max(), 1)} \\\\")
    write(tdir, "tab_feature_stats", "\n".join(rows))

    # raw train counts per district, replicating data.py's split exactly
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder
    y = LabelEncoder().fit_transform(df["Crop"])
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=42, stratify=y)
    tr, pr = train_test_split(tr, test_size=150, random_state=42, stratify=y[tr])
    dist = df["District_Name"].str.strip().values
    rows = []
    for c in ds.clients:
        raw_all = int((dist == c.district).sum())
        raw_tr = int((dist[tr] == c.district).sum())
        rows.append(f"{c.district} & {raw_all} & {raw_tr} & {len(np.unique(c.y))} & "
                    f"{c.divergence:.3f} & {len(c.y)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Total & {len(df)} & {len(tr)} & 16 & -- & {sum(len(c.y) for c in ds.clients)} \\\\")
    write(tdir, "tab_partition_stats", "\n".join(rows))
    meta = {"n_rows": len(df), "n_train": len(tr), "n_probe": len(pr), "n_test": len(te),
            "n_features": ds.input_size, "n_classes": ds.num_classes,
            "soil_levels": sorted(df["Soil_color"].unique())}
    return meta


# ----------------------------------------------------------------------------- results figures
def _bar_labels(ax, bars, vals_, dec=1, fs=6.5, tops=None):
    """Value label above each bar; `tops` (e.g. mean + std) keeps it clear of error bars."""
    for b, v, top in zip(bars, vals_, tops if tops is not None else vals_):
        ax.annotate(f"{v:,.{dec}f}", (b.get_x() + b.get_width() / 2, top), xytext=(0, 1.5),
                    textcoords="offset points", ha="center", va="bottom", fontsize=fs, color=INK)


def results_figures(runs, img):
    # Grouped Sync vs Async per privacy level: accuracy, time, energy
    for key, scale, ylabel, name, log, dec in [
        ("accuracy", 100, "Test accuracy (%)", "res_pair_accuracy", False, 1),
        ("total_time_s", 1, "Total training time (s, log)", "res_pair_time", True, 0),
        ("energy_j", 1, "Total energy (J, log)", "res_pair_energy", True, 0),
    ]:
        fig, ax = plt.subplots(figsize=(3.1, 2.6))
        x = np.arange(len(LEVELS))
        w = 0.38
        for off, idx, color, lab in ((-w / 2 - 0.01, 1, SYNC, "Sync"), (w / 2 + 0.01, 2, ASYNC, "Async")):
            st = [ms(runs[lv[idx]], key, scale) for lv in LEVELS]
            means = [m for m, _ in st]
            bars = ax.bar(x + off, means, w, yerr=[s for _, s in st], color=color, label=lab,
                          zorder=3, error_kw=dict(ecolor=SEC, elinewidth=0.8, capsize=2))
            _bar_labels(ax, bars, means, dec, 5.5, tops=[m + s for m, s in st])
        ax.set_xticks(x, ["None", "+DP", "+DP\n+HE", "+DP+HE\n+Quant"], fontsize=7)
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(PLAIN)
            ax.yaxis.set_minor_formatter(NullFormatter())
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, hi * 1.6)  # headroom for labels
        else:
            ax.set_ylim(0, 108)
        ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        save(fig, img, name)

    # Convergence: accuracy vs client updates, and vs simulated time
    for xkey, xlabel, name in [("update", "Client updates consumed", "res_convergence_updates"),
                                ("elapsed_s", "Simulated time (s, log)", "res_convergence_time")]:
        fig, ax = plt.subplots(figsize=(3.15, 2.6))
        for cid in ["C1", "C2", "C3", "C4", "C5"]:
            hs = [r["eval_history"] for r in runs[cid]]
            n = min(len(h) for h in hs)
            acc = np.mean([[h[i]["accuracy"] * 100 for i in range(n)] for h in hs], axis=0)
            if xkey == "update":
                xs = [(h.get("update") or h.get("round") * 5) for h in hs[0][:n]]
            else:
                xs = np.mean([[h[i]["elapsed_s"] for i in range(n)] for h in hs], axis=0)
            ax.plot(xs, acc, color=CORE_COLORS[cid], linewidth=1.6, label=cid)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Test accuracy (%)")
        if xkey == "elapsed_s":
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(PLAIN)
        ax.legend(frameon=False, loc="lower right", ncol=1)
        save(fig, img, name)

    # Latency breakdown (stacked, per update)
    ids = ["C1", "S4", "S5", "S1", "C2", "C3", "C4", "C5", "S2", "S3"]
    parts = [("lat_compute_s", 1, "Compute", AQUA), ("lat_crypto_ms", 1e-3, "Encryption", YELLOW),
             ("lat_tx_s", 1, "Transmission", MAGENTA), ("lat_wait_s", 1, "Barrier wait", MUTED)]
    fig, ax = plt.subplots(figsize=(6.3, 3.0))
    y = np.arange(len(ids))
    left = np.zeros(len(ids))
    for key, scale, lab, color in parts:
        v = np.array([ms(runs[c], key, scale)[0] for c in ids])
        ax.barh(y, v, left=left, color=color, height=0.62, label=lab, zorder=3, edgecolor="white", linewidth=0.8)
        left += v
    for yi, t in zip(y, left):
        ax.text(t, yi, f"  {t:.2f} s", va="center", fontsize=7, color=INK)
    ax.set_yticks(y, [f"{c}: {LABELS[c]}" for c in ids], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, left.max() * 1.13)
    ax.set_xlabel("Mean end-to-end latency per client update (s)")
    ax.legend(frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.4, 1.0))
    save(fig, img, "res_latency_breakdown")

    # Payload per update
    ids2 = ["C2", "S3", "C4", "C5"]
    labs = ["Plain float32", "AES + float16", "CKKS (float32)", "CKKS (float16)"]
    v = [ms(runs[c], "payload_kb")[0] for c in ids2]
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    bars = ax.bar(labs, v, color=[ASYNC, AQUA, YELLOW, MAGENTA], width=0.6, zorder=3)
    _bar_labels(ax, bars, v, 1, 6.5)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PLAIN)
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel("Payload per update (KB, log)")
    ax.tick_params(axis="x", labelsize=6.5, rotation=15)
    save(fig, img, "res_payload")

    # Staleness distribution (Async, no privacy, all seeds)
    st = np.concatenate([r["staleness"] for r in runs["C2"]])
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    bins = np.arange(0, st.max() + 2) - 0.5
    ax.hist(st, bins=bins, color=ASYNC, edgecolor="white", zorder=3, weights=np.ones_like(st) / len(st) * 100)
    ax.set_xlabel(r"Staleness $\tau$ (missed global versions)")
    ax.set_ylabel("Share of updates (%)")
    ax.axvline(st.mean(), color=INK, linestyle="--", linewidth=1)
    ax.text(st.mean(), ax.get_ylim()[1] * 0.92, f" mean {st.mean():.2f}", fontsize=7, color=INK)
    save(fig, img, "res_staleness_hist")


def extras_figures(sweep, diag, img):
    # Sensitivity heatmaps (accuracy, time-to-85)
    a0s = sorted({r["config"]["alpha0"] for recs in sweep.values() for r in recs})
    bs = sorted({r["config"]["beta"] for recs in sweep.values() for r in recs})
    grid_acc = np.full((len(a0s), len(bs)), np.nan)
    for recs in sweep.values():
        c = recs[0]["config"]
        if not c["use_ewealth_weighting"]:
            continue
        grid_acc[a0s.index(c["alpha0"]), bs.index(c["beta"])] = vals(recs, "accuracy", 100).mean()
    fig, ax = plt.subplots(figsize=(3.1, 2.5))
    ax.grid(False)
    im = ax.imshow(grid_acc, cmap="Blues", vmin=np.nanmin(grid_acc) - 1, vmax=np.nanmax(grid_acc) + 0.5)
    for i in range(len(a0s)):
        for j in range(len(bs)):
            v = grid_acc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if v > np.nanmean(grid_acc) + 0.5 else INK)
    ax.set_xticks(range(len(bs)), [f"{b:g}" for b in bs])
    ax.set_yticks(range(len(a0s)), [f"{a:g}" for a in a0s])
    ax.set_xlabel(r"Staleness penalty $\beta$")
    ax.set_ylabel(r"Base mixing rate $\alpha_0$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03).ax.tick_params(labelsize=7)
    save(fig, img, "res_sensitivity_heatmap")

    # e-wealth trajectories (diag C2)
    if "C2" in diag:
        hist = diag["C2"]["update_history"]
        fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
        districts = sorted({u["district"] for u in hist})
        colors = [ASYNC, SYNC, AQUA, YELLOW, MAGENTA]
        for d, col in zip(districts, colors):
            us = [u for u in hist if u["district"] == d]
            axes[0].plot([u["update"] for u in us], [u["ewealth_wealth"] for u in us], color=col, linewidth=1.3, label=d)
            axes[1].plot([u["update"] for u in us], [u["ewealth_multiplier"] for u in us], color=col, linewidth=1.3, label=d)
        axes[0].set_yscale("log")
        axes[0].set_ylabel(r"Wealth $K_i(t)$ (log)")
        axes[0].axhline(1, color=MUTED, linewidth=0.8, linestyle="--")
        axes[1].set_ylabel("Reliability multiplier")
        for ax in axes:
            ax.set_xlabel("Global update")
        axes[1].legend(frameon=False, fontsize=6.5, loc="best")
        fig.tight_layout()
        save(fig, img, "res_ewealth_trajectories")

    # Confusion matrices & per-class F1 (diag C1, C2, C5)
    have = [c for c in ("C1", "C2", "C5") if c in diag]
    if have:
        names = diag[have[0]]["class_names"]
        fig, axes = plt.subplots(1, len(have), figsize=(6.3, 2.5))
        for ax, cid in zip(np.atleast_1d(axes), have):
            y, p = diag[cid]["test_y"], diag[cid]["test_pred"]
            cm = confusion_matrix(y, p, labels=range(len(names)), normalize="true")
            ax.grid(False)
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{cid}: {LABELS[cid].split(' (')[0]}", fontsize=7.5)
            ax.set_xticks(range(len(names)), [n[:4] for n in names], rotation=90, fontsize=5)
            ax.set_yticks(range(len(names)), [n[:4] for n in names], fontsize=5)
            ax.set_xlabel("Predicted", fontsize=7)
        np.atleast_1d(axes)[0].set_ylabel("True", fontsize=7)
        fig.tight_layout()
        save(fig, img, "res_confusion_matrices")

        fig, ax = plt.subplots(figsize=(6.3, 2.5))
        x = np.arange(len(names))
        w = 0.8 / len(have)
        for k, cid in enumerate(have):
            _, _, f, sup = precision_recall_fscore_support(diag[cid]["test_y"], diag[cid]["test_pred"],
                                                            labels=range(len(names)), zero_division=0)
            ax.bar(x - 0.4 + w * (k + 0.5), f, w, color=CORE_COLORS[cid], label=f"{cid}: {LABELS[cid]}", zorder=3)
        ax.set_xticks(x, names, rotation=45, fontsize=7)
        for t in ax.get_xticklabels():
            t.set_ha("right")
        ax.set_ylabel("Per-class F1")
        ax.set_ylim(0, 1.08)
        ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
        save(fig, img, "res_perclass_f1")


# ----------------------------------------------------------------------------- tables
def results_tables(runs, sweep, diag, tdir):
    # Core + all configs
    def row(cid):
        r = runs[cid]
        return (f"{cid} & {LABELS[cid]} & {pm(r, 'accuracy', 100)} & {pm(r, 'f1', 1, 4)} & "
                f"{pm(r, 'total_time_s', 1, 1)} & {pm(r, 'lat_e2e_s', 1, 3)} & "
                f"{pm(r, 'energy_j', 1, 0)} & {num(ms(r, 'payload_kb')[0], 1)} \\\\")
    write(tdir, "tab_ablation_core", "\n".join(row(c) for c in ["C1", "C2", "C3", "C4", "C5"]))
    write(tdir, "tab_ablation_supp", "\n".join(row(c) for c in ["S4", "S5", "S1", "S2", "S3"]))

    # Marginal effects
    def delta(a, b, what):
        out = [f"{a}$\\rightarrow${b}", what]
        for key, scale, dec in (("accuracy", 100, 2), ("f1", 1, 4)):
            out.append(f"${ms(runs[b], key, scale)[0] - ms(runs[a], key, scale)[0]:+.{dec}f}$")
        for key in ("total_time_s", "energy_j"):
            ma, mb = ms(runs[a], key)[0], ms(runs[b], key)[0]
            out.append(f"${(mb - ma) / ma * 100:+.0f}\\%$")
        return " & ".join(out) + " \\\\"
    write(tdir, "tab_marginal", "\n".join([
        delta("C1", "C2", "Asynchrony"), delta("C2", "C3", "+ Differential privacy"),
        delta("C3", "C4", "+ CKKS encryption"), delta("C4", "C5", "+ float16 quantization"),
        "\\midrule",
        delta("C1", "S4", "Sync: + Differential privacy"), delta("S4", "S5", "Sync: + CKKS encryption"),
        delta("S5", "S1", "Sync: + float16 quantization"),
        "\\midrule",
        delta("C4", "S2", "CKKS $\\rightarrow$ AES-256-GCM"), delta("C5", "S3", "CKKS+Q $\\rightarrow$ AES+Q"),
    ]))

    # Sync vs Async per privacy level
    rows = []
    for lv, s, a in LEVELS:
        sa, aa = ms(runs[s], "accuracy", 100)[0], ms(runs[a], "accuracy", 100)[0]
        st, at = ms(runs[s], "total_time_s")[0], ms(runs[a], "total_time_s")[0]
        s85, a85 = ms(runs[s], "time_to_85_s")[0], ms(runs[a], "time_to_85_s")[0]
        rows.append(f"{lv} & {pm(runs[s], 'accuracy', 100)} & {pm(runs[a], 'accuracy', 100)} & ${aa - sa:+.2f}$ & "
                    f"{num(st)} & {num(at)} & ${(at - st) / st * 100:+.0f}\\%$ & {num(s85)} & {num(a85)} \\\\")
    write(tdir, "tab_sync_vs_async", "\n".join(rows))

    # Latency breakdown
    rows = []
    for c in ["C1", "S4", "S5", "S1", "C2", "C3", "C4", "C5", "S2", "S3"]:
        r = runs[c]
        rows.append(f"{c} & {num(ms(r, 'lat_compute_s')[0], 3)} & {num(ms(r, 'lat_crypto_ms')[0], 2)} & "
                    f"{num(ms(r, 'lat_tx_s')[0], 3)} & {num(ms(r, 'lat_wait_s')[0], 3)} & "
                    f"{num(ms(r, 'lat_e2e_s')[0], 3)} & {num(ms(r, 'lat_e2e_p95_s')[0], 3)} & "
                    f"{num(ms(r, 'model_update_interval_s')[0], 3)} \\\\")
        if c == "S1":
            rows.append("\\midrule")
    write(tdir, "tab_latency", "\n".join(rows))

    # Time-to-accuracy
    rows = []
    for c in ["C1", "C2", "C3", "C4", "C5", "S1", "S3"]:
        cells = []
        for t in (70, 80, 85, 90):
            v = vals(runs[c], f"time_to_{t}_s")
            n = len(runs[c])
            cells.append("n/r" if len(v) == 0 else (num(v.mean()) + ("" if len(v) == n else f"$^{{{len(v)}/{n}}}$")))
        rows.append(f"{c} & {LABELS[c]} & " + " & ".join(cells) + " \\\\")
    write(tdir, "tab_time_to_acc", "\n".join(rows))

    # Statistical tests (Welch)
    rows = []
    for a, b in [("C1", "C2"), ("C2", "C3"), ("C3", "C4"), ("C4", "C5"), ("S1", "C5"),
                 ("S4", "C3"), ("C1", "S4"), ("S4", "S5")]:
        for key, lab, scale in (("accuracy", "Accuracy", 100), ("total_time_s", "Total time", 1)):
            x, y = vals(runs[a], key, scale), vals(runs[b], key, scale)
            t, p = stats.ttest_ind(y, x, equal_var=False)  # sign follows delta = mean(B) - mean(A)
            sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
            d = (y.mean() - x.mean()) / sp if sp > 0 else np.inf
            sig = "yes" if p < 0.05 else "no"
            dtxt = f"{d:+.2f}" if np.isfinite(d) and abs(d) < 1000 else "$\\gg$"
            rows.append(f"{a} vs {b} & {lab} & ${y.mean() - x.mean():+.2f}$ & ${t:+.2f}$ & {p:.3f} & {dtxt} & {sig} \\\\")
    write(tdir, "tab_stats", "\n".join(rows))

    # Sensitivity sweep
    if sweep:
        rows = []
        for key in sorted(sweep, key=lambda k: (sweep[k][0]["config"]["use_ewealth_weighting"] is False,
                                                 sweep[k][0]["config"]["alpha0"], sweep[k][0]["config"]["beta"])):
            recs = sweep[key]
            c = recs[0]["config"]
            ew = "on" if c["use_ewealth_weighting"] else "off"
            rows.append(f"{c['alpha0']:g} & {c['beta']:g} & {ew} & {pm(recs, 'accuracy', 100)} & "
                        f"{pm(recs, 'f1', 1, 4)} & {num(ms(recs, 'total_time_s')[0])} & "
                        f"{num(ms(recs, 'time_to_85_s')[0]) if len(vals(recs, 'time_to_85_s')) else 'n/r'} \\\\")
        write(tdir, "tab_sensitivity", "\n".join(rows))
        # Compact version (alpha0, beta, reliability, accuracy, T85) for the side-by-side layout
        short = []
        for key in sorted(sweep, key=lambda k: (sweep[k][0]["config"]["use_ewealth_weighting"] is False,
                                                 sweep[k][0]["config"]["alpha0"], sweep[k][0]["config"]["beta"])):
            recs = sweep[key]
            c = recs[0]["config"]
            t85 = vals(recs, "time_to_85_s")
            short.append(f"{c['alpha0']:g} & {c['beta']:g} & {'on' if c['use_ewealth_weighting'] else 'off'} & "
                         f"{pm(recs, 'accuracy', 100)} & {num(t85.mean()) if len(t85) else 'n/r'} \\\\")
        write(tdir, "tab_sensitivity_short", "\n".join(short))

    # Per-class table for diag runs
    if diag:
        have = [c for c in ("C1", "C2", "C5") if c in diag]
        names = diag[have[0]]["class_names"]
        f1s, sup = {}, None
        for c in have:
            _, _, f, s = precision_recall_fscore_support(diag[c]["test_y"], diag[c]["test_pred"],
                                                         labels=range(len(names)), zero_division=0)
            f1s[c], sup = f, s
        rows = [f"{n} & {int(s)} & " + " & ".join(f"{f1s[c][i]:.3f}" for c in have) + " \\\\"
                for i, (n, s) in enumerate(zip(names, sup))]
        write(tdir, "tab_perclass", "\n".join(rows))


def export_numbers(runs, sweep, diag, meta, tdir):
    """Key scalars as LaTeX macros (\\newcommand), so prose can reference exact values."""
    m = {}
    for c in runs:
        for key, scale, dec, tag in (("accuracy", 100, 2, "Acc"), ("total_time_s", 1, 1, "Time"),
                                     ("energy_j", 1, 0, "Energy"), ("lat_e2e_s", 1, 3, "Lat"),
                                     ("time_to_85_s", 1, 1, "TtoEF"), ("payload_kb", 1, 1, "Payload"),
                                     ("lat_crypto_ms", 1, 1, "Crypto"), ("lat_tx_s", 1, 3, "Tx"),
                                     ("model_update_interval_s", 1, 3, "Interval"), ("f1", 1, 4, "Fone")):
            v = vals(runs[c], key, scale)
            if len(v):
                m[f"{c}{tag}"] = num(v.mean(), dec)
        m[f"{c}AccStd"] = num(vals(runs[c], "accuracy", 100).std(ddof=1), 2)
    st = np.concatenate([r["staleness"] for r in runs["C2"]])
    m["StaleMean"] = f"{st.mean():.2f}"
    m["StaleMax"] = f"{int(st.max())}"
    for k, v in meta.items():
        if not isinstance(v, list):
            m["Data" + k.title().replace("_", "")] = str(v)
    if sweep:
        best = max((k for k in sweep if sweep[k][0]["config"]["use_ewealth_weighting"]),
                   key=lambda k: vals(sweep[k], "accuracy", 100).mean())
        worst = min((k for k in sweep if sweep[k][0]["config"]["use_ewealth_weighting"]),
                    key=lambda k: vals(sweep[k], "accuracy", 100).mean())
        for tag, k in (("Best", best), ("Worst", worst)):
            c = sweep[k][0]["config"]
            m[f"Sweep{tag}Acc"] = num(vals(sweep[k], "accuracy", 100).mean(), 2)
            m[f"Sweep{tag}Alpha"] = f"{c['alpha0']:g}"
            m[f"Sweep{tag}Beta"] = f"{c['beta']:g}"
        base = [k for k in sweep if sweep[k][0]["config"]["alpha0"] == 0.5 and sweep[k][0]["config"]["beta"] == 0.5]
        for k in base:
            tag = "EwOn" if sweep[k][0]["config"]["use_ewealth_weighting"] else "EwOff"
            m[f"Sweep{tag}Acc"] = num(vals(sweep[k], "accuracy", 100).mean(), 2)
            m[f"Sweep{tag}Std"] = num(vals(sweep[k], "accuracy", 100).std(ddof=1), 2)
            m[f"Sweep{tag}TtoEF"] = num(vals(sweep[k], "time_to_85_s").mean(), 1) if len(vals(sweep[k], "time_to_85_s")) else "n/r"
    for c, r in diag.items():
        m[f"Diag{c}Acc"] = num(r["summary"]["accuracy"] * 100, 2)
    words = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four",
                                    "Five", "Six", "Seven", "Eight", "Nine"]))

    def macro(k):  # TeX command names may contain letters only
        return "".join(words.get(ch, ch) for ch in k if ch.isalnum())

    body = "\n".join(f"\\newcommand{{\\num{macro(k)}}}{{{v}}}" for k, v in sorted(m.items()))
    write(tdir, "numbers", body)
    return m


def main():
    abl, extras, thesis = map(Path, sys.argv[1:4])
    img, tdir = thesis / "images" / "gen", thesis / "generated"
    img.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    runs = load_ablation(abl)
    sweep, diag = load_extras(extras) if extras.exists() else ({}, {})
    meta = data_figures(img, tdir)
    results_figures(runs, img)
    if sweep or diag:
        extras_figures(sweep, diag, img)
    results_tables(runs, sweep, diag, tdir)
    m = export_numbers(runs, sweep, diag, meta, tdir)
    print(f"figures: {len(list(img.glob('*.pdf')))}  tables: {len(list(tdir.glob('*.tex')))}  macros: {len(m)}")


if __name__ == "__main__":
    main()
