"""Comparison dashboard: Async-FL vs Sync-FL, mirroring the poster's evaluation
panels (accuracy/F1 curves, total time, total energy, avg latency, staleness).
Colors follow a fixed categorical order (never cycled): slot 1 blue = Async,
slot 2 orange = Sync, matching the same two series across every panel.
"""
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#2a78d6"     # Async
ORANGE = "#eb6834"   # Sync
GRID = "#e1e0d9"
MUTED = "#898781"
INK = "#0b0b0b"
SEC_INK = "#52514e"
SURFACE = "#fcfcfb"


def _style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=SEC_INK, labelsize=8)
    ax.xaxis.label.set_color(SEC_INK)
    ax.yaxis.label.set_color(SEC_INK)


def build_dashboard(async_result: dict, sync_result: dict, out_path: str):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), facecolor=SURFACE)
    fig.suptitle("Async-FL vs Sync-FL — Comparison Dashboard", fontsize=13, color=INK, fontweight="bold")

    a_eval = async_result["eval_history"]
    s_eval = sync_result["eval_history"]

    # 1. Accuracy vs elapsed wall-clock time
    ax = axes[0, 0]
    ax.plot([e["elapsed_s"] for e in a_eval], [e["accuracy"] * 100 for e in a_eval],
            color=BLUE, marker="o", markersize=4, linewidth=2, label="Async-FL")
    ax.plot([e["elapsed_s"] for e in s_eval], [e["accuracy"] * 100 for e in s_eval],
            color=ORANGE, marker="o", markersize=4, linewidth=2, label="Sync-FL")
    ax.set_title("Global Accuracy vs Wall-Clock Time", fontsize=10, color=INK)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)

    # 2. F1 score vs elapsed wall-clock time
    ax = axes[0, 1]
    ax.plot([e["elapsed_s"] for e in a_eval], [e["f1"] for e in a_eval],
            color=BLUE, marker="o", markersize=4, linewidth=2, label="Async-FL")
    ax.plot([e["elapsed_s"] for e in s_eval], [e["f1"] for e in s_eval],
            color=ORANGE, marker="o", markersize=4, linewidth=2, label="Sync-FL")
    ax.set_title("Global F1-Score vs Wall-Clock Time", fontsize=10, color=INK)
    ax.set_xlabel("Elapsed time (s)")
    ax.set_ylabel("F1 score")
    ax.legend(frameon=False, fontsize=8)
    _style_axis(ax)

    # 3. Staleness distribution (async only)
    ax = axes[0, 2]
    staleness = [u["staleness"] for u in async_result["update_history"]]
    bins = np.arange(0, max(staleness, default=0) + 2) - 0.5
    ax.hist(staleness, bins=bins, color=BLUE, edgecolor=SURFACE, linewidth=1.5)
    ax.set_title("Async Update Staleness Distribution", fontsize=10, color=INK)
    ax.set_xlabel("Staleness (tau, in missed global versions)")
    ax.set_ylabel("Count")
    _style_axis(ax)

    # 4. Total training time
    ax = axes[1, 0]
    totals = [async_result["total_time_s"], sync_result["total_time_s"]]
    bars = ax.bar(["Async-FL", "Sync-FL"], totals, color=[BLUE, ORANGE], width=0.55, zorder=3)
    for b, v in zip(bars, totals):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}s", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_title("Total Training Time", fontsize=10, color=INK)
    ax.set_ylabel("Seconds")
    _style_axis(ax)

    # 5. Total energy consumption (proxy)
    ax = axes[1, 1]
    a_energy = sum(u["energy_j"] for u in async_result["update_history"])
    s_energy = sum(u["energy_j"] for u in sync_result["update_history"])
    bars = ax.bar(["Async-FL", "Sync-FL"], [a_energy, s_energy], color=[BLUE, ORANGE], width=0.55, zorder=3)
    for b, v in zip(bars, [a_energy, s_energy]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}J", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_title("Estimated Energy Consumption (proxy)", fontsize=10, color=INK)
    ax.set_ylabel("Joules (simulated)")
    _style_axis(ax)

    # 6. Average AES-256-GCM encrypt+decrypt latency per update (real, measured)
    ax = axes[1, 2]
    a_lat = np.mean([u["enc_delay_s"] for u in async_result["update_history"]]) * 1000
    s_lat = np.mean([r["enc_delay_s"] for r in sync_result["update_history"]]) * 1000
    bars = ax.bar(["Async-FL", "Sync-FL"], [a_lat, s_lat], color=[BLUE, ORANGE], width=0.55, zorder=3)
    for b, v in zip(bars, [a_lat, s_lat]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}ms", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_title("Avg AES-256-GCM Encrypt+Decrypt Latency (measured)", fontsize=10, color=INK)
    ax.set_ylabel("Milliseconds")
    _style_axis(ax)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160, facecolor=SURFACE)
    plt.close(fig)
