from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go


def configure_chinese_font() -> None:
    candidates = [
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/mnt/c/Windows/Fonts/simhei.ttf"),
    ]
    for path in candidates:
        if path.exists():
            from matplotlib import font_manager

            font_manager.fontManager.addfont(str(path))
            family = font_manager.FontProperties(fname=str(path)).get_name()
            plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            plt.rcParams["axes.unicode_minus"] = False
            break


def generate_report(output_dir: Path) -> tuple[Path, Path, Path]:
    configure_chinese_font()
    load = pd.read_csv(output_dir / "expert_load.csv")
    domain = pd.read_csv(output_dir / "domain_expert.csv")
    balance = pd.read_csv(output_dir / "balance.csv")
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))

    pivot = load.pivot(index="layer_id", columns="expert_id", values="selection_share").fillna(0)
    fig, ax = plt.subplots(figsize=(15, 7))
    image = ax.imshow(pivot, aspect="auto", cmap="viridis")
    ax.set_title("Layer × Expert selection share")
    ax.set_xlabel("Expert ID")
    ax.set_ylabel("MoE layer")
    tick_positions = np.arange(0, len(pivot.index), 5)
    ax.set_yticks(tick_positions, [pivot.index[i] for i in tick_positions])
    fig.colorbar(image, ax=ax, label="Selection share")
    fig.tight_layout()
    load_png = output_dir / "expert_load_heatmap.png"
    fig.savefig(load_png, dpi=160)
    plt.close(fig)

    domain_mean = (
        domain.groupby(["domain", "expert_id"], as_index=False)["association_score"]
        .mean()
        .pivot(index="domain", columns="expert_id", values="association_score")
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(15, 5))
    image = ax.imshow(domain_mean, aspect="auto", cmap="RdBu_r", vmin=-0.75, vmax=0.75)
    ax.set_title("Domain × Expert association (support-adjusted log2 lift)")
    ax.set_xlabel("Expert ID")
    ax.set_ylabel("Domain")
    ax.set_yticks(range(len(domain_mean.index)), domain_mean.index)
    fig.colorbar(image, ax=ax, label="association score")
    fig.tight_layout()
    domain_png = output_dir / "domain_expert_heatmap.png"
    fig.savefig(domain_png, dpi=160)
    plt.close(fig)

    heatmap = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="Viridis",
        labels={"x": "Expert ID", "y": "MoE layer", "color": "Selection share"},
        title="Layer × Expert routing load",
    )
    balance_fig = go.Figure()
    balance_fig.add_trace(
        go.Scatter(
            x=balance["layer_id"],
            y=balance["normalized_entropy"],
            name="Normalized entropy",
        )
    )
    balance_fig.add_trace(
        go.Scatter(x=balance["layer_id"], y=balance["gini"], name="Gini")
    )
    balance_fig.update_layout(title="Routing balance by layer", xaxis_title="Layer")

    combined = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=("Layer × Expert routing load", "Routing balance"),
        vertical_spacing=0.15,
    )
    for trace in heatmap.data:
        combined.add_trace(trace, row=1, col=1)
    for trace in balance_fig.data:
        combined.add_trace(trace, row=2, col=1)
    combined.update_layout(
        height=1000,
        title=(
            f"MoE Expert Routing Report — {summary['samples']} samples, "
            f"{summary['tokens']} tokens"
        ),
    )
    report_html = output_dir / "report.html"
    combined.write_html(report_html, include_plotlyjs=True)
    return report_html, load_png, domain_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate static MoE charts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = generate_report(args.output)
    print("\n".join(str(path) for path in paths))


if __name__ == "__main__":
    main()
