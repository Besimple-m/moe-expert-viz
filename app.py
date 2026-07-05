from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="MoE 专家路由可视化", layout="wide")
st.title("MoE 专家路由可视化")
st.caption("DeepSeek/Qwen 路由的 CPU 优先探索工具")

result_text = st.sidebar.text_input("结果目录", "outputs/smoke")
result_dir = Path(result_text)
required = ["expert_load.csv", "domain_expert.csv", "word_expert.csv", "summary.json"]
missing = [name for name in required if not (result_dir / name).exists()]
if missing:
    st.warning(f"尚无完整结果，缺少：{', '.join(missing)}")
    st.stop()


@st.cache_data
def load_results(directory: str):
    root = Path(directory)
    return {
        "summary": json.loads((root / "summary.json").read_text(encoding="utf-8")),
        "routes": (
            pd.read_csv(root / "routes.csv")
            if (root / "routes.csv").exists()
            else pd.DataFrame()
        ),
        "load": pd.read_csv(root / "expert_load.csv"),
        "domain": pd.read_csv(root / "domain_expert.csv"),
        "words": pd.read_csv(root / "word_expert.csv"),
        "balance": pd.read_csv(root / "balance.csv"),
    }


data = load_results(str(result_dir))
summary = data["summary"]
st.info(summary["warning"])
metadata = summary.get("metadata", {})
st.caption(
    "后端："
    f"{metadata.get('backend', 'llama.cpp-cpu')}　"
    f"模型：{metadata.get('model', 'unknown')}　"
    f"精度：{metadata.get('dtype', 'GGUF quantized')}"
)

tabs = st.tabs(["总览", "领域 ↔ 专家", "词语 ↔ 专家", "专家画像", "Token 路由"])

with tabs[0]:
    cols = st.columns(5)
    cols[0].metric("样本", summary["samples"])
    cols[1].metric("Token", summary["tokens"])
    cols[2].metric("MoE 层", summary["layers"])
    cols[3].metric("已观察专家", summary["experts_observed"])
    cols[4].metric("路由记录", summary["route_records"])

    load_pivot = data["load"].pivot(
        index="layer_id", columns="expert_id", values="selection_share"
    ).fillna(0)
    st.plotly_chart(
        px.imshow(
            load_pivot,
            aspect="auto",
            color_continuous_scale="Viridis",
            labels={"x": "专家 ID", "y": "MoE 层", "color": "选择占比"},
            title="层 × 专家负载热力图",
        ),
        use_container_width=True,
    )
    st.plotly_chart(
        px.line(
            data["balance"],
            x="layer_id",
            y=["normalized_entropy", "gini", "coefficient_of_variation"],
            markers=True,
            title="逐层负载均衡指标",
        ),
        use_container_width=True,
    )

with tabs[1]:
    language = st.selectbox("语言", sorted(data["domain"]["language"].unique()), key="domain_lang")
    domain_view = data["domain"][data["domain"]["language"] == language]
    aggregate_domain = (
        domain_view.groupby(["domain", "expert_id"], as_index=False)["association_score"]
        .mean()
        .pivot(index="domain", columns="expert_id", values="association_score")
        .fillna(0)
    )
    st.plotly_chart(
        px.imshow(
            aggregate_domain,
            aspect="auto",
            color_continuous_scale="RdBu_r",
            color_continuous_midpoint=0,
            labels={"x": "专家 ID", "y": "领域", "color": "校正关联分数"},
            title="领域相对全局基线的专家偏好",
        ),
        use_container_width=True,
    )
    chosen_domain = st.selectbox("查看领域", sorted(domain_view["domain"].unique()))
    top_domain = (
        domain_view[domain_view["domain"] == chosen_domain]
        .groupby("expert_id", as_index=False)
        .agg(
            association_score=("association_score", "mean"),
            log2_lift=("log2_lift", "mean"),
            selection_count=("selection_count", "sum"),
        )
        .sort_values("association_score", ascending=False)
        .head(15)
    )
    st.dataframe(top_domain, use_container_width=True, hide_index=True)

with tabs[2]:
    words = data["words"]
    if words.empty:
        st.warning("当前数据没有可还原的词语。")
    else:
        query = st.text_input("搜索词语").strip().lower()
        candidates = sorted(words["word"].dropna().astype(str).unique())
        if query:
            candidates = [word for word in candidates if query in word]
        chosen_word = st.selectbox("词语", candidates[:500] if candidates else [""])
        if chosen_word:
            word_view = words[words["word"] == chosen_word]
            word_pivot = word_view.pivot_table(
                index="layer_id",
                columns="expert_id",
                values="association_score",
                aggfunc="mean",
                fill_value=0,
            )
            st.plotly_chart(
                px.imshow(
                    word_pivot,
                    aspect="auto",
                    color_continuous_scale="RdBu_r",
                    color_continuous_midpoint=0,
                    labels={"x": "专家 ID", "y": "MoE 层", "color": "校正关联分数"},
                    title=f"“{chosen_word}”的逐层专家关联",
                ),
                use_container_width=True,
            )
            st.dataframe(
                word_view.sort_values(["occurrences", "mean_weight"], ascending=False).head(30),
                use_container_width=True,
                hide_index=True,
            )

with tabs[3]:
    expert_ids = sorted(data["load"]["expert_id"].unique())
    expert_id = st.selectbox("专家 ID", expert_ids)
    expert_domains = (
        data["domain"][data["domain"]["expert_id"] == expert_id]
        .groupby("domain", as_index=False)
        .agg(
            association_score=("association_score", "mean"),
            log2_lift=("log2_lift", "mean"),
            selections=("selection_count", "sum"),
        )
        .sort_values("association_score", ascending=False)
    )
    expert_words = (
        data["words"][data["words"]["expert_id"] == expert_id]
        .sort_values(["occurrences", "association_score", "mean_weight"], ascending=False)
        .head(30)
    )
    left, right = st.columns(2)
    left.subheader("领域偏好")
    left.dataframe(expert_domains, use_container_width=True, hide_index=True)
    right.subheader("关联词语")
    right.dataframe(expert_words, use_container_width=True, hide_index=True)

with tabs[4]:
    routes = data["routes"]
    if routes.empty:
        st.warning("该大规模结果未生成 routes.csv；Token 明细页已关闭，以节省磁盘和页面内存。")
    else:
        sample_id = st.selectbox("样本", sorted(routes["sample_id"].unique()))
        rank = st.selectbox("专家排名", sorted(routes["expert_rank"].unique()))
        route_view = routes[
            (routes["sample_id"] == sample_id) & (routes["expert_rank"] == rank)
        ].copy()
        route_view["token_label"] = (
            route_view["token_position"].astype(str) + ": " + route_view["token_text"].fillna("")
        )
        st.plotly_chart(
            px.scatter(
                route_view,
                x="token_position",
                y="layer_id",
                color="expert_id",
                size="router_weight",
                hover_data=["token_text", "expert_id", "router_weight"],
                title="逐 Token、逐层专家路由轨迹",
                color_continuous_scale="Turbo",
            ),
            use_container_width=True,
        )
        token_table = (
            route_view[["token_position", "token_text"]]
            .drop_duplicates()
            .sort_values("token_position")
        )
        st.dataframe(token_table, use_container_width=True, hide_index=True)
