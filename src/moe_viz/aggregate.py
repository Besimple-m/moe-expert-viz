from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import jieba
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
JIEBA_CACHE = PROJECT_ROOT / ".cache" / "jieba"
JIEBA_CACHE.mkdir(parents=True, exist_ok=True)
jieba.dt.tmp_dir = str(JIEBA_CACHE)
jieba.dt.cache_file = str(JIEBA_CACHE / "jieba.cache")

SPECIAL_TOKEN_RE = re.compile(r"^<.*>$|^\[.*\]$")
TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9_+#.-]{1,}|[\u3400-\u9fff]+")
STOP_TERMS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "with", "how", "why",
    "is", "are", "it", "my", "for", "at", "on", "do", "can", "them", "about",
    "among", "without", "show", "write", "explain", "请", "写", "一个", "怎样",
    "为什么", "并", "解释", "说明", "分别", "多少", "的", "了", "和", "与",
    "是", "在", "我", "我该", "他", "它", "该", "如何", "一段", "用", "而",
    "会", "那", "不过", "给出", "写出", "简述",
}


def load_routes(path: Path) -> tuple[pd.DataFrame, dict]:
    records: list[dict] = []
    metadata: dict = {}
    handle_context = (
        gzip.open(path, "rt", encoding="utf-8")
        if path.suffix == ".gz"
        else path.open("r", encoding="utf-8")
    )
    with handle_context as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("record_type") == "metadata":
                metadata = row
            elif row.get("record_type") == "route":
                records.append(row)
    if not records:
        raise ValueError(f"No route records found in {path}")
    routes = pd.DataFrame.from_records(records)
    routes["router_weight"] = pd.to_numeric(routes["router_weight"], errors="coerce").fillna(0.0)
    for column in ("token_position", "layer_id", "expert_id", "expert_rank"):
        routes[column] = routes[column].astype(int)
    return routes, metadata


def expert_load(routes: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        routes.groupby(["layer_id", "expert_id"], as_index=False)
        .agg(
            selection_count=("expert_id", "size"),
            weight_sum=("router_weight", "sum"),
            mean_weight=("router_weight", "mean"),
            sample_count=("sample_id", "nunique"),
        )
    )
    totals = grouped.groupby("layer_id")["selection_count"].transform("sum")
    grouped["selection_share"] = grouped["selection_count"] / totals
    return grouped.sort_values(["layer_id", "expert_id"])


def domain_expert(routes: pd.DataFrame) -> pd.DataFrame:
    keys = ["domain", "language", "layer_id", "expert_id"]
    result = (
        routes.groupby(keys, as_index=False)
        .agg(
            selection_count=("expert_id", "size"),
            weight_sum=("router_weight", "sum"),
            mean_weight=("router_weight", "mean"),
            sample_count=("sample_id", "nunique"),
        )
    )
    result["domain_total"] = result.groupby(
        ["domain", "language", "layer_id"]
    )["selection_count"].transform("sum")
    result["domain_share"] = result["selection_count"] / result["domain_total"]

    baseline = (
        routes.groupby(["layer_id", "expert_id"], as_index=False)
        .size()
        .rename(columns={"size": "global_count"})
    )
    baseline["global_total"] = baseline.groupby("layer_id")["global_count"].transform("sum")
    baseline["global_share"] = baseline["global_count"] / baseline["global_total"]
    result = result.merge(
        baseline[["layer_id", "expert_id", "global_share"]],
        on=["layer_id", "expert_id"],
        how="left",
    )
    smoothing = 1e-6
    result["log2_lift"] = np.log2(
        (result["domain_share"] + smoothing) / (result["global_share"] + smoothing)
    )
    # Shrink associations from a single sample so the dashboard does not turn
    # sparse observations into confident-looking expert labels.
    result["association_score"] = (
        result["log2_lift"] * result["sample_count"] / (result["sample_count"] + 2.0)
    )
    return result.sort_values(keys)


def token_expert(routes: pd.DataFrame) -> pd.DataFrame:
    result = (
        routes.assign(token_text=routes["token_text"].fillna(""))
        .groupby(
            ["token_text", "language", "layer_id", "expert_id"],
            as_index=False,
        )
        .agg(
            token_hits=("expert_id", "size"),
            sample_count=("sample_id", "nunique"),
            mean_weight=("router_weight", "mean"),
            weight_sum=("router_weight", "sum"),
        )
    )
    return result.sort_values(["token_hits", "mean_weight"], ascending=False)


def _clean_piece(piece: str) -> str:
    return piece.replace("▁", " ").replace("Ġ", " ").replace("Ċ", "\n")


def _word_spans(token_rows: pd.DataFrame) -> tuple[str, dict[int, tuple[int, int]], list[tuple[str, int, int]]]:
    pieces = (
        token_rows[["token_position", "token_text"]]
        .drop_duplicates("token_position")
        .sort_values("token_position")
    )
    text_parts: list[str] = []
    token_spans: dict[int, tuple[int, int]] = {}
    cursor = 0
    for row in pieces.itertuples(index=False):
        piece = _clean_piece(str(row.token_text))
        if SPECIAL_TOKEN_RE.match(piece.strip()):
            token_spans[int(row.token_position)] = (cursor, cursor)
            continue
        text_parts.append(piece)
        token_spans[int(row.token_position)] = (cursor, cursor + len(piece))
        cursor += len(piece)
    text = "".join(text_parts)
    terms: list[tuple[str, int, int]] = []
    for word, start, end in jieba.tokenize(text):
        word = word.strip().lower()
        if not word or word in STOP_TERMS or not TERM_RE.search(word):
            continue
        terms.append((word, int(start), int(end)))
    return text, token_spans, terms


def word_expert(routes: pd.DataFrame) -> pd.DataFrame:
    occurrences: list[dict] = []
    for sample_id, sample_routes in routes.groupby("sample_id", sort=False):
        _, token_spans, terms = _word_spans(sample_routes)
        for occurrence_id, (term, start, end) in enumerate(terms):
            positions = [
                position
                for position, (token_start, token_end) in token_spans.items()
                if token_end > start and token_start < end
            ]
            if not positions:
                continue
            selected = sample_routes[sample_routes["token_position"].isin(positions)]
            per_occurrence = (
                selected.groupby(["layer_id", "expert_id"], as_index=False)
                .agg(
                    mean_weight=("router_weight", "mean"),
                    token_hits=("token_position", "nunique"),
                )
            )
            for row in per_occurrence.itertuples(index=False):
                occurrences.append(
                    {
                        "word": term,
                        "sample_id": sample_id,
                        "occurrence_id": occurrence_id,
                        "domain": sample_routes["domain"].iloc[0],
                        "language": sample_routes["language"].iloc[0],
                        "layer_id": int(row.layer_id),
                        "expert_id": int(row.expert_id),
                        "mean_weight": float(row.mean_weight),
                        "token_hits": int(row.token_hits),
                    }
                )
    if not occurrences:
        return pd.DataFrame(
            columns=[
                "word", "language", "layer_id", "expert_id", "occurrences",
                "sample_count", "token_hits", "mean_weight", "log2_lift",
            ]
        )

    frame = pd.DataFrame.from_records(occurrences)
    result = (
        frame.groupby(["word", "language", "layer_id", "expert_id"], as_index=False)
        .agg(
            occurrences=("occurrence_id", "size"),
            sample_count=("sample_id", "nunique"),
            token_hits=("token_hits", "sum"),
            mean_weight=("mean_weight", "mean"),
        )
    )
    word_totals = result.groupby(["word", "language", "layer_id"])["occurrences"].transform("sum")
    result["word_share"] = result["occurrences"] / word_totals
    baseline = (
        routes.groupby(["layer_id", "expert_id"], as_index=False)
        .size()
        .rename(columns={"size": "global_count"})
    )
    baseline["global_total"] = baseline.groupby("layer_id")["global_count"].transform("sum")
    baseline["global_share"] = baseline["global_count"] / baseline["global_total"]
    result = result.merge(
        baseline[["layer_id", "expert_id", "global_share"]],
        on=["layer_id", "expert_id"],
        how="left",
    )
    result["log2_lift"] = np.log2(
        (result["word_share"] + 1e-6) / (result["global_share"] + 1e-6)
    )
    result["association_score"] = (
        result["log2_lift"] * result["occurrences"] / (result["occurrences"] + 3.0)
    )
    return result.sort_values(
        ["word", "language", "occurrences", "mean_weight"],
        ascending=[True, True, False, False],
    )


def balance_metrics(load: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    for layer_id, layer in load.groupby("layer_id"):
        values = layer["selection_share"].to_numpy(dtype=float)
        values = values[values > 0]
        entropy = float(-(values * np.log(values)).sum())
        normalized_entropy = entropy / math.log(len(values)) if len(values) > 1 else 0.0
        mean = float(values.mean()) if len(values) else 0.0
        cv = float(values.std() / mean) if mean else 0.0
        sorted_values = np.sort(values)
        n = len(sorted_values)
        gini = (
            float((2 * np.arange(1, n + 1) - n - 1).dot(sorted_values) / (n * sorted_values.sum()))
            if n and sorted_values.sum()
            else 0.0
        )
        rows.append(
            {
                "layer_id": int(layer_id),
                "normalized_entropy": normalized_entropy,
                "coefficient_of_variation": cv,
                "gini": gini,
            }
        )
    return pd.DataFrame.from_records(rows)


def aggregate(
    trace_path: Path,
    output_dir: Path,
    write_routes: bool = True,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    routes, metadata = load_routes(trace_path)
    tables = {
        "routes": routes,
        "expert_load": expert_load(routes),
        "domain_expert": domain_expert(routes),
        "token_expert": token_expert(routes),
        "word_expert": word_expert(routes),
    }
    tables["balance"] = balance_metrics(tables["expert_load"])

    written: dict[str, Path] = {}
    for name, table in tables.items():
        if name == "routes" and not write_routes:
            old_routes = output_dir / "routes.csv"
            if old_routes.exists():
                old_routes.unlink()
            continue
        path = output_dir / f"{name}.csv"
        table.to_csv(path, index=False)
        written[name] = path
    summary = {
        "metadata": metadata,
        "samples": int(routes["sample_id"].nunique()),
        "domains": sorted(routes["domain"].unique().tolist()),
        "languages": sorted(routes["language"].unique().tolist()),
        "layers": int(routes["layer_id"].nunique()),
        "experts_observed": int(routes["expert_id"].nunique()),
        "experts_selected_per_token": int(routes["expert_rank"].nunique()),
        "tokens": int(routes[["sample_id", "token_position"]].drop_duplicates().shape[0]),
        "route_records": int(len(routes)),
        "warning": "低比特量化结果用于探索，词/领域与专家仅表示统计关联。",
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    written["summary"] = summary_path
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate MoE routing traces")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-route-csv",
        action="store_true",
        help="Do not duplicate the full route trace as routes.csv.",
    )
    args = parser.parse_args()
    written = aggregate(args.trace, args.output, write_routes=not args.no_route_csv)
    print(f"Wrote {len(written)} artifacts to {args.output}")


if __name__ == "__main__":
    main()
