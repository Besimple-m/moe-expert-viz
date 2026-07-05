import gzip
import json
from pathlib import Path

import pandas as pd

from moe_viz.aggregate import aggregate, balance_metrics, domain_expert, expert_load


def synthetic_routes() -> pd.DataFrame:
    rows = []
    for sample, domain, expert in [
        ("math", "数学", 0),
        ("code", "编程", 1),
    ]:
        for token_position, token in enumerate(["<bos>", "递归" if expert else "面积"]):
            for layer in (1, 2):
                for rank, chosen in enumerate((expert, 1 - expert)):
                    rows.append(
                        {
                            "sample_id": sample,
                            "domain": domain,
                            "language": "zh",
                            "token_position": token_position,
                            "token_id": token_position,
                            "token_text": token,
                            "layer_id": layer,
                            "expert_id": chosen,
                            "expert_rank": rank,
                            "router_weight": 0.8 if rank == 0 else 0.2,
                            "stage": "prompt",
                        }
                    )
    return pd.DataFrame(rows)


def test_core_tables_have_expected_columns():
    routes = synthetic_routes()
    load = expert_load(routes)
    domains = domain_expert(routes)
    balance = balance_metrics(load)
    assert {"selection_share", "weight_sum"} <= set(load.columns)
    assert {"domain_share", "global_share", "log2_lift"} <= set(domains.columns)
    assert {"normalized_entropy", "gini"} <= set(balance.columns)


def test_end_to_end_aggregate(tmp_path: Path):
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "metadata", "model": "test"}) + "\n")
        for row in synthetic_routes().to_dict(orient="records"):
            row["record_type"] = "route"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    output = tmp_path / "out"
    written = aggregate(trace, output)
    assert written["summary"].exists()
    summary = json.loads(written["summary"].read_text(encoding="utf-8"))
    assert summary["samples"] == 2
    assert summary["layers"] == 2
    assert (output / "word_expert.csv").exists()


def test_gzip_trace_and_no_route_csv(tmp_path: Path):
    trace = tmp_path / "trace.jsonl.gz"
    with gzip.open(trace, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"record_type": "metadata", "model": "test"}) + "\n")
        for row in synthetic_routes().to_dict(orient="records"):
            row["record_type"] = "route"
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    output = tmp_path / "out"
    aggregate(trace, output, write_routes=False)
    assert not (output / "routes.csv").exists()
    assert (output / "expert_load.csv").exists()
