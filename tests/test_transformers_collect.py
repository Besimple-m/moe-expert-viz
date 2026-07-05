import json
from pathlib import Path

import numpy as np
import pytest

from moe_viz.transformers_collect import load_samples, rows_from_topk


def test_rows_from_topk_uses_shared_trace_schema_and_stage():
    indices = np.array([[3, 1], [2, 4], [5, 0]], dtype=np.int64)
    weights = np.array(
        [[0.7, 0.2], [0.6, 0.3], [0.8, 0.1]], dtype=np.float32
    )
    rows = list(
        rows_from_topk(
            {"id": "s1", "domain": "编程", "language": "zh"},
            [10, 11, 12],
            ["递", "归", "。"],
            7,
            indices,
            weights,
            prompt_token_count=2,
        )
    )
    assert len(rows) == 6
    assert rows[0]["layer_id"] == 7
    assert rows[0]["expert_id"] == 3
    assert rows[0]["stage"] == "prompt"
    assert rows[-1]["stage"] == "decode"


def test_rows_from_topk_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        list(
            rows_from_topk(
                {},
                [1],
                ["x"],
                0,
                np.zeros((1, 2), dtype=np.int64),
                np.zeros((1, 3), dtype=np.float32),
                1,
            )
        )


def test_load_samples_accepts_sharded_directory(tmp_path: Path):
    for index in range(2):
        path = tmp_path / f"part-{index:05d}.jsonl"
        path.write_text(
            json.dumps({"id": f"s{index}", "text": f"sample {index}"}) + "\n",
            encoding="utf-8",
        )
    assert [sample["id"] for sample in load_samples(tmp_path)] == ["s0", "s1"]
