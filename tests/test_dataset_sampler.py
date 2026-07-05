import json
from pathlib import Path

from moe_viz import dataset_sampler
from moe_viz.dataset_sampler import (
    BoundedStratum,
    extract_text,
    round_robin,
    sample_datasets,
)


def test_bounded_stratum_keeps_lowest_priorities():
    pool = BoundedStratum(capacity=2)
    pool.add(30, "c", {"id": "c"})
    pool.add(10, "a", {"id": "a"})
    pool.add(20, "b", {"id": "b"})
    assert [record["id"] for record in pool.ordered()] == ["a", "b"]


def test_adapters_and_round_robin():
    text = extract_text(
        {
            "adapter": "multiple_choice",
            "question_field": "question",
            "choices_field": "choices",
        },
        {"question": "Pick one", "choices": ["first", "second"]},
    )
    assert text == "Pick one\nA. first\nB. second"
    records = round_robin(
        [("数学", "zh"), ("数学", "en")],
        {
            ("数学", "zh"): [{"id": "z1"}, {"id": "z2"}],
            ("数学", "en"): [{"id": "e1"}, {"id": "e2"}],
        },
    )
    assert [record["id"] for record in records] == ["z1", "e1", "z2", "e2"]


def test_sample_scales_are_nested_and_sharded(tmp_path: Path, monkeypatch):
    config = {
        "seed": 7,
        "scales": {"s2": 2, "s4": 4},
        "strata": [
            {"domain": "数学", "language": "zh"},
            {"domain": "数学", "language": "en"},
        ],
        "sources": [
            {
                "name": "zh",
                "dataset": "fake/zh",
                "adapter": "field",
                "field": "text",
                "domain": "数学",
                "language": "zh",
            },
            {
                "name": "en",
                "dataset": "fake/en",
                "adapter": "field",
                "field": "text",
                "domain": "数学",
                "language": "en",
            },
        ],
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    def fake_source(source, cache_dir, scan_limit):
        prefix = source["name"]
        for index in range(5):
            yield index, {"text": f"{prefix} sample text number {index}"}

    monkeypatch.setattr(dataset_sampler, "iter_huggingface_source", fake_source)
    output = tmp_path / "scales"
    manifest = sample_datasets(
        config_path=config_path,
        output_root=output,
        cache_dir=tmp_path / "cache",
        scan_limit=0,
        shard_size=2,
        oversample=2,
    )

    def ids(scale):
        values = []
        for shard in sorted((output / scale).glob("part-*.jsonl")):
            values.extend(
                json.loads(line)["id"]
                for line in shard.read_text(encoding="utf-8").splitlines()
            )
        return values

    assert manifest["scales"]["s2"]["actual"] == 2
    assert manifest["scales"]["s4"]["actual"] == 4
    assert ids("s4")[:2] == ids("s2")
    assert len(list((output / "s4").glob("part-*.jsonl"))) == 2

