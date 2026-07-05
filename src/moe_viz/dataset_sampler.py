from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "datasets.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "scales"
DEFAULT_CACHE = PROJECT_ROOT / ".cache" / "huggingface"


def normalize_text(text: str) -> str:
    return " ".join(str(text).replace("\x00", " ").split()).strip()


def content_digest(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def priority_for(seed: int, digest: str) -> int:
    payload = f"{seed}:{digest}".encode("ascii")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def choose_domain(source: dict, item: dict) -> str | None:
    if source.get("domain"):
        return str(source["domain"])
    value = str(item.get(source.get("rule_field", ""), ""))
    for rule in source.get("domain_rules", []):
        if re.search(rule["regex"], value, flags=re.IGNORECASE):
            return str(rule["domain"])
    return None


def extract_text(source: dict, item: dict) -> str:
    adapter = source.get("adapter", "field")
    if adapter == "field":
        fields = [source["field"], *source.get("fallback_fields", [])]
        for name in fields:
            value = item.get(name)
            if value:
                return normalize_text(value)
        return ""
    if adapter == "instruction_input":
        instruction = normalize_text(item.get(source.get("instruction_field", "instruction"), ""))
        context = normalize_text(item.get(source.get("input_field", "input"), ""))
        return f"{instruction}\n\n{context}".strip() if context else instruction
    if adapter == "multiple_choice":
        question = normalize_text(item.get(source.get("question_field", "question"), ""))
        choices = item.get(source.get("choices_field", "choices"), []) or []
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        rendered = [
            f"{labels[index]}. {normalize_text(choice)}"
            for index, choice in enumerate(choices)
        ]
        return f"{question}\n" + "\n".join(rendered)
    raise ValueError(f"unknown adapter: {adapter}")


@dataclass
class BoundedStratum:
    capacity: int
    heap: list[tuple[int, str, dict]] = field(default_factory=list)

    def add(self, priority: int, digest: str, record: dict) -> None:
        candidate = (-priority, digest, record)
        if len(self.heap) < self.capacity:
            heapq.heappush(self.heap, candidate)
        elif priority < -self.heap[0][0]:
            heapq.heapreplace(self.heap, candidate)

    def ordered(self) -> list[dict]:
        values = [(-negative, digest, record) for negative, digest, record in self.heap]
        values.sort(key=lambda value: (value[0], value[1]))
        return [record for _, _, record in values]


class DiskDeduplicator:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("DROP TABLE IF EXISTS seen")
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS seen (digest TEXT PRIMARY KEY)"
        )

    def add(self, digest: str) -> bool:
        try:
            self.connection.execute("INSERT INTO seen(digest) VALUES (?)", (digest,))
            return True
        except sqlite3.IntegrityError:
            return False

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()


def round_robin(strata: list[tuple[str, str]], pools: dict[tuple[str, str], list[dict]]) -> list[dict]:
    positions = {key: 0 for key in strata}
    output: list[dict] = []
    while True:
        added = False
        for key in strata:
            position = positions[key]
            values = pools.get(key, [])
            if position < len(values):
                output.append(values[position])
                positions[key] += 1
                added = True
        if not added:
            return output


def write_shards(records: list[dict], output_dir: Path, shard_size: int) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_shard in output_dir.glob("part-*.jsonl"):
        old_shard.unlink()
    shards = []
    for start in range(0, len(records), shard_size):
        shard_records = records[start : start + shard_size]
        shard_index = start // shard_size
        path = output_dir / f"part-{shard_index:05d}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for record in shard_records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        shards.append({"file": path.name, "records": len(shard_records)})
    return shards


def iter_huggingface_source(
    source: dict,
    cache_dir: Path,
    scan_limit: int,
) -> Iterable[tuple[int, dict]]:
    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "datasets is not installed. Run: bash scripts/bootstrap_data.sh"
        ) from error

    kwargs: dict[str, Any] = {
        "path": source["dataset"],
        "split": source.get("split", "train"),
        "streaming": True,
        "cache_dir": str(cache_dir),
    }
    if source.get("config"):
        kwargs["name"] = source["config"]
    dataset = load_dataset(**kwargs)
    for index, item in enumerate(dataset):
        if scan_limit > 0 and index >= scan_limit:
            break
        yield index, item


def sample_datasets(
    config_path: Path,
    output_root: Path,
    cache_dir: Path,
    scan_limit: int,
    shard_size: int,
    oversample: float,
) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scales = {name: int(size) for name, size in config["scales"].items()}
    max_size = max(scales.values())
    seed = int(config.get("seed", 0))
    strata = [
        (str(item["domain"]), str(item["language"]))
        for item in config["strata"]
    ]
    capacity = max(1, math.ceil(max_size / len(strata) * oversample))
    pools = {key: BoundedStratum(capacity) for key in strata}
    scanned = Counter()
    accepted = Counter()
    skipped = Counter()

    work_dir = output_root / ".work"
    work_dir.mkdir(parents=True, exist_ok=True)
    deduplicator = DiskDeduplicator(work_dir / "seen.sqlite")
    try:
        for source in config["sources"]:
            source_name = source["name"]
            print(f"Scanning {source_name} ({source['dataset']})", flush=True)
            for source_index, item in iter_huggingface_source(
                source, cache_dir, scan_limit
            ):
                scanned[source_name] += 1
                domain = choose_domain(source, item)
                language = str(source["language"])
                key = (domain, language)
                if domain is None or key not in pools:
                    skipped[f"{source_name}:unclassified"] += 1
                    continue
                text = extract_text(source, item)
                if len(text) < 12 or len(text) > 8000:
                    skipped[f"{source_name}:length"] += 1
                    continue
                digest = content_digest(text)
                if not deduplicator.add(digest):
                    skipped[f"{source_name}:duplicate"] += 1
                    continue
                priority = priority_for(seed, digest)
                record = {
                    "id": f"{source_name}-{digest[:16]}",
                    "domain": domain,
                    "language": language,
                    "text": text,
                    "source": source["dataset"],
                    "source_name": source_name,
                    "source_config": source.get("config"),
                    "source_split": source.get("split", "train"),
                    "source_index": source_index,
                    "license": source.get("license", "unknown"),
                    "content_sha256": digest,
                    "sampling_priority": priority,
                }
                pools[key].add(priority, digest, record)
                accepted[source_name] += 1
            deduplicator.connection.commit()
    finally:
        deduplicator.close()

    ordered_pools = {key: pool.ordered() for key, pool in pools.items()}
    master = round_robin(strata, ordered_pools)
    manifest = {
        "config": str(config_path),
        "seed": seed,
        "scan_limit_per_source": scan_limit,
        "max_scale": max_size,
        "retained_candidates": len(master),
        "stratum_capacity": capacity,
        "scanned": dict(scanned),
        "accepted_before_bottom_k": dict(accepted),
        "skipped": dict(skipped),
        "available_by_stratum": {
            f"{domain}/{language}": len(ordered_pools[(domain, language)])
            for domain, language in strata
        },
        "scales": {},
    }

    for scale_name, requested_size in sorted(scales.items(), key=lambda item: item[1]):
        selected = master[:requested_size]
        scale_dir = output_root / scale_name
        shards = write_shards(selected, scale_dir, shard_size)
        counts = Counter(
            f"{record['domain']}/{record['language']}" for record in selected
        )
        scale_manifest = {
            "name": scale_name,
            "requested": requested_size,
            "actual": len(selected),
            "nested_prefix_of_master": True,
            "counts": dict(counts),
            "shards": shards,
        }
        (scale_dir / "manifest.json").write_text(
            json.dumps(scale_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        manifest["scales"][scale_name] = scale_manifest

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stream public datasets and retain deterministic, stratified, nested "
            "subsets with bounded memory."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument(
        "--scan-limit-per-source",
        type=int,
        default=100000,
        help="0 scans the complete source; positive values cap each source.",
    )
    parser.add_argument("--shard-size", type=int, default=1000)
    parser.add_argument(
        "--oversample",
        type=float,
        default=2.0,
        help="Candidate capacity multiplier per language/domain stratum.",
    )
    args = parser.parse_args()
    if args.scan_limit_per_source < 0:
        parser.error("--scan-limit-per-source must be >= 0")
    if args.shard_size < 1 or args.oversample < 1:
        parser.error("--shard-size must be positive and --oversample >= 1")
    return args


def main() -> None:
    args = parse_args()
    manifest = sample_datasets(
        config_path=args.config,
        output_root=args.output,
        cache_dir=args.cache_dir,
        scan_limit=args.scan_limit_per_source,
        shard_size=args.shard_size,
        oversample=args.oversample,
    )
    print(
        json.dumps(
            {
                "retained_candidates": manifest["retained_candidates"],
                "scales": {
                    name: value["actual"]
                    for name, value in manifest["scales"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
