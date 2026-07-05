from __future__ import annotations

import argparse
import gzip
import json
import platform
import time
from pathlib import Path
from typing import Iterable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE = PROJECT_ROOT / ".cache" / "huggingface"
DEFAULT_MODEL = "Qwen/Qwen3-30B-A3B-Instruct-2507"


def rows_from_topk(
    sample: dict,
    token_ids: list[int],
    token_pieces: list[str],
    layer_id: int,
    expert_indices: np.ndarray,
    expert_weights: np.ndarray,
    prompt_token_count: int,
) -> Iterable[dict]:
    """Convert one layer's [sequence, top-k] arrays to the shared trace schema."""
    if expert_indices.shape != expert_weights.shape:
        raise ValueError("expert indices and weights must have identical shapes")
    if expert_indices.ndim != 2:
        raise ValueError("top-k arrays must have shape [sequence, top_k]")
    sequence_length, top_k = expert_indices.shape
    if sequence_length != len(token_ids) or sequence_length != len(token_pieces):
        raise ValueError("top-k sequence length does not match token metadata")

    for token_position in range(sequence_length):
        stage = "prompt" if token_position < prompt_token_count else "decode"
        for expert_rank in range(top_k):
            yield {
                "record_type": "route",
                "sample_id": sample.get("id", ""),
                "domain": sample.get("domain", "unknown"),
                "language": sample.get("language", "unknown"),
                "token_position": token_position,
                "token_id": int(token_ids[token_position]),
                "token_text": token_pieces[token_position],
                "layer_id": int(layer_id),
                "expert_id": int(expert_indices[token_position, expert_rank]),
                "expert_rank": expert_rank,
                "router_weight": float(expert_weights[token_position, expert_rank]),
                "stage": stage,
            }


def find_moe_layer_ids(model, router_count: int) -> list[int]:
    """Find architectural layer IDs while tolerating common HF model wrappers."""
    candidates = [
        getattr(getattr(model, "model", None), "layers", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "layers", None),
        getattr(getattr(model, "language_model", None), "layers", None),
    ]
    for layers in candidates:
        if layers is None:
            continue
        ids = []
        for index, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            if mlp is not None and (
                hasattr(mlp, "gate")
                or "moe" in mlp.__class__.__name__.lower()
                or "sparse" in mlp.__class__.__name__.lower()
            ):
                ids.append(index)
        if len(ids) == router_count:
            return ids
    return list(range(router_count))


def load_samples(path: Path) -> list[dict]:
    samples = []
    paths = (
        sorted(path.glob("part-*.jsonl"))
        if path.is_dir()
        else [path]
    )
    if not paths:
        raise ValueError(f"no part-*.jsonl shards found in {path}")
    for shard in paths:
        with shard.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    sample = json.loads(line)
                    if "text" not in sample:
                        raise ValueError("each JSONL sample must contain a text field")
                    samples.append(sample)
    if not samples:
        raise ValueError(f"no samples found in {path}")
    return samples


def build_text(tokenizer, text: str, chat_template: bool) -> str:
    if not chat_template:
        return text
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def collect(args: argparse.Namespace) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "GPU dependencies are missing. Run: bash scripts/bootstrap_gb10.sh"
        ) from error

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in the selected Python environment")

    dtype_map = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer: {args.model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
    )

    device_map = {"": args.device}
    print(
        f"Loading model: {args.model} ({args.dtype}, device={args.device}, "
        f"attention={args.attn_implementation})",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        dtype=dtype,
        device_map=device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
        local_files_only=args.local_files_only,
        attn_implementation=args.attn_implementation,
    )
    model.eval()

    text_config = getattr(model.config, "text_config", model.config)
    top_k = int(getattr(text_config, "num_experts_per_tok"))
    num_experts = int(getattr(text_config, "num_experts"))
    norm_topk = bool(getattr(text_config, "norm_topk_prob", False))
    input_device = model.get_input_embeddings().weight.device

    samples = load_samples(args.input)
    metadata = {
        "record_type": "metadata",
        "backend": "transformers",
        "model": args.model,
        "dtype": args.dtype,
        "device": str(input_device),
        "attention_implementation": args.attn_implementation,
        "max_tokens": args.max_tokens,
        "generate_tokens": args.generate_tokens,
        "chat_template": args.chat_template,
        "num_experts": num_experts,
        "experts_selected_per_token": top_k,
        "experts_emitted_per_token": min(args.output_top_k or top_k, top_k),
        "layer_stride": args.layer_stride,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "transformers_version": __import__("transformers").__version__,
        "machine": platform.machine(),
        "quantization_note": "BF16/FP16 Transformers routing; no GGUF quantization.",
    }

    output_handle = (
        gzip.open(args.output, "wt", encoding="utf-8")
        if args.output.suffix == ".gz"
        else args.output.open("w", encoding="utf-8")
    )
    with output_handle as output:
        output.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        for sample_index, sample in enumerate(samples, start=1):
            started = time.perf_counter()
            rendered = build_text(tokenizer, sample["text"], args.chat_template)
            prompt_limit = max(8, args.max_tokens - args.generate_tokens)
            encoded = tokenizer(
                rendered,
                return_tensors="pt",
                truncation=True,
                max_length=prompt_limit,
                add_special_tokens=not args.chat_template,
            )
            encoded = {key: value.to(input_device) for key, value in encoded.items()}
            prompt_token_count = int(encoded["input_ids"].shape[1])

            with torch.inference_mode():
                if args.generate_tokens > 0:
                    generated_ids = model.generate(
                        **encoded,
                        max_new_tokens=args.generate_tokens,
                        do_sample=False,
                        use_cache=True,
                    )
                    input_ids = generated_ids[:, : args.max_tokens]
                    attention_mask = torch.ones_like(input_ids)
                else:
                    input_ids = encoded["input_ids"]
                    attention_mask = encoded.get(
                        "attention_mask", torch.ones_like(input_ids)
                    )

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_router_logits=True,
                    return_dict=True,
                    logits_to_keep=1,
                )

            router_logits = outputs.router_logits
            if not router_logits:
                raise RuntimeError(
                    "model returned no router_logits; verify that it is a supported MoE checkpoint"
                )

            token_ids = input_ids[0].detach().cpu().tolist()
            token_pieces = [
                tokenizer.decode(
                    [token_id],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                for token_id in token_ids
            ]
            layer_ids = find_moe_layer_ids(model, len(router_logits))

            for router_index, (layer_id, logits) in enumerate(
                zip(layer_ids, router_logits, strict=True)
            ):
                if router_index % args.layer_stride != 0:
                    continue
                if logits.ndim == 3:
                    logits = logits[0]
                elif logits.ndim == 2:
                    logits = logits.reshape(-1, num_experts)
                else:
                    raise RuntimeError(
                        f"unsupported router-logit shape at layer {layer_id}: {tuple(logits.shape)}"
                    )
                if logits.shape[0] != len(token_ids):
                    raise RuntimeError(
                        f"router sequence length {logits.shape[0]} != token count {len(token_ids)}"
                    )

                probabilities = torch.softmax(logits.float(), dim=-1)
                weights, indices = torch.topk(probabilities, top_k, dim=-1)
                if norm_topk:
                    weights = weights / weights.sum(dim=-1, keepdim=True)
                emitted_top_k = min(args.output_top_k or top_k, top_k)
                weights = weights[:, :emitted_top_k]
                indices = indices[:, :emitted_top_k]
                indices_np = indices.detach().cpu().numpy()
                weights_np = weights.detach().cpu().numpy()
                for row in rows_from_topk(
                    sample,
                    token_ids,
                    token_pieces,
                    layer_id,
                    indices_np,
                    weights_np,
                    prompt_token_count,
                ):
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")

            output.flush()
            elapsed = time.perf_counter() - started
            print(
                f"[{sample_index}/{len(samples)}] {sample.get('id', '')}: "
                f"{len(token_ids)} tokens, {len(router_logits)} MoE layers, {elapsed:.2f}s",
                flush=True,
            )
            del outputs, input_ids, attention_mask

    print(f"Trace written to {args.output}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect per-token MoE routing with Hugging Face Transformers"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn-implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--generate-tokens", type=int, default=0)
    parser.add_argument(
        "--layer-stride",
        type=int,
        default=1,
        help="Emit every Nth MoE layer; computation is unchanged but traces are smaller.",
    )
    parser.add_argument(
        "--output-top-k",
        type=int,
        default=0,
        help="Number of selected experts to emit; 0 emits the model's full Top-k.",
    )
    parser.add_argument("--chat-template", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    if args.max_tokens < 8:
        parser.error("--max-tokens must be at least 8")
    if args.generate_tokens < 0 or args.generate_tokens >= args.max_tokens:
        parser.error("--generate-tokens must be >= 0 and smaller than --max-tokens")
    if args.layer_stride < 1 or args.output_top_k < 0:
        parser.error("--layer-stride must be >= 1 and --output-top-k >= 0")
    return args


def main() -> None:
    collect(parse_args())


if __name__ == "__main__":
    main()
