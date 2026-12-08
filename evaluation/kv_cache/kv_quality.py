"""KV-cache quality evaluation: measure the downstream cost of cache compression.

The full pipeline (per the KV-cache track spec) is:

    load model -> run a real prompt through the model with a
    QuantizedKVCache -> compare the logits against the full-precision cache
    -> record max |dlogits|, KL divergence over the next-token
    distribution, top-1 agreement, and the honest memory accounting
    (bits/row and bytes/token) for each quantization config.

For self-contained reproducibility (no external LM corpus needed) the
default prompt is a short synthetic factual passage with a question, and
per the spec's honesty requirements the default runs include the
``fp16`` un-quantized control (dlogits must be exactly 0) and the
mixed-precision TurboQuant configurations of the paper.

Memory accounting is measured from the actual stored cache object
(``memory_bits``), not from advertised compression alone (spec: never
trust a ``bytes_per_vector`` claim without the honest float sidecar
counted).
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path
import sys

import numpy as np
import torch

repo_root = Path(__file__).resolve().parents[2]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from evaluation.common.results import ResultsFile, RunConfig  # noqa: E402
from evaluation.kv_cache.kv_quantizer import (  # noqa: E402
    QuantizedKVCache,
    make_row_quantizer,
)

DEFAULT_PROMPT = (
    "The capital of France is Paris. The capital of Germany is Berlin. "
    "The capital of Italy is Rome. The capital of Spain is Madrid. "
    "Question: What is the capital of Italy? Answer:"
)


@dataclass
class KVResult:
    """One measured (config, prompt) outcome."""

    config: dict = field(default_factory=dict)
    dlogits_max: float = 0.0
    dlogits_mean: float = 0.0
    kl_next_token: float = 0.0
    top1_agreement: float = 0.0
    answer_top1_agreement: float = 0.0  # top-1 token over the answer prompt
    bits_per_row: float = 0.0
    bits_per_channel: float = 0.0
    bytes_per_token_per_layer: float = 0.0
    compression_vs_fp16: float = 0.0
    cache_wall_time_s: float = 0.0

    def to_dict(self) -> dict:
        return {
            "dlogits_max": self.dlogits_max,
            "dlogits_mean": self.dlogits_mean,
            "kl_next_token": self.kl_next_token,
            "top1_agreement": self.top1_agreement,
            "answer_top1_agreement": self.answer_top1_agreement,
            "bits_per_row": self.bits_per_row,
            "bits_per_channel": self.bits_per_channel,
            "bytes_per_token_per_layer": self.bytes_per_token_per_layer,
            "compression_vs_fp16": self.compression_vs_fp16,
            "cache_wall_time_s": self.cache_wall_time_s,
        }


def _kl_divergence(logits_a: np.ndarray, logits_b: np.ndarray) -> float:
    """KL(p_a || p_b) over the next-token distribution of the last position."""
    a = logits_a[-1].astype(np.float64)
    b = logits_b[-1].astype(np.float64)
    pa = np.exp(a - a.max())
    pb = np.exp(b - b.max())
    pa /= pa.sum()
    pb /= pb.sum()
    return float(np.sum(pa * (np.log(pa) - np.log(pb))))


def _run_with_cache(model, tokenizer, prompt: str, cache_factory):
    """Run ``prompt`` through the model with a fresh cache built by
    ``cache_factory()``; returns (logits for the full prompt, wall time, cache)."""
    inputs = tokenizer(prompt, return_tensors="pt")
    cache = cache_factory()
    torch.manual_seed(0)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(**inputs, past_key_values=cache, use_cache=True)
    elapsed = time.perf_counter() - t0
    return out.logits[0].detach().numpy(), elapsed, cache


def evaluate_config(
    model,
    tokenizer,
    prompt: str,
    ref_logits: np.ndarray,
    make_cache,
    config: dict,
) -> KVResult:
    """Run one quantized-cache configuration and measure the damage."""
    logits, wall_time, cache = _run_with_cache(
        model, tokenizer, prompt, make_cache
    )

    diff = logits - ref_logits
    top1_ref = ref_logits.argmax(axis=1)
    top1_new = logits.argmax(axis=1)

    res = KVResult(config=config)
    res.dlogits_max = float(np.abs(diff).max())
    res.dlogits_mean = float(np.abs(diff).mean())
    res.kl_next_token = _kl_divergence(ref_logits, logits)
    res.top1_agreement = float((top1_ref == top1_new).mean())
    # The answer position is the last token of the prompt (the model's
    # prediction for the next token).
    res.answer_top1_agreement = float(top1_ref[-1] == top1_new[-1])
    res.cache_wall_time_s = wall_time

    # Honest memory accounting from the stored codes (never the fp16
    # reconstructions attention actually sees).
    if isinstance(cache, QuantizedKVCache) and cache.rows_quantized() > 0:
        n_layers = len(cache.layers)
        tokens = cache.get_seq_length()
        head_dim = cache.layers[0].k_quantizer.dim
        res.bits_per_row = float(cache.layers[0].k_quantizer.bits_per_row())
        res.bits_per_channel = float(cache.layers[0].k_quantizer.bits_per_channel)
        # bits/token/layer across all heads, K+V combined:
        per_token_layer = cache.memory_bits() / (n_layers * tokens)
        res.bytes_per_token_per_layer = float(per_token_layer / 8.0)
        # Compression axis: how many times smaller than the fp16 baseline
        # (16.0 / code bits per channel -- same convention as
        # QuantizedKVCache.compression_ratio_vs_fp16).
        res.compression_vs_fp16 = float(16.0 / res.bits_per_channel)
    return res


# Spec 4.4: the mandated operating-point ladder for the KV-cache track.
# ``full_precision_wrapped`` is the *plumbing control*: a QuantizedKVCache
# wrapping a no-op quantizer must reproduce the plain DynamicCache logits
# bit-exactly (dlogits == 0), proving any downstream degradation comes from
# quantization alone, never from the cache wrapper.
#
# Mixed configs use the paper's 25%-outlier channel split; the effective
# bit-widths are labeled with the same convention (and the same flagged
# arithmetic note) as the vector-search track: eff = 0.25*b_out + 0.75*b_reg.
KV_CONFIGS = [
    dict(method="full_precision", label="full_precision_wrapped", kwargs={}),
    dict(method="fp8", label="fp8", kwargs={}),
    dict(method="int8", label="int8", kwargs={}),
    dict(method="turboquant", label="turboquant_b2", kwargs=dict(bit_width=2)),
    dict(method="turboquant", label="turboquant_b4", kwargs=dict(bit_width=4)),
    dict(
        method="turboquant", label="turboquant_b2.5_split",
        kwargs=dict(
            bit_width=4, outlier_fraction=0.25,
            outlier_bit_width=4, regular_bit_width=2,
        ),
    ),
    dict(
        method="turboquant", label="turboquant_b3.5_split",
        kwargs=dict(
            bit_width=5, outlier_fraction=0.25,
            outlier_bit_width=5, regular_bit_width=3,
        ),
    ),
]


def _config_to_run_config(cfg: dict, model_id: str, seed: int) -> RunConfig:
    kw = cfg["kwargs"]
    eff_bits = None
    if "bit_width" in kw:
        eff_bits = float(kw["bit_width"])
        if kw.get("outlier_fraction"):
            eff_bits = (
                kw["outlier_fraction"] * kw["outlier_bit_width"]
                + (1.0 - kw["outlier_fraction"]) * kw["regular_bit_width"]
            )
    return RunConfig(
        track="kv_cache",
        method=cfg["method"],
        bit_width=eff_bits,
        model=model_id,
        outlier_fraction=kw.get("outlier_fraction"),
        outlier_bit_width=kw.get("outlier_bit_width"),
        regular_bit_width=kw.get("regular_bit_width"),
        seed=seed,
    )


def _print_table(results: list[tuple[dict, KVResult]]) -> None:
    hdr = (
        f"{'config':<28}{'dlog_max':>10}{'dlog_mean':>11}{'KL@ans':>10}"
        f"{'top1':>7}{'ans_top1':>9}{'bits/ch':>9}{'x_fp16':>8}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))
    for cfg, res in results:
        print(
            f"{cfg['label']:<28}{res.dlogits_max:>10.4f}{res.dlogits_mean:>11.5f}"
            f"{res.kl_next_token:>10.5f}{res.top1_agreement:>7.3f}"
            f"{res.answer_top1_agreement:>9.3f}"
            f"{res.bits_per_channel:>9.3f}{res.compression_vs_fp16:>8.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default="gpt2",
        help="HF model id (default: gpt2; any transformers causal LM works)",
    )
    parser.add_argument(
        "--prompt", default=DEFAULT_PROMPT,
        help="evaluation prompt (default: synthetic factual QA passage)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=[0, 1],
        help="quantizer seeds to average over (default: 0 1)",
    )
    parser.add_argument(
        "--out", default=None,
        help="output results JSON path (default: evaluation/kv_cache/results/)",
    )
    args = parser.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()

    # Reference: the *plain* DynamicCache (true fp16 production baseline).
    ref_logits, _, _ = _run_with_cache(
        model, tokenizer, args.prompt, lambda: None
    )

    out_path = (
        Path(args.out).resolve()
        if args.out
        else Path(__file__).resolve().parent / "results"
        / f"kv_{args.model.replace('/', '_')}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_file = ResultsFile(
        out_path,
        meta={
            "track": "kv_cache",
            "model": args.model,
            "prompt": args.prompt,
            "seeds": args.seeds,
            "n_configs": len(KV_CONFIGS),
            "note": (
                "logit deviation vs plain fp16 DynamicCache on one forward "
                "pass; full_precision_wrapped is the bit-exact plumbing "
                "control and must show dlogits_max == 0"
            ),
        },
    )

    for seed in args.seeds:
        seed_results: list[tuple[dict, KVResult]] = []
        for cfg in KV_CONFIGS:
            def factory(head_dim: int, cfg=cfg, seed=seed):
                return make_row_quantizer(
                    cfg["method"], head_dim, seed=seed, **cfg["kwargs"]
                )

            res = evaluate_config(
                model, tokenizer, args.prompt, ref_logits,
                lambda: QuantizedKVCache(factory), cfg,
            )
            res.config = {"label": cfg["label"], "seed": seed, **cfg["kwargs"]}
            seed_results.append((cfg, res))
            results_file.add_row(
                _config_to_run_config(cfg, args.model, seed), res.to_dict()
            )
        print(f"\n=== seed {seed} (model={args.model}) ===")
        _print_table(seed_results)
        # Hard honesty gate: the plumbing control must be bit-exact.
        control = next(
            res for cfg, res in seed_results
            if cfg["label"] == "full_precision_wrapped"
        )
        assert control.dlogits_max == 0.0, (
            "full_precision control deviates from the plain DynamicCache -- "
            "the cache wrapper itself corrupts logits; results invalid"
        )
        assert control.answer_top1_agreement == 1.0

    # ResultsFile._flush() persists JSON+CSV on every add_row call, so the
    # data is already on disk; nothing further to save.
    print(f"\nResults written to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

