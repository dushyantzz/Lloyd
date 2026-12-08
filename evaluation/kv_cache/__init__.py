"""Track A -- KV-cache / long-context LLM evaluation.

Implements the spec's Section 2: LongBench, RULER and Needle-in-a-Haystack
harnesses measuring how much TurboQuant-compressed KV caches hurt actual
model output quality, against full-precision and FP8 baselines.
"""
