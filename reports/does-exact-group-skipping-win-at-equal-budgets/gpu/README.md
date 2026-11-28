# Exact group skipping on Apple M5

**Result.** The custom kernel accelerated its FFN at batch one, but this did not establish an end-to-end advantage over smaller dense checkpoints at better or similar holdout quality. At 64 independent rows, even full execution of the same anchor checkpoint with stock MPS GEMM beat the sparse prototype.


This benchmark runs trained width-512 Shakespeare checkpoint weights on the Apple M5 GPU. It is a deployment probe for those two-block models. The checkpoints' held-out language quality is in shakespeare_512.json `../../paper_results/shakespeare_512.json`. The GPU experiments use the same checkpoint weights and held-out contexts for all implementations of a given model.

`skip.metal` implements the anchor FFN as two shader dispatches after the shared MPS affine score projection. The first shader checks the score certificate on-device before touching each group's intermediate and value weights. The second checks the activity mask before reading that group's output weights. A same-shader full control forces both products on every group. The mask is checked against a separately evaluated PyTorch maximum on every timed input, including exact-zero cases. Accumulations are float32 in either precision mode. Float16 weight/activation mode rounds intermediate value, gate and product tensors to match the reference closely. This is a SIMD reduction implementation with one token row at a time; it does not implement an active-row/tensor-matrix fusion kernel.

The control paths include:

- Dense wide and narrow variants, each using packed stock MPS matrix products. The buffered alternative also preallocates scratch and uses a fused ReLU-product epilogue.
- The fixed top-two router with GPU-side stable selection and Metal weight skipping. The standalone FFN benchmark also measures full packed evaluation and GPU-only selected-row weight gather followed by batched GEMMs.
- Stock MPS full execution of the anchor layer and the same Metal anchor kernels forced to execute all groups.

The FFN benchmark uses two workloads, with independent last-token rows and contiguous rows within a prompt. It measures batch sizes 1, 4, 16 and 64. The cached-model benchmark measures the complete forward call for one token per sequence at context lengths 16 and 64, at the same batch sizes. Prefix K/V construction, input copying, shader compilation and model loading occur outside timing. The cached call includes the embedding, cache write, attention, normalization, FFN, residual and vocabulary head. No CPU operator fallback is allowed. The model row-selection seed is fixed, the implementation and input order are shuffled within repeat, and all paths warm up before timing. Model sizes here cannot establish relative performance for large pretrained checkpoints or CUDA hardware. Wall-clock latency does not measure hardware bandwidth or energy.

The FFN raw results `m5_results.json` and cached decode raw results `m5_decode.json` include all timings, settings and platform details. The corresponding summary CSVs preserve separate precision and workload cells. Their p50 and p95 are the medians of each seed/layer cell's synchronized percentiles (FFN), or each seed's percentiles (decode). Queued measurements amortize one synchronization over a fixed number of calls, and are reported separately. [PyTorch Metal shader API](https://docs.pytorch.org/docs/main/generated/torch.mps.compile_shader.html)


## Measurements

The standalone sweep includes 960 timing cells. The cached model sweep includes 432 cells with the original wide, narrow, routed and anchor checkpoints. The [expanded GPU frontier](m5_frontier_summary.csv) adds width 128, 160, 192 and 384 dense FFNs and measures all candidates in randomized, cross-model order. The three seeds, 64-token context, and exact held-out input rows match across candidates. Table p50 and p95 give medians across three checkpoint replicates. The best dense entries choose the path with the lower p50 from the two measured executors, and use that path's p95. Test perplexity is from the trained checkpoint records rather than a new language-quality trial in float16.

| Cached path, 64-token context | Holdout perplexity | FP32 B1 p50 / p95 (µs) | FP16 B1 p50 / p95 (µs) | FP16 B64 p50 (µs) |
| --- | ---: | ---: | ---: | ---: |
| Convex anchors, Metal skip | 10.3224 | 463.8 / 486.5 | 422.0 / 549.9 | 2,416.4 |
| Dense h128, best dense | 10.1905 | 434.6 / 496.0 | 392.5 / 407.2 | 1,065.0 |
| Dense h160, best dense | 10.2469 | 463.9 / 478.4 | 387.2 / 414.2 | 1,060.4 |
| Dense h256, best dense | 10.1558 | 454.1 / 496.5 | 392.0 / 494.5 | 1,060.2 |
| Wide dense, best dense | 10.3339 | 610.4 / 691.5 | 480.6 / 493.4 | 1,294.2 |
| Fixed top-two, Metal selection | 10.4963 | 492.2 / 507.6 | 430.3 / 458.3 | 1,484.1 |

In standalone FP32 FFN work using different contexts, Metal skip at batch one took 214.1 µs versus 340.0 µs for same-weight MPS full evaluation and 321.8 µs for the faster of the two narrow h256 implementations. At 64 rows the comparison was 886.3 versus 521.4 versus 412.8 µs.

All 587,520 standalone on-device mask comparisons matched the analytic anchor or stable router selection. Maximum standalone relative output L2 error was 8.90e-4 across precision modes. The main cached sweep reproduced all FP32 reference argmax outputs. FP16 had nine differences among the 22,950 tested logits rows, with max relative L2 of 5.18e-4. The interleaved sweep had eight differences and max relative L2 of 3.88e-4 across both modes. These are numerical implementation checks. The order of floating-point accumulation may change logits near ties.

Raw interleaved results are in `m5_frontier.json` and its flat CSV `m5_frontier.csv`.
