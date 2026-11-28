# Independent archive audit

The checker reconstructs held-out windows from the pinned raw corpus or the pinned WikiText-2 Parquet files. It reloads the actual checkpoints and computes token NLL from logits using float64 log-sum-exp and summation implemented separately from the training harness. It compares the original test NLL, the selected validation NLL, and the target counts. It also reconstructs the exact archived timing contexts independently.

For logit and latency replay, the checker builds its own prefix KV buffers and cached single-token decode. Native replays call the paper's original Accelerate C operators through the existing packing layer. The cached Torch and native paths both run a numerical tolerance check against a full causal model forward. Timing interleaves execution paths within each seed, includes cache update and logits, and excludes prompt prefill, tokenization, and sampling. The JSON records every timing call and checkpoint/corpus/source hashes.

This is an independently implemented, same-host audit. It shares model definitions, recorded checkpoints and C operators with the study. It does not constitute an external laboratory replication. A separate CPU process also retrains one width-128 anchor configuration from scratch at the exact archived seed and 500-step settings. The CPU and MPS paths need not reproduce identical trained weights.

## Verification results

| Archive | Checkpoint set | Test targets per checkpoint | Max. absolute test NLL difference | Max. relative logit L2 error | Argmax agreement |
| --- | --- | ---: | ---: | ---: | ---: |
| Tiny Shakespeare width 512 | Seeds 44, 55, 66 for wide, narrow, and convex gates | 55,744 | 3.03e-7 | 3.78e-7 | 2,688 / 2,688 |
| WikiText-2 width 256 | Seeds 11, 22, 33 for MAC-matched dense, convex, and signed gates | 65,536 | 5.98e-7 | 2.64e-7 | 3,072 / 3,072 |

Full held-out scoring uses every archived target. Logit parity uses 128 archived contexts per checkpoint and compares each evaluated execution path to the full-context reference. NLL units are nats per byte. The width-128 seed-11 anchor retrained on CPU at perplexity 10.940155 versus 10.941434 for the archived MPS run.

Shakespeare quality and parity `shakespeare_512_quality.json` · WikiText-2 quality and parity `wikitext2_quality.json` · Fresh retraining record `retrain_128.json`

## Independent CPU latency replay

These are medians of the three per-seed timing percentiles on the Apple M5. Each path ran 640 single-token decode calls per seed with prepared KV buffers.

| Width-512 Shakespeare execution | Decode p50 (µs) | Decode p95 (µs) |
| --- | ---: | ---: |
| Wide dense | 656.75 | 871.46 |
| Convex gates, same weights, full evaluation | 528.27 | 711.96 |
| Convex gates, exact skipping | 197.44 | 264.29 |
| Narrow dense | 184.00 | 208.54 |

Exact skipping runs 3.33× faster than wide dense and 2.68× faster than full evaluation of its own weights in this replay. Narrow dense still has lower p50 latency in every seed. The original absolute latencies and 4.1× ratio differ from this replay, which uses an independently written cache path and interleaves timing blocks across checkpoints. The ordering survives both harnesses. These measurements cover warm single-token decode and exclude prompt prefill, sampling, and tokenization.

[Per-seed replay percentiles](shakespeare_512_timing_summary.csv) from `shakespeare_512_timing.json`.
