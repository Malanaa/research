# Does exact group skipping win at equal budgets?

This follow-up to [Exact Group Skipping in ReGLU with Shared Convex Gates](../../papers/exact-group-skipping-in-reglu-with-shared-convex-gates/exact-group-skipping-in-reglu-with-shared-convex-gates.pdf) includes the methods, tables, and plot. Filenames shown as code in the method notes refer to the original experiment workspace.

## Finding

**The advantage did not survive the stronger comparisons tested here.** The validation-selected narrow dense model had lower test perplexity and lower p50 and p95 on all three seeds, while using about 22% fewer leading FFN MACs. The best same-budget dense option also beat the anchor at every seed. The separate OPT-350M test found a quality loss at essentially equal compute.

The hardware and conversion experiments sharpen the distinction. The inactivity decision works as intended. On the trained small models it can remove a substantial fraction of the wide checkpoint's FFN work. Against a tuned smaller dense network, a useful quality and latency advantage did not carry across the tested settings. On a pretrained model, the matched-compute dense conversion preserved more quality.

## CPU comparisons selected on validation

Twenty-four float32 checkpoint evaluations cover the existing width-512 dense, top-two, and anchor models and a 12-fit dense width sweep at hidden widths 128, 160, 192, and 384. All use the same Tiny Shakespeare corpus, width-512 Transformer, three seeds, and 750 training updates. Three dense widths also have dynamic QNNPACK 8-bit FFN variants. Each option is timed on the same 64-position cached decode workload, including attention, normalization and the output head. GPU training and all other performance measurements finished before the CPU timings.

The frozen protocol selects the fastest alternative within 1% validation perplexity, the best-quality alternative within 5% validation p50, and the best-quality float32 alternative at or below the anchor's leading validation FFN MACs. Tolerances are practical margins, with no significance claim. The test comparison reports whether each validation budget still holds and includes p95. Biases, nonlinearities, and attention are outside leading FFN MACs, but counted in measured decode latency.

| Comparison | Validation picks for seeds 44 / 55 / 66 | Test PPL, mean | CPU p50 / p95, median (μs) | Test FFN MACs, median |
| --- | --- | ---: | ---: | ---: |
| Shared convex gates | Same checkpoint for each paired comparison | 10.322 | 205.5 / 263.0 | 503.4 K |
| Fastest at matched quality | Dense widths 128 / 128 / 128 | 10.191 | 181.1 / 200.8 | 393.2 K |
| Best quality at matched latency | Dense widths 256 / 256 / 128 | 10.122 | 186.5 / 207.2 | 786.4 K |
| Best quality at equal or lower MACs | Dense widths 160 / 128 / 128 | 10.168 | 181.1 / 202.4 | 393.2 K |

All nine validation-selected alternatives stayed within the intended test constraint and had better test PPL, p50, and p95. The native CPU int8 alternatives stayed close in perplexity to their float32 counterparts. The tested QNNPACK backend was slower end to end, so no int8 row won the selection. This is a backend result for that implementation.

[Per-seed measurements](frontier/measured.csv) · [Selected comparisons](frontier/summary.json) · [Frozen protocol](frontier/protocol.json) · [Quality and cost plot](frontier/frontier.png)

## Apple M5 GPU

Metal kernels check each group's actual anchor scores on-device, then avoid fetching the inactive group's value and output weights. The controls include packed native MPS dense GEMMs, a buffered dense variant with a fused activation epilogue, GPU-native top-two routing, and both optimized full and forced-full execution of the same anchor weights. All operator paths run on the GPU. The tests include float32, float16, batch sizes 1, 4, 16, and 64, 16- and 64-position cache contexts, and independent rows versus continuous prefill rows in isolated FFNs.

At batch one with a 64-position cache, median synchronized float32 full decode was **449 μs** for Metal skip and **447 μs** for narrow dense (hidden width 256). The same anchor weights took **608 μs** on the forced-full Metal path and **691 μs** on the full MPS path. At batch 64, skipping took **2.73 ms** and narrow dense took **1.29 ms**. The float16 narrow model also led at those two operating points. The custom kernel's isolated batch-one speedup relative to the narrow FFN therefore does not establish a model-level advantage. The GPU width sweep broadens the narrow control.

In a second, interleaved GPU pass across all dense widths, the float32 width-128 FFN model decoded in **435 μs** versus **464 μs** for the anchor model at batch one. Its separately scored float32 checkpoint perplexity was **10.191** versus **10.322**. The p95 medians for those two paths were **496 μs** and **487 μs**, respectively. At float16, the best observed narrow latency was **387 μs** (hidden width 160) versus **422 μs** for Metal skip at batch one. At batch 64, those paths took **1.06 ms** and **2.42 ms**, respectively. The 306-cell sweep measures latency at both dtypes. The perplexities come from the float32 checkpoints. [Interleaved GPU width sweep](gpu/m5_frontier_summary.csv) (summary of `gpu/m5_frontier.json`).

The measured 587,520 per-group comparisons matched the reference activity masks. GPU exactness refers to skipping versus evaluating the same representation. Across 45,900 cached-decode comparisons there were nine argmax differences, all in float16. This is separate from the activity mask check. GPU latency includes synchronization; queued throughput excludes token sampling and request scheduling. CUDA, energy, and measured DRAM bandwidth were unavailable. These are Apple GPU timings.

[GPU methods](gpu/README.md) · [Cached decode data](gpu/m5_decode_summary.csv) · [FFN data](gpu/m5_results_summary.csv)

## Conversion of a 331M-parameter pretrained language model

The pilot converted four of 24 FFNs in the published [OPT-350M checkpoint](https://huggingface.co/facebook/opt-350m). It uses ordinary ReLU. The comparison leaves other model components unchanged. The anchor variant groups teacher responses, initializes shared gates from pretrained rows, and distills local FFN outputs. The dense control keeps neurons using activation and output-column importance, gets the same distillation data and update budget, and is tuned against validation activity to match the anchor's realized compute. Original teacher weights, data, and sampled windows are pinned.

| Full-model scorer | Test BPE perplexity | Mean leading MACs per token in those four FFNs |
| --- | ---: | ---: |
| Original checkpoint | 51.949 | 33.554 M |
| Importance-pruned and distilled dense | 63.389 | 6.300 M |
| Convex gate conversion | 70.092 | 6.292 M |

The converted models' test MAC budgets differ by 0.13%. The anchor's extra loss was **0.1005 nats/token** versus the dense control across 6,144 test targets (48 contexts). A paired context bootstrap interval was **[0.0848, 0.1163]**. This measures variation over test contexts for one conversion seed. The comparison supplies pretrained quality evidence and no optimized end-to-end OPT timing. Neither conversion matched the original teacher. The experiment does not test larger 1B–3B models, modern SwiGLU conversion, instruction following, or reasoning. [OPT paper](https://arxiv.org/abs/2205.01068)

[Conversion details and fresh-process replay](pretrained/README.md)

## Quantization and reproduction

Keeping the gate scorer in float32 and storing the independent value and output matrices at 8 or 4 bits preserved the validity of the certificate for each quantized model. Packed storage for those matrices shrank by **3.92×** and **7.70×**, respectively, including row scales. Across three Shakespeare seeds the maximum absolute perplexity changes were **0.00025** at 8 bits and **0.0032** at 4 bits. The reference path unpacks into float32 arithmetic; these are quality and storage measurements. The QNNPACK comparator in the CPU frontier is the deployed low-bit timing control. [Packed reference records](quantization/results.json)

A separate scoring program reproduced full-window quality from **18 archived checkpoints** on the same Mac. The maximum NLL discrepancy was **5.98×10⁻⁷ nats/token** across the two corpora. A fresh CPU retrain of a 500-step paper run gave perplexity **10.9402** versus **10.9414** from the archived MPS fit. A separate process also reproduced the three recorded OPT losses. These are internal checks against execution, training and archival errors. An external machine and investigator have yet to replicate these results.

The separate latency harness preserved the direction for all three width-512 seeds. Its median-of-seed CPU p50 was **657 μs** for wide dense, **197 μs** for anchor skip, **528 μs** for full evaluation of those anchor weights, and **184 μs** for narrow dense. The wide-to-skip ratio was **3.33×**, compared with the paper's **4.1×**. Different cache layout and timing schedules can move the absolute numbers. The narrower dense model led in every seed. [Independent latency replay](reproduction/shakespeare_512_timing_summary.csv) (per-seed summary of `reproduction/shakespeare_512_timing.json`).

[Separate audit](reproduction/README.md) · [Follow-up methods](REPRODUCE.md) · [Environment and source hashes](environment.json)
