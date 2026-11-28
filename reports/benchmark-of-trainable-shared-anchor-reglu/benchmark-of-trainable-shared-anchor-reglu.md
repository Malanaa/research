# Benchmark of trainable shared-anchor ReGLU

The experiment tests whether a neural network can learn to use only a few groups of neurons per input, then execute those groups fast enough to beat conventional models on the same held-out task.

Each group shares four learned affine gate scores. Its neuron gates are convex combinations of those scores, and four neurons copy the scores directly. The largest group gate equals the largest shared score. A nonpositive maximum guarantees that the group's ReLUs are zero, so the CPU omits its value and output matrix products. The implementation trains through PyTorch and executes batch-one inference with a native Accelerate kernel. [Connection rule and prior art](exact-group-skipping-with-shared-relu-gates.md)

## Experiments

| Task | Data and training | Methods |
| --- | --- | --- |
| Fashion-MNIST classification | 20,000 training images, 3,000 validation images, 10,000 official test images. Five epochs per fit. Three seeds (11, 22, 33). | Wide dense ReGLU (1,024 units), two smaller dense models (64 and 107 units), fixed top-2 router, anchors with and without a sparsity loss. |
| Tiny Shakespeare next-character prediction | Contiguous newline-aligned 90/5/5 train, validation, and test splits. Width 128, two blocks with four attention heads, 64-character context. 500 AdamW updates per fit, 16 contexts per update. Three seeds (11, 22, 33). | Width-matched 512-unit dense ReGLU, 64-unit dense, fixed top-2 router, anchors with no pressure, ordinary pressure, or stronger pressure. |
| Wider text check | Same corpus and training schedule. Width 512, two blocks with eight heads. One seed (44). | Width-matched 2,048-unit dense ReGLU, 256-unit dense, fixed top-2 router, budgeted anchors. |

Every conditional variant has 16 groups, with 64 neurons per group on vision, 32 on the width-128 text model and 128 on the width-512 model. The routed baseline uses a separate trained projection, stable top-2 selection, and rescales selected groups by twice the sigmoid of each route score. The smaller text models match the routed models' active hidden width. The 107-unit vision model matches the budgeted anchor's leading matrix arithmetic at two active groups. All comparisons use the same surrounding model within a suite. [Fashion-MNIST](https://arxiv.org/abs/1708.07747) · [Tiny Shakespeare source](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

The anchor training loss increases gradually after warmup. It penalizes the soft active fraction above 2/16 and adds a small group balance term. Vision selects the most accurate checkpoint meeting a validation budget of at most 2.5 active groups, or the lowest-activity checkpoint if none qualifies. Text selects the lowest validation negative log likelihood among checkpoints trained at full sparsity pressure. All quality numbers come from held-out examples. Checkpoint selection uses validation data only.

## Results

**The learned skip works. The narrow dense baselines still set a higher bar.** Across 40 fits, regularized anchors reached roughly two active groups out of 16. On the two three-seed suites, the approach did not beat smaller dense models at matched held-out quality and latency.

On Fashion-MNIST, skipping was 3.41× faster for the FFN and 2.13× faster for the classifier compared with evaluating the same checkpoint in full. Accuracy was 84.95% versus 85.78% for the faster 64-unit dense model.

At text width 128, budgeted anchors gave 10.940 perplexity versus 10.947 for narrow dense and 10.896 for top-2 routing. Skipping helped the same anchor checkpoint, but attention and other work limited the measured decoding gain to 1.13×.

At text width 512, budgeted anchors ran 3.31× faster than the wide dense model end-to-end at similar perplexity (10.668 versus 10.674). They beat the fixed top-2 model on perplexity and median latency. Narrow dense still scored lower perplexity (10.560) and the anchor variant took 1.16× as long. The width-512 check used one seed and the same short training budget as the small models. It gives a scale datapoint rather than a reliable ordering across seeds.

Unrestricted anchors activate many groups. Stronger pressure lowers occupancy at the expense of text perplexity. Fixed top-2 routing gives a fixed tile count, while learned anchors have an activity tail. This is visible in the latency tails even at similar medians. Group utilization and per-example counts sit in the raw records.

Quality shows the mean ± sample SD across seeds (one measurement for width 512). Timings show the median of the per-checkpoint p50 and p95 on the native execution paths. Active counts show the median seed's mean and worst-layer p95 across held-out examples. Dashes indicate that the dense model evaluates all hidden units.

### Fashion-MNIST

| Model | Accuracy (%) ↑ | Active groups (mean / p95) | FFN p50 (μs) | Full p50 / p95 (μs) |
| --- | ---: | ---: | ---: | ---: |
| Wide dense | 86.140 ± 0.082 | — | 40.42 | 54.21 / 57.08 |
| MAC-matched dense | 85.823 ± 0.362 | — | 9.25 | 22.50 / 23.34 |
| Dense 64 | 85.777 ± 0.188 | — | 7.92 | 20.71 / 21.92 |
| Top-2 router | 85.810 ± 0.707 | 2.00 / 2 | 11.00 | 23.79 / 27.06 |
| Anchors, no budget | 86.017 ± 0.457 | 9.65 / 13 | 25.96 | 34.81 / 41.88 |
| Anchors, budgeted | 84.953 ± 0.775 | 1.97 / 3 | 9.73 | 22.79 / 27.25 |

### Tiny Shakespeare, width 128

| Model | Perplexity ↓ | Active groups (mean / p95) | FFN p50 (μs) | Full p50 / p95 (μs) |
| --- | ---: | ---: | ---: | ---: |
| Wide dense | 10.716 ± 0.041 | — | 18.58 | 116.71 / 124.25 |
| Narrow dense | 10.947 ± 0.055 | — | 9.83 | 113.67 / 120.71 |
| Top-2 router | 10.896 ± 0.049 | 2.00 / 2 | 13.17 | 119.17 / 125.84 |
| Anchors, no budget | 10.816 ± 0.022 | 15.22 / 16 | 31.58 | 130.88 / 140.10 |
| Anchors, budgeted | 10.940 ± 0.068 | 1.92 / 4 | 13.15 | 117.04 / 124.00 |
| Anchors, strict | 11.071 ± 0.075 | 1.85 / 3 | 13.21 | 117.88 / 129.39 |

### Tiny Shakespeare, width 512

| Model | Perplexity ↓ | Active groups (mean / p95) | FFN p50 (μs) | Full p50 / p95 (μs) |
| --- | ---: | ---: | ---: | ---: |
| Wide dense | 10.674 | — | 410.73 | 731.33 / 1193.37 |
| Narrow dense | 10.560 | — | 24.04 | 190.08 / 211.55 |
| Top-2 router | 10.876 | 2.00 / 2 | 39.10 | 253.88 / 294.22 |
| Anchors, budgeted | 10.668 | 1.70 / 4 | 26.79 | 220.83 / 302.23 |

![Accuracy and perplexity versus CPU latency](trained_results/quality_latency.png)

## Timing and checks

Training ran locally with PyTorch float32 through MPS. Inference timing used the M5 CPU, float32, one PyTorch thread and one Accelerate thread. All native paths use Accelerate matrix-vector products. The dense native path packs the gate and value matrices together. The routed and anchor paths pack weights by group. The anchor full path performs bulk products for all of its own groups, providing an optimized reference for the exact skip experiment. Packing and model loading happen before timing.

Latency is measured around each batch-one call on 128 held-out inputs, five repeats, after 32 warmup calls per path. Inputs and executor order are shuffled each repeat. Vision timings include normalization, the residual, and the classifier. Text timings include embedding, cache updates, attention over 64 positions, the two feed-forward blocks, and the output head. The first 63 positions are prefetched into the key/value cache before timing. Separate FFN timings include both text FFNs and exclude attention. Results are for warm interactive inference. Larger batch throughput, other hardware and optimized quantized runtimes are unmeasured here. Weight bytes in the CSV are calculated from accessed matrices and group counts. Actual DRAM traffic depends on cache residency.

Four tests cover the convex weights and exact maximum, behavior at zero and negative scores, gradients in training, and native equivalence including tied router scores. The benchmark also checked C and PyTorch logits on real held-out inputs from every checkpoint and checked cached decoding against ordinary full-context evaluation. The skip guarantee compares evaluations of identical learned anchor weights. Task quality compares different trained architectures. Floating-point summation order can change low bits.

## Reproduce and inspect

Use the workspace virtual environment with PyTorch 2.15.0, NumPy 2.5.5, and Matplotlib 3.11.2. For a fresh run, choose unused output paths. The vision runner can resume with the same configuration and directory. Run the commands below from the root of the original experiment workspace.

~~~sh
export SDKROOT="$(xcrun --sdk macosx26.5 --show-sdk-path)"
export VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m pytest -q connection_research/tests
.venv/bin/python connection_research/vision_benchmark.py --out connection_research/trained_results/vision
.venv/bin/python connection_research/language_benchmark.py --out connection_research/trained_results/language.json
.venv/bin/python connection_research/language_benchmark.py --out connection_research/trained_results/language_wide.json --seeds 44 --width 512 --heads 8 --groups 16 --tile-size 128 --methods dense_wide dense_narrow routed anchor_budgeted
.venv/bin/python connection_research/time_trained.py --suite vision --run connection_research/trained_results/vision --out connection_research/trained_results/vision_timing.json
.venv/bin/python connection_research/time_trained.py --suite language --run connection_research/trained_results/language.json --out connection_research/trained_results/language_timing.json
.venv/bin/python connection_research/time_trained.py --suite language --run connection_research/trained_results/language_wide.json --out connection_research/trained_results/language_wide_timing.json
.venv/bin/python connection_research/summarize_trained.py
~~~

[Per-seed joined results](trained_results/per_seed.csv) · [Grouped summary](trained_results/summary.csv) · [Vision validation and test records](trained_results/vision/vision_results.json) · [Text validation and test records](trained_results/language.json) · [Wider text records](trained_results/language_wide.json)

The record files include relative checkpoint paths, exact parameter counts, and seed-level training and quality data. The timing JSON files in the original experiment workspace contain raw per-call measurements, weight-traffic estimates, and checkpoint agreement checks.
