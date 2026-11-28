# Prospective SwiGLU follow-up

Companion experiment report for [the paper](../adaptive-tile-allocation-and-signed-clipping-in-qwen2.5.pdf). Relative filenames refer to artifacts in the original experiment workspace.

## Three independent conversions on Qwen2.5-0.5B

The cap misses the joint teacher-quality and control-quality target. The shared-weight intervention points to adaptive allocation as the source of the measurable WikiText-2 improvement. The signed cap adds no clear quality benefit when that allocation rule is already in use.

The experiment replaces 12 of 24 SwiGLU FFNs in the pinned Qwen2.5-0.5B with independently sampled calibration windows and group initializations at seeds 883, 1097, and 1619. Two widths, the quality margins, the data split, and the timing workloads were fixed before scoring. All three seeds froze their selections before any test loss was evaluated. Each holdout uses 48 contexts and 6,144 token targets. WikiText-2 and Shakespeare contributed distinct validation and test data. Protocol (`protocol.json`) · Method and reproduction (`README.md`) · [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115)

| Method | WikiText-2 test perplexity | Tiny Shakespeare test perplexity |
| --- | ---: | ---: |
| Original teacher | 30.471 | 68.510 |
| Capped routing | 32.138 | 70.440 |
| Fixed top-k | 32.455 | 70.880 |
| Pruned and refit SwiGLU | 32.207 | 69.905 |
| Packed SwiGLU/affine hybrid | 32.556 | 70.053 |

Values are exponentiated mean NLL across seed-context pairs. All selected or closest candidates use width 4,480 of 4,864. The cap clears the two-corpus validation target on two seeds, top-k on one, and the packed controls on none in the two-width grid. The closest controls are useful comparisons at similar arithmetic, with their validation misses retained in the records. At the selected width, cap MACs summed over target FFNs average about 143.7M per token on WikiText-2 and 142.8M on Shakespeare, compared with a routed ceiling of 144.7M and 144.5M for the packed controls. The teacher uses 156.9M for the same layers.

Relative to the teacher, the cap is **5.47% higher** on WikiText-2 and **2.82% higher** on Shakespeare. The one-sided 95% upper bounds are **6.34%** and **3.44%**. Against fixed top-k, it is 0.98% lower on WikiText-2 and 0.62% lower on Shakespeare by point estimate, meeting the 1% noninferiority tolerance on both. The Shakespeare comparisons with refit SwiGLU and the hybrid miss that 1% bound. Their upper bounds are 1.48% and 1.32%, respectively. The paired bootstrap resamples conversion seeds and shared test contexts. These estimates cover only three conversions of one pretrained checkpoint. Paired estimates and per-seed perplexities (`run/summary.json`)

## What the mathematical cap contributes

The intervention holds teacher weights, grouping, scorer weights, gain, and threshold fixed and toggles the allocation and clipping operations. The threshold was calibrated for the capped allocator. The intervention measures its effect at that operating point. The full-model effect includes any downstream routing changes caused by altered hidden states.

| Intervention | WikiText-2 PPL change | Shakespeare PPL change | WikiText-2 paired NLL 95% interval | Shakespeare interval |
| --- | ---: | ---: | ---: | ---: |
| Adaptive allocation, no clip, versus fixed top-k | −1.33% | +0.15% | [−0.02039, −0.00634] | [−0.00581, +0.00890] |
| Add clip to adaptive allocation | +0.02% | +0.10% | [−0.00239, +0.00293] | [−0.00146, +0.00334] |
| Add clip to fixed top-k | +0.98% | +2.02% | [+0.00446, +0.01492] | [+0.01473, +0.02570] |

The adaptive allocator improves WikiText-2 without clipping, with little observed effect on Shakespeare. Clipping already selected groups under fixed top-k worsens perplexity on both corpora. The full deployment runs also refit each router's output columns. The shared-weight intervention excludes those refits. Per-seed shared-weight evidence (`run/summary.json`)

## Native full-model decode on Apple M5 CPU

Two separate processes measure two independent conversions in FP32, with distinct randomized model and case orders. For each model and prefix length, 40 four-step replays yield 160 measurements across eight cases and five rounds. Timers include vocab projection, cache writes, tile dispatch, and online credit updates. The timed cases are separate from the quality holdout. All 640 native/reference next-token argmax checks agree, and all 1,536 online layer-credit checks agree. The largest absolute logit error is \(1.77\times10^{-4}\).

| Seed, prefix | Teacher | Capped | Fixed top-k | Refit dense | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 883, 64 | 40.03 / 81.88 | 38.83 / 84.59 | 38.65 / 62.80 | 38.57 / 73.54 | 39.10 / 59.25 |
| 883, 256 | 44.57 / 149.78 | 44.06 / 135.81 | 43.93 / 85.85 | 43.85 / 100.44 | 44.52 / 112.70 |
| 1097, 64 | 41.24 / 106.82 | 41.16 / 85.39 | 40.93 / 94.88 | 40.58 / 98.04 | 40.27 / 99.44 |
| 1097, 256 | 44.57 / 272.60 | 45.25 / 202.28 | 44.49 / 339.46 | 44.75 / 218.69 | 43.94 / 221.14 |

Cells are median / p95 milliseconds per full-model step. Capped median latency is 0.29–1.70% higher than fixed top-k and 0.47–1.43% higher than refit dense. All paired intervals for those comparisons include a tie. Against the hybrid, the median is 0.68–1.04% lower in seed 883 and 2.22–2.98% higher in seed 1097. The cap misses the 3% speed criterion. The tail is variable on this host. Each seed has its own process, so this design does not separate seed variation from session variation. Seed 883 raw CPU results (`run/0.5b/seed_883/native_latency.json`) · Seed 1097 (`run/0.5b/seed_1097/native_latency.json`)

## Exploratory Metal whole-model decode

The Metal runner compiles on-device SwiGLU dispatch, compares the two routed methods through a common kernel, and uses packed stock MPS projections for the teacher, dense, and hybrid paths. Credit remains on the GPU through the timed step. Timing synchronizes after each token. The same seed-883 checkpoint and timing cases use the same FP32 precision as the CPU replay. All 320 native/reference argmax checks and 768 layer-credit checks agree. The largest absolute logit error is \(1.44\times10^{-4}\).

| Prefix | Teacher | Capped | Fixed top-k | Refit dense | Hybrid |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 42.20 / 98.04 | 43.29 / 100.82 | 40.07 / 144.65 | 42.99 / 133.68 | 42.94 / 180.02 |
| 256 | 39.89 / 62.46 | 40.27 / 58.68 | 40.45 / 60.64 | 38.94 / 61.22 | 38.96 / 61.60 |

Cells are median / p95 milliseconds. Capped median latency is 8.05% higher than top-k at the shorter prefix. At the longer prefix, it is 0.45% lower than top-k with an interval spanning a tie. Its median is higher than the packed controls at both lengths. This is an exploratory measurement on the GPU within the same M5 system. Raw Metal results (`run/0.5b/seed_883/metal_latency.json`)

## Single-seed size check on Qwen2.5-1.5B

The larger run converts 14 of 28 FFNs at seed 883. Its quality scoring is FP16 on MPS to fit unified memory. All four families miss the validation margin at both tested widths, 7,552 and 8,320, and use the wider candidate for diagnosis. The wider cap is 5.34% above teacher perplexity on WikiText-2 validation and 3.70% above it on Shakespeare validation.

| Method | WikiText-2 test perplexity | Tiny Shakespeare test perplexity |
| --- | ---: | ---: |
| Original teacher | 21.985 | 37.245 |
| Capped routing | 23.362 | 39.192 |
| Fixed top-k | 23.407 | 39.142 |
| Pruned and refit SwiGLU | 23.480 | 38.439 |
| Packed SwiGLU/affine hybrid | 23.656 | 38.437 |

The capped candidate is 6.27% and 5.23% above the teacher on the two holdouts. The cap and top-k have similar observed perplexities. The packed controls have lower observed Shakespeare perplexity. This size check uses the same model family and one conversion seed. Larger-model data and checkpoint records (`run/1.5b/seed_883/results.json`)

In the shared-weight 1.5B intervention, adding clipping to adaptive allocation raises WikiText-2 perplexity by 0.41% (paired context NLL interval [+0.00113, +0.00753]) and Shakespeare perplexity by 0.04% (interval [−0.00228, +0.00290]). Adding clipping to fixed top-k raises perplexity by 1.30% and 1.18%, with both paired intervals above zero. Adaptive allocation without clipping gives a 0.55% lower WikiText-2 point estimate than fixed top-k, with an interval that includes a tie. The 1.33% WikiText-2 gain seen across the three smaller conversions is therefore unconfirmed at the larger size. Single-seed paired evidence (`run/summary.json`)

At a fixed input and credit state, the two adaptive variants dispatch the same tiles. Exact skipping survives removal of the cap. The signed cap changes retained features and has no consistent quality gain in these experiments.

### Larger-model CPU latency diagnostic

A separate FP32 Accelerate run compares the selected capped and fixed top-k checkpoints. The first attempt stalled under memory pressure after parity, before a complete timing round. The completed replay verifies and shares 2.26 GB of identical read-only weights between the candidates. Cache, credit, and output buffers remain separate. It passes all 128 next-token argmax checks and 896 layer-credit checks. The maximum absolute logit discrepancy is \(6.48\times 10^{-4}\).

| Prefix | Capped p50 / p95, ms | Fixed top-k p50 / p95, ms | Paired median ratio, 95% interval |
| --- | ---: | ---: | ---: |
| 64 | 125.87 / 1,988.62 | 142.84 / 2,193.83 | 0.881 [0.763, 1.011] |
| 256 | 114.54 / 1,572.52 | 121.58 / 839.76 | 0.942 [0.853, 1.083] |

Both ratio intervals span a tie, and tail latencies are highly variable. The timing precision differs from the FP16 quality replay. This is a single-seed diagnostic on the same 16 GB M5 used for the smaller model. Raw larger-model timing (`run/1.5b/seed_883/native_pair.json`)

## Decision

The primary experiment fails the prospectively fixed quality and latency criteria. The signed cap has no consistent quality benefit in the shared-weight experiments. The evidence for adaptive allocation is strongest on WikiText-2 at 0.5B and remains inconclusive in the single 1.5B conversion. Both inference backends run on the same physical host, and the quality tests measure next-token perplexity on two public corpora.
