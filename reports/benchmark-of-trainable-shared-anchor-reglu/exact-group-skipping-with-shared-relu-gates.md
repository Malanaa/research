# Exact group skipping with shared ReLU gates

[Budget-matched follow-up](../does-exact-group-skipping-win-at-equal-budgets/does-exact-group-skipping-win-at-equal-budgets.md) covers a stronger CPU frontier, Metal GPU, pretrained conversion, quantized weights, and an independent same-host replay.

[Exact Group Skipping in ReGLU with Shared Convex Gates](../../papers/exact-group-skipping-in-reglu-with-shared-convex-gates/exact-group-skipping-in-reglu-with-shared-convex-gates.pdf) reports the 66-fit study and trained batch scaling.

[Trained benchmark](benchmark-of-trainable-shared-anchor-reglu.md) describes the trained layer implementation, real-data results, and CPU timing. This note documents the proposal and initial controlled-occupancy probe.

**Research question.** Can we train the gate weights of a feed-forward layer so the CPU can prove that entire groups of neurons contribute zero before it reads their expensive weight matrices? Target batch-one inference, where each input would otherwise stream those weights from memory.

## Connection rule

Divide a ReGLU layer into contiguous groups of 128 hidden neurons. In group $g$, compute four learned affine scores $s_g=A_gx+b_g$. Form each neuron's gate preactivation as $q_{gi}=\sum_j p_{gij}s_{gj}$ with $p_{gij}\ge 0$ and $\sum_j p_{gij}=1$. Give four neurons the one-hot mixes. Train the remaining mixes with a row-wise softmax. Keep distinct value and output weights for every neuron.

Each preactivation is bounded above by $\max_j s_{gj}$. The one-hot rows attain that maximum, so this bound is exact. If all four scores are nonpositive, all 128 ReLUs output zero. The group contributes exactly zero in real arithmetic. The runtime can skip both its value projection $U_gx$ and its output projection $D_g[\operatorname{ReLU}(q_g)\odot U_gx]$. An active group uses the same weights as the full evaluator. The shortcut is exact for this constrained architecture. Its quality relative to a conventional network is a separate question.

With input/output width $d$, $G$ groups, $r$ shared scores per group, and $T$ neurons per group, the main batch-one matrix work is $dGr+2dkT$ multiply-accumulates when $k$ groups are active, plus the coefficient mixing, gate scan, dispatch, and accumulation. Full evaluation of the same weights costs $dGr+2dGT$ plus mixing. In the measured configuration (2,048 width, 64 groups, 128 neurons, four shared scores), four active groups give a 13× reduction in the leading matrix terms. The stored weights still exist and deployment must fit them in memory.

## What the literature already covers

- ReGLU is an established architecture. [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- Grouping neurons and predicting zeros with inexpensive representative computations is established. This proposal confines the gate weights to a learned convex hull so four evaluated gates give the exact zero-group decision without approximate per-neuron tests. [Mixture-of-Rookies](https://arxiv.org/abs/2202.04990)
- Exact early ReLU detection is established. ConvReLU++ uses reference-based upper bounds for convolution inputs. US11562235B2 bounds a dot product during evaluation. The proposal uses a maximum over shared learned gate directions before the independent value and output rows are loaded. [ConvReLU++](https://yuanchun-li.github.io/static/files/MobiSys23_ConvReLU%2B%2B.pdf), [US11562235B2](https://patents.google.com/patent/US11562235B2/en)
- Low-rank predictors for ReGLU and token-dependent tile skipping are established. Here the gate factorization is the gate itself and the mixture constraint supplies the exact test. [SVD Contextual Sparsity Predictors](https://arxiv.org/abs/2603.14110), [WIDE](https://arxiv.org/abs/2607.28418)

A targeted search of papers and patent publications did not locate this exact architecture plus execution rule. That search cannot establish that it has never been published. The convex combination inequality is elementary. Any defensible contribution would be the trained connection constraint, a kernel that exploits it, and measured benefits at matched quality.

## Measured on Apple M5

A single float32 feed-forward block, batch one. The baseline evaluates every group of the same constrained weights using bulk Accelerate BLAS calls. Synthetic inputs control how many groups are active and vary which groups are active.

| Active groups out of 64 | Full evaluation (μs) | Skip inactive groups (μs) | Speedup |
| ---: | ---: | ---: | ---: |
| 0 | 1,840 | 14.6 | 125.94× |
| 1 | 1,829 | 55.2 | 33.11× |
| 2 | 1,900 | 79.0 | 24.05× |
| 4 | 1,948 | 146.5 | 13.30× |
| 8 | 1,982 | 268.3 | 7.39× |
| 16 | 1,822 | 488.1 | 3.73× |
| 32 | 1,885 | 958.7 | 1.97× |
| 64 | 1,885 | 1,880.4 | 1.00× |

The largest relative L2 output error versus a float64 reference was 1.6e-06. The zero-group row is a limit case with no value or output products. All measured cases are in [anchor_m5.json](anchor_m5.json).

## Next test on a trained network

1. Fit the constrained gates and distill the outputs of pretrained ReGLU blocks on real text. Freeze a validation and held-out text split before training. Start with a few blocks to see whether the gate constraint limits accuracy, then replace enough blocks to measure model-level latency.
2. Train for balanced group use across the dataset and sparse use per example. Penalize a smooth proxy for the number of groups with a positive maximum; keep the original loss and distillation loss in the objective. Compare against the same architecture without the penalty to measure how much it affects occupancy and quality. Tune penalties only on validation data.
3. Compare with full evaluation of identical weights, smaller dense models, a matched top-k group router, and an optimized quantized dense baseline. Hold the hardware, dtype policy, and evaluation corpus fixed. Record perplexity, downstream quality, active-group counts, p50/p95 decode latency, batch throughput and bytes. A possible preregistered acceptance bar is within 2% relative held-out perplexity of the original, at least 5× for replaced blocks, and at least 1.5× whole-model batch-one decode versus the strongest matched-quality baseline.

The pilot uses intentionally controlled occupancy. The hard empirical question is whether a trained model can stay near that regime on unseen inputs while holding quality. At high group activity, breaking a dense matrix product into many small calls can cost more. Even a 10× block speedup gives about 2.7× end-to-end when those blocks account for 70% of runtime.

## Reproduction

The probes use the workspace virtual environment with PyTorch 2.15.0 and NumPy 2.5.5. The timing kernel uses Clang and Accelerate on macOS. On the recorded host the default macOS 27 SDK stub uses architecture tags unsupported by the installed linker, so explicitly select the available 26.5 SDK. On another Mac use an installed SDK compatible with its linker. Run these commands from the root of the original experiment workspace.

```sh
export SDKROOT="$(xcrun --sdk macosx26.5 --show-sdk-path)"
export VECLIB_MAXIMUM_THREADS=1
.venv/bin/python connection_research/anchor_probe.py --out connection_research/anchor_m5.json
.venv/bin/python connection_research/probe.py --native --out connection_research/probe_m5.json
.venv/bin/python connection_research/fashion.py --out connection_research/fashion_m5.json
```

`anchor_probe.py` varies exactly how many groups receive positive scores and randomizes the identities of active groups across inputs. It checks the anchor positivity certificate against all neuron gates, and compares both C implementations against independent float64 PyTorch outputs before timing. The times include calculating every anchor score and dispatching and evaluating the active groups. Each method gets 32 warmup calls and nine randomized timing blocks of 32 calls, on one M5 CPU thread with Accelerate limited to one thread. The stored arrays contain all timing repeats and errors.

## Alternative screened out

An initial approach tied both the gate and the value projection within each group and gave the neurons different ReLU thresholds. The group's weighted contribution became a linear function within each threshold interval. Storing its output-vector slope and intercept let one table lookup evaluate the entire group. This is exact in real arithmetic and reaches 9.6× versus the same model with shared projections and a dense output product for the largest batch-one CPU block. At batch 64 that same block was slower with the lookup. ReLU-to-spline conversions and networks with multiplicative splines already exist. [Spline Representation of ReLU Networks](https://arxiv.org/abs/2207.14609), [MultKAN](https://arxiv.org/abs/2408.10205), [LUT-NN](https://arxiv.org/abs/2302.03213)

On Fashion-MNIST the grouped 2,048-neuron classifier reached 85.47% mean accuracy and 27.10 μs batch-one median latency across three seeds. The 128-neuron dense classifier achieved 86.31% and 22.91 μs. The 2,048-neuron dense model achieved 85.99% and 326.93 μs. Both dense baselines matter: comparing only with the wide model would overstate the value of the lookup approach. The classifier used 20,000 sampled training images, 3,000 validation images, all 10,000 test images, and five epochs with shared optimizer settings. This was a quick screen with a single architecture and training budget. [Fashion-MNIST](https://arxiv.org/abs/1708.07747)
