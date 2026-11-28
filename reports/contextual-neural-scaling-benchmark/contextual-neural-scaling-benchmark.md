# Contextual neural scaling benchmark
Executed November 20, 2026. Proposal: Syed Abdullah Imam. Treat the rational feature as an untested inductive bias; this study does not establish novelty.

The proposal offers a narrow benefit on contextual attenuation (f6), but it does not provide a general accuracy advantage over equally sized models receiving the same context. On IID data it loses clearly to the conventional context MLP on f2-f5, while f1 is a practical tie. Its gains over models receiving only a on f2 and f3 do not survive equal context access. The direct layer and neural experiments reach distinct conclusions and are reported separately.

All requested runs completed at the specified 600-update ceiling: 438 fit records (108 validation-only pilot candidates, 150 direct fits, 180 neural fits), 330 saved final checkpoints, five final seeds, and zero failures. Experiment wall time was 51.6 seconds after setup, excluding tests and reporting. The smoke projection supported the full budget; no task, seed, baseline, regime or update-budget deviation was needed.

## Protocol and checks

d=8; deterministic clean targets f1-f6 exactly as specified. Training/validation/test counts are 4096/1024/4096. Each shifted regime has its own independent 4096 examples and targets are recomputed after transformation. Inputs remain raw. Each target uses its own training mean and population standard deviation; the same constants apply to validation, shifts and diagnostics. All methods reuse identical float64-generated examples; neural inputs and training targets are cast to float32. Final scoring compares float32 predictions to the original float64 normalized labels.

Direct regression uses float64 centered augmented least squares (SVD gelsd), with an unpenalized intercept and validation choice from lambda={0, 1e-4, 1e-2}. The augmentation is sqrt(n*lambda)*I, matching mean squared error plus lambda times squared coefficient norm. Exact-fit assertions passed for affine/f1, context/f2-f3 and product/f4 in every seed. Additional unit tests verify the ridge objective independently.

Neural fits use 40 hidden SiLU units and a scalar output. Every contextual branch starts with G=0 and identical W, bias and head; the 40-unit affine anchor shares that initial function. Adam uses zero weight decay, default betas (0.9,0.999) and epsilon 1e-8, batch size 256, validation every 50 updates, patience four, and best-validation restoration. The 72-unit affine anchor has 721 parameters, equal to each contextual model; the 40-unit anchor has 401. Learning rates {0.0003,0.001,0.003} were selected separately by method and task on seed 999 before final neural fits, then frozen. Pilot data never enter final fits.

19 tests cover affine output and gradient recovery, exact parameter counts, arbitrary leading dimensions, optional bias, two-projection/concatenated/explicit-sum equivalence, positive-epsilon gradcheck near zero, float32/float64 finite values and gradients through magnitude 10,000, scaling identities, context disabling, initialization fairness, reproducibility, training-only normalization, stable ridge fitting and best-checkpoint restoration. An independent artifact audit reloaded all final checkpoints and reproduced every main and diagnostic MSE.

## Direct layer accuracy

Mean +/- sample SD of IID MSE in training-normalized target units:

| Task | Affine | Context | Product | Gate | Proposed |
| --- | --- | --- | --- | --- | --- |
| f1: local linear | 2.69e-30 +/- 4.15e-30 | 3.03e-30 +/- 2.31e-30 | 5.81e-30 +/- 7.31e-30 | 2.7e-30 +/- 3.48e-30 | 1.55e-30 +/- 1.31e-30 |
| f2: context prediction | 1.02 +/- 0.0259 | 3.08e-30 +/- 2.21e-30 | 1.02 +/- 0.0253 | 1.02 +/- 0.0254 | 0.683 +/- 0.0218 |
| f3: additive | 0.499 +/- 0.0199 | 2.62e-30 +/- 1.65e-30 | 0.499 +/- 0.0199 | 0.499 +/- 0.0198 | 0.331 +/- 0.0125 |
| f4: multiplication | 1.03 +/- 0.0125 | 1.03 +/- 0.0131 | 4.16e-30 +/- 6.32e-30 | 0.0165 +/- 0.000583 | 1.03 +/- 0.0135 |
| f5: switching | 0.28 +/- 0.00693 | 0.28 +/- 0.0072 | 0.0196 +/- 0.000397 | 0.00605 +/- 0.000128 | 0.28 +/- 0.00722 |
| f6: attenuation | 0.135 +/- 0.00377 | 0.135 +/- 0.00379 | 0.135 +/- 0.00386 | 0.135 +/- 0.00385 | 0.106 +/- 0.00311 |

The proposal improves f6 modestly and captures part of the context signal in f2/f3. It cannot match the exact affine context representation on those tasks. Product and gate features dominate the proposal on multiplication and switching. Near-zero exact-fit errors are numerical residuals, not evidence of meaningful performance differences.

## Neural accuracy

Mean +/- sample SD of IID MSE in training-normalized target units:

| Task | Affine 40 | Affine 72 | Context | Product | Gate | Proposed |
| --- | --- | --- | --- | --- | --- | --- |
| f1: local linear | 0.000127 +/- 2.76e-05 | 7.51e-05 +/- 8.47e-06 | 0.000133 +/- 2.91e-05 | 0.000138 +/- 2.81e-05 | 0.000159 +/- 2.11e-05 | 0.00014 +/- 2.67e-05 |
| f2: context prediction | 1.02 +/- 0.026 | 1.02 +/- 0.0244 | 7.71e-05 +/- 1.09e-05 | 0.67 +/- 0.021 | 0.703 +/- 0.0182 | 0.69 +/- 0.0228 |
| f3: additive | 0.502 +/- 0.0204 | 0.503 +/- 0.021 | 0.000101 +/- 2.09e-05 | 0.328 +/- 0.0168 | 0.358 +/- 0.011 | 0.334 +/- 0.0134 |
| f4: multiplication | 1.03 +/- 0.00986 | 1.03 +/- 0.0102 | 0.0199 +/- 0.00106 | 0.000102 +/- 1.5e-05 | 0.0174 +/- 0.000722 | 0.406 +/- 0.0157 |
| f5: switching | 0.283 +/- 0.00678 | 0.283 +/- 0.00704 | 0.022 +/- 0.000418 | 0.0206 +/- 0.000459 | 0.00651 +/- 0.000186 | 0.0949 +/- 0.0029 |
| f6: attenuation | 0.137 +/- 0.0036 | 0.136 +/- 0.00372 | 0.139 +/- 0.0045 | 0.139 +/- 0.0042 | 0.137 +/- 0.00353 | 0.108 +/- 0.00331 |

![Neural IID errors](figures/neural_iid.png)

The proposal helps attenuation under this fixed optimization budget, yet its f6 normalized MSE remains about 0.108. On f4 it improves substantially over the a-only anchors, but both the conventional context MLP and product model perform much better. A weak baseline on a-only inputs would therefore give a misleading impression of the proposal. The attenuation advantage reverses under positive input correlation: the neural proposal is worse by 0.0688 normalized MSE (paired sample SD 0.0114), while it helps under negative correlation and the scale-4 shift. The conventional MLP is expressive enough for attenuation; this experiment does not establish that longer training or other widths would preserve the observed f6 ordering.

## Scale shifts, correlation shifts and paired uncertainty

The table gives paired differences (proposal minus conventional context baseline), mean +/- sample SD across matched seeds. Negative means favor the proposal. Each regime is separate; shifted labels are not assumed to scale linearly. The descriptive practical-tie threshold, fixed before the full run, is |mean difference| <= 0.01 normalized MSE. Five seeds support preliminary comparisons, not definitive significance claims.

### Direct paired differences

| Task | iid | scale025 | scale4 | corr_pos | corr_neg |
| --- | --- | --- | --- | --- | --- |
| f1 | -1.47e-30 +/- 2.02e-30 (tie) | -8.73e-32 +/- 1.28e-31 (tie) | -2.24e-29 +/- 3.3e-29 (tie) | -1.55e-30 +/- 2.15e-30 (tie) | -1.01e-30 +/- 1.86e-30 (tie) |
| f2 | 0.683 +/- 0.0218 (loss) | 0.0426 +/- 0.00166 (loss) | 11 +/- 0.519 (loss) | 0.711 +/- 0.0356 (loss) | 0.151 +/- 0.0113 (loss) |
| f3 | 0.331 +/- 0.0125 (loss) | 0.021 +/- 0.00107 (loss) | 5.38 +/- 0.166 (loss) | 0.353 +/- 0.00871 (loss) | 0.075 +/- 0.0044 (loss) |
| f4 | 0.00149 +/- 0.00061 (tie) | 4.92e-05 +/- 9.19e-05 (tie) | 0.0943 +/- 0.108 (loss) | -0.000423 +/- 0.00106 (tie) | 0.00307 +/- 0.00489 (tie) |
| f5 | 0.00036 +/- 0.000235 (tie) | 2e-05 +/- 2.06e-05 (tie) | 0.00477 +/- 0.00973 (tie) | 0.000131 +/- 0.000184 (tie) | 0.000657 +/- 0.00104 (tie) |
| f6 | -0.0288 +/- 0.000815 (win) | 0.000735 +/- 0.000321 (tie) | -0.368 +/- 0.109 (win) | 0.0615 +/- 0.00995 (loss) | -0.13 +/- 0.00697 (win) |

### Neural paired differences

| Task | iid | scale025 | scale4 | corr_pos | corr_neg |
| --- | --- | --- | --- | --- | --- |
| f1 | 6.16e-06 +/- 8.33e-06 (tie) | -3.63e-06 +/- 1.81e-06 (tie) | -0.0047 +/- 0.00231 (tie) | 1.85e-05 +/- 1.87e-05 (tie) | 2.3e-05 +/- 6.92e-06 (tie) |
| f2 | 0.69 +/- 0.0228 (loss) | 0.0441 +/- 0.00232 (loss) | 11.4 +/- 0.658 (loss) | 0.709 +/- 0.0322 (loss) | 0.163 +/- 0.00745 (loss) |
| f3 | 0.334 +/- 0.0134 (loss) | 0.0211 +/- 0.000891 (loss) | 5.52 +/- 0.183 (loss) | 0.354 +/- 0.0117 (loss) | 0.0791 +/- 0.00412 (loss) |
| f4 | 0.387 +/- 0.0162 (loss) | 0.00338 +/- 0.00425 (tie) | 40.3 +/- 2.38 (loss) | 1.15 +/- 0.048 (loss) | 0.0671 +/- 0.00597 (loss) |
| f5 | 0.0728 +/- 0.00312 (loss) | 0.00109 +/- 0.000263 (tie) | 1.16 +/- 0.164 (loss) | 0.123 +/- 0.00335 (loss) | 0.0279 +/- 0.00248 (loss) |
| f6 | -0.0307 +/- 0.00258 (win) | 0.000572 +/- 0.000506 (tie) | -0.414 +/- 0.23 (win) | 0.0688 +/- 0.0114 (loss) | -0.136 +/- 0.00912 (win) |

![Paired error across regimes](figures/paired_error.png)

Wins/ties/losses below compare the proposal with each alternative. Each cell counts six tasks separately within one regime, using the predefined practical threshold; these are descriptive counts, not independent statistical trials. Complete task-level outcomes are in [the task-level comparison table](supplement/comparisons.csv).

### Direct wins/ties/losses

| Comparator | iid | scale025 | scale4 | corr_pos | corr_neg |
| --- | --- | --- | --- | --- | --- |
| affine | 3/3/0 | 2/4/0 | 3/1/2 | 2/3/1 | 3/3/0 |
| context | 1/3/2 | 0/4/2 | 1/2/3 | 0/3/3 | 1/3/2 |
| product | 3/1/2 | 2/4/0 | 4/1/1 | 2/1/3 | 3/1/2 |
| gate | 3/1/2 | 2/4/0 | 3/1/2 | 2/1/3 | 3/1/2 |

### Neural wins/ties/losses

| Comparator | iid | scale025 | scale4 | corr_pos | corr_neg |
| --- | --- | --- | --- | --- | --- |
| affine40 | 5/1/0 | 2/4/0 | 5/1/0 | 4/1/1 | 5/1/0 |
| affine72 | 5/1/0 | 2/4/0 | 5/0/1 | 4/1/1 | 5/1/0 |
| context | 1/1/4 | 0/4/2 | 1/1/4 | 0/1/5 | 1/1/4 |
| product | 1/2/3 | 1/5/0 | 5/0/1 | 0/1/5 | 3/1/2 |
| gate | 3/1/2 | 1/5/0 | 3/1/2 | 0/1/5 | 3/1/2 |

## Structural probe and context corruption

When a=0, D(0,c)=0 for every c. The proposed model therefore produces a constant regardless of context, in both direct and neural forms. Its prediction variance on the separate f2 probe is zero; an intercept cannot reconstruct a varying Gaussian context target. This is a structural failure, rather than an optimizer failure. The product and gate representations share this zero-input restriction.

| Stage | Probe proposed MSE | Probe context MSE | Corrupted IID proposed f2 MSE | Corrupted IID context f2 MSE |
| --- | --- | --- | --- | --- |
| direct | 1.01 +/- 0.015 | 1.55e-30 +/- 7.78e-31 | 1.36 +/- 0.0294 | 2.04 +/- 0.0636 |
| neural | 1.01 +/- 0.0164 | 4.95e-05 +/- 1.22e-05 | 1.37 +/- 0.0278 | 2.04 +/- 0.0634 |

Context corruption permutes c across IID examples with one shared permutation per seed while retaining original labels. It is a diagnostic, not an ordinary test regime. Every task and model is retained in the complete tables, separately from the five main regimes. Errors under corruption measure sensitivity and do not by themselves establish useful context use.

For fixed positive epsilon, the correct identity is D_eps(sa,sc)=s D_(eps/s^2)(a,c). Exact degree-one homogeneity fails with fixed epsilon. The ideal epsilon-zero extension is continuous but has no derivative at the origin: its values along the coordinate axes force a candidate derivative of zero, while D_0(t,2t)/t=-2/5. Identical context c=a disables the branch, and the tests confirm zero G gradient in that case. Nontrivial context gives nonzero G gradients at initialization.

There is also a useful symmetry explanation for the weak direct results on f4/f5. The proposed features are odd under simultaneous sign reversal (a,c)->(-a,-c), whereas a*c is even. Under centered independent Gaussian inputs, an affine predictor on these odd features cannot capture the population multiplication signal. Switching decomposes into a linear part plus an even interaction, which creates a similar restriction. A nonlinear hidden layer can escape this direct-layer parity limitation, but it still cannot recover information discarded at a=0.

## Measured cost

Hardware: Apple M5, 16 GiB unified RAM, macOS-26.6-arm64-arm-64bit-Mach-O. CPU execution used one PyTorch compute thread and one inter-op thread. Neural computation is float32; direct regression and its inference are float64. MPS was available but unused. CUDA was unavailable. Accelerator peak memory is unavailable, not zero.

Each latency includes feature construction and model evaluation in inference mode, with 30 warmup calls, seven repeated blocks of 50 calls, and perf_counter_ns timing. The stored measurement is the median per-call latency of those blocks. The table then reports the mean +/- sample SD of these medians across 30 final fits (six tasks times five seeds). CPU operations complete synchronously. Dtype conversion is outside timed inference. Parameter count is reported independently of timing.

### Direct cost

| Method | Parameters | Fit seconds | Batch 1 us | Batch 256 us | Peak sampled RSS MiB |
| --- | --- | --- | --- | --- | --- |
| affine | 9 | 0.0017 +/- 0.0002 | 1.43 +/- 0.36 | 3.14 +/- 0.03 | 284.3 +/- 30.4 |
| context | 17 | 0.0030 +/- 0.0002 | 2.33 +/- 0.04 | 6.18 +/- 0.13 | 284.4 +/- 30.6 |
| product | 17 | 0.0029 +/- 0.0001 | 3.02 +/- 0.06 | 7.66 +/- 0.17 | 284.4 +/- 30.6 |
| gate | 17 | 0.0031 +/- 0.0002 | 3.69 +/- 0.06 | 15.21 +/- 0.37 | 284.4 +/- 30.6 |
| proposed | 17 | 0.0031 +/- 0.0003 | 8.44 +/- 0.16 | 17.69 +/- 0.25 | 284.4 +/- 30.6 |

### Neural cost

| Method | Parameters | Fit seconds | Batch 1 us | Batch 256 us | Peak sampled RSS MiB |
| --- | --- | --- | --- | --- | --- |
| affine40 | 401 | 0.1132 +/- 0.0285 | 8.81 +/- 0.93 | 30.34 +/- 3.25 | 284.4 +/- 30.6 |
| affine72 | 721 | 0.1408 +/- 0.0406 | 8.73 +/- 0.11 | 42.72 +/- 2.18 | 284.5 +/- 30.6 |
| context | 721 | 0.1619 +/- 0.0232 | 12.80 +/- 1.50 | 40.57 +/- 4.53 | 284.5 +/- 30.6 |
| product | 721 | 0.1616 +/- 0.0263 | 13.86 +/- 2.04 | 41.65 +/- 3.60 | 284.5 +/- 30.6 |
| gate | 721 | 0.1744 +/- 0.0391 | 14.04 +/- 0.16 | 43.38 +/- 0.49 | 282.8 +/- 29.9 |
| proposed | 721 | 0.1565 +/- 0.0438 | 20.88 +/- 3.48 | 54.53 +/- 7.56 | 277.4 +/- 40.1 |

![Inference latency](figures/latency.png)

Neural inference for the proposal takes about 1.63 times the context baseline latency at batch 1 and 1.34 times at batch 256 on this machine. Its mean fit time is slightly lower because it stops earlier on some tasks; that does not establish lower cost per update. Memory measurements do not resolve a reliable model-specific advantage. Fit time includes validation and checkpoint selection, and excludes test evaluation, latency measurements and disk saving. Direct fit time covers all three ridge candidates and validation. Process RSS is sampled every 10 ms during each fit plus endpoints. It includes Python, libraries, data and allocator caches; it is an observed sampled peak rather than an exact isolated model-memory requirement. Fit order and allocator reuse confound small memory differences. Tiny-network CPU latency is sensitive to Python overhead, background activity and thermal conditions. These measurements do not predict GPU or large-model throughput.

## Evidence and reproduction

This reading edition includes the figures, numerical tables, task definitions and run metadata from the benchmark. The original experiment also produced model checkpoints and per-fit histories.

All per-seed normalized and original-unit MSEs are in [metrics.csv](supplement/metrics.csv). [summary.csv](supplement/summary.csv) gives each task/method/regime mean and sample SD. The [complete error tables](supplement/complete-error-tables.md) present all methods and all regimes in both units, with probe and corruption in separate sections. [paired_differences.csv](supplement/paired_differences.csv) retains each matched seed; [paired_summary.csv](supplement/paired_summary.csv) gives paired means and sample SDs in both units. [fits.csv](supplement/fits.csv) records training duration, selected validation error, updates, target normalization, memory and seed. [pilot.csv](supplement/pilot.csv) and [selected_learning_rates.json](supplement/selected_learning_rates.json) retain tuning evidence. [latency.csv](supplement/latency.csv) retains all timing repeats.

For the six target functions and the procedure for generating individual examples, see the [task definitions](supplement/task-definitions.md). [config_full.json](supplement/config_full.json), [requirements-lock.txt](supplement/requirements-lock.txt), [environment.json](supplement/environment.json) and [data_manifest.json](supplement/data_manifest.json) record configuration, dependency versions, source hashes, hardware, thread settings and seed-to-example reproduction. No context generator, attention mechanism, paid resources, label noise, or test-informed tuning was used.

This is a small synthetic study at one dimension, one neural architecture family and one short training budget. It identifies a useful attenuation bias and clear failure cases; it does not demonstrate a general improvement in neural computation, a verified novelty claim, or any result about Transformers or language modeling.
