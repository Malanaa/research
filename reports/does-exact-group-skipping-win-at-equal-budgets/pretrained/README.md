# Pretrained OPT-350M conversion feasibility test

This controlled pilot converts decoder layers 5, 11, 17, and 23 (zero-indexed) of the published [OPT-350M ReLU checkpoint](https://huggingface.co/facebook/opt-350m). The checkpoint has 331,196,416 actual learned parameters. It uses a ReLU feed-forward block with input and output matrices, so the conversion applies the convex gate certificate to the output projection of **ordinary ReLU**, rather than implying that the original model used ReGLU or that a smooth SwiGLU gate can be skipped directly.

For each selected layer, the untouched teacher supplies its input and FFN output on the WikiText-2 training and validation splits. The anchored student balanced-clusters the teacher's gate response vectors, uses 16 teacher rows as initial anchors per 128-row tile, and initializes its output matrix from the corresponding teacher columns. Non-anchor gate rows are convex combinations of the shared affine scores. We distill by minimizing feed-forward output error, select each layer's best checkpoint using validation distillation error only, and choose each threshold with the validation gate distribution. The deployment check tracks actual activity after replacing all four layers together.

The smaller dense control keeps the highest-scoring teacher units based on calibration mean squared ReLU activation multiplied by squared output-column norm. It then receives the **same** teacher inputs and targets, optimizer settings, update count, and validation checkpoint selection as the anchor. Its width is set per layer by rounding the anchor's measured validation active MAC count to the nearest dense unit. Decoder components other than the four feed-forward blocks remain frozen. The test is end-to-end autoregressive next-token scoring on identical 128-token contexts for all three models. All splits are official WikiText-2 splits with pinned data hashes. Within each split, contexts take the leading tokens of uniformly spaced, disjoint byte spans. A 10,000-resample paired context bootstrap describes held-out sampling uncertainty.

A PyTorch skip-first reference checks that dropping certified inactive groups reproduces the **converted model** within FP32 tolerance. The scored artifact uses ordinary PyTorch evaluation of the converted model. Reported MACs refer to the four replaced FFNs and exclude biases, dispatch, attention, the output head, and memory traffic. The JSON's raw wall times include prefill and cross-entropy and are **not** controlled inference latency measurements. This pilot does not evaluate instruction following, reasoning, a billion-parameter model, or quantized/GPU conversion. Data splits and code do not constitute independent reproduction.

## Measured result

| Method | Test NLL (nat/token) | Test perplexity | Leading MACs in 4 replaced FFNs/token |
| --- | ---: | ---: | ---: |
| Unchanged OPT-350M teacher | 3.95027 | 51.949 | 33,554,432 |
| Pruned and distilled dense | 4.14929 | 63.389 | 6,299,648 |
| Convex anchor conversion | 4.24980 | 70.092 | 6,291,884 |

Lower is better for both NLL and perplexity. Across the 48 disjoint test contexts (6,144 native tokenizer targets), the anchor was worse by 0.10052 nat/token at within 0.13% of the dense MAC budget. The 95% paired context-bootstrap interval was [0.08481, 0.11627]. It describes context sampling for one conversion seed, rather than training variation. Mean test occupancy was 7.77-7.95 of 32 groups. The p95 was 12-14 groups. The float32 skip-first versus full anchor check on validation hidden states had maximum absolute error 8.35e-7 across the four layers. The fresh-process replay recovered identical test NLLs for all three saved models.

Timings during training are diagnostic. Execution used Apple M5 CPU, two PyTorch threads, one interop thread, float32, macOS 26.6, and Transformers 5.24.0. The data subsets and context length define a pilot perplexity measurement and should not be compared directly with published full-corpus numbers.

## Conversion and replay

The driver retrieves and verifies the exact checkpoint/tokenizer revision and uses the existing pinned WikiText-2 loader. It records model and result checksums, split/window fingerprints, checkpoints, per-context scores, and layer-level fit traces. The verification command reloads the recorded student layers and repeats the test eval in a fresh process on the same machine. It does not retrain or download weights that are already cached.

- Raw conversion results `opt350m_conversion.json`
- Saved anchor and dense FFN states `opt350m_conversion.pt`
- [Fresh-process checkpoint replay](opt350m_replay.json)
- [OPT publication](https://arxiv.org/abs/2205.01068)
