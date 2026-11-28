# A stronger conversion of pretrained feed-forward layers

Companion experiment report for [the paper](../capped-feed-forward-routing-with-causal-compute-budgets.pdf). Relative filenames refer to artifacts in the original experiment workspace.

The original convex gate failed against a width-reduced dense conversion of OPT-350M. The strongest change here was to keep each active neuron's own pretrained affine transformation. A cheap shared score caps the group's activations and gives a simple zero condition, so inactive groups need no expensive weight products. The conversion beats ordinary pruned dense FFNs at the same arithmetic budget on two corpora. The broader comparison is tighter because strong routing and hybrid controls also gain from keeping or reconstructing pretrained features.

## What changed

For a neuron with independent affine gate $z_i(x)=w_i^T x+b_i$ in group $g$, use

$$
h_i(x)=\min\bigl(\operatorname{ReLU}(z_i(x)),\operatorname{ReLU}(\gamma s_g(x))\bigr).
$$

When $s_g\leq 0$, the entire group is exactly zero and the expensive affine and output weights can be skipped. A fixed core of 384 high-importance neurons always runs. The other pretrained neurons are laid out in 64-unit tiles. The model calibrates its linear group scorer on training and validation data. The strict implementation limits each layer's cumulative work at every prefix to the fixed dense arithmetic budget times the prefix length. It selects only groups with positive scores, dropping the lowest scores when the credit is insufficient.

The best capped variant also fits the teacher's output residual from the already available core activations and folds the update into the core's output columns and bias. That correction adds zero inference MACs. The dense control receives the corresponding output refit using all of its retained units. The native path executes only the core and retained tiles. Its numerical equivalence is to the deliberately modified capped model.

Previously, analytical MoE restructuring has also used an always-active trunk with routed pretrained experts. Pruning reconstruction and model-preserving compression have used corrections folded into retained projections. The evaluated contribution here is the cap and exact causal budget combined with already-computed core features. These results do not establish priority for those individual techniques. [CMoE](https://arxiv.org/abs/2502.04416) · [LIAR](https://arxiv.org/abs/2407.13331) · [Model-preserving compression](https://arxiv.org/abs/2108.00065)

## Held-out quality and compute

All variants modify four FFNs of the same 331M-parameter OPT model. Each fit uses the same 24 calibration contexts, 16 validation contexts, and source checkpoint. WikiText-2 is the previously established 48-context test. The external-to-calibration Shakespeare check uses 32 fixed disjoint spans. Neither test supplies training data or threshold selection. Both use the pretrained model's BPE tokenizer. Perplexity is lower when better.

| Model | WikiText-2 PPL | Shakespeare PPL | FFN MACs, Wiki / Shakespeare |
| --- | ---: | ---: | ---: |
| Original pretrained model | 51.949 | 59.788 | 33.554M / 33.554M |
| Original convex gate | 70.092 | 85.892 | 6.292M / 6.235M |
| Pruned and distilled dense | 63.389 | 79.515 | 6.300M / 6.300M |
| Dense with output refit | 62.789 | 78.393 | 6.300M / 6.300M |
| Hard top-k, same grouped layout | 61.068 | 75.006 | 6.005M / 6.005M |
| Capped, prefix-budgeted | 60.749 | 76.935 | 6.095M / 6.145M |
| Capped + folded output correction | 60.683 | 75.661 | 6.098M / 6.145M |
| Packed affine + ReLU split | 61.224 | 75.262 | 6.300M / 6.300M |
| Wider refit dense, H=1,152 | 60.459 | 72.628 | 9.437M / 9.437M |

Compared with the same-budget, output-refit dense control, the best capped model reduces perplexity by **3.35% on WikiText-2** and **3.49% on Shakespeare** with slightly lower MACs. Its paired context mean NLL differences are **−0.0341** nats/token (95% bootstrap interval **[−0.0452, −0.0231]**) and **−0.0355** (**[−0.0549, −0.0161]**). These intervals use contexts at one conversion seed. The arithmetic comparison applies to the four modified FFNs and excludes attention, output vocabulary, and dispatch.

A wider dense model was selected by validation-only search over widths 832, 896, 1,024, and 1,152 plus the incumbent. The 1,152-wide finalist matched the capped model within 1% on held-out WikiText-2, with **60.46 versus 60.68** perplexity. Its FFN budget was **9.437M** versus **6.098M** used by the capped model, about **35% less arithmetic** for the cap in those four layers. The wider control scored **72.63 versus 75.66** on Shakespeare, so the 1% quality margin does not transfer there. The routing ablation also matters. Hard top-k on the identical pretrained layout used fewer MACs and scored **75.01** on Shakespeare. This rules out a general cap-specific win over simpler routing.

A separate residual-routing variant predicts omitted activation vectors from the trunk, folds their shared prediction into the existing readout, and applies exact residual corrections when a tile is used. It scored **61.72** versus **68.94** for the corresponding no-prediction trunk routing control at the same **6.296M** MACs. It also beat direct ridge-refit dense in the second corpus. Its full-selection diagnostic reconstructs the original FFN algebraically. This is further evidence for reconstructing teacher information before routing. It does not dominate the strongest capped and top-k variants. Routing records (`route_opt/results.json`) · Frozen shift replay (`route_opt/shift.json`)

## Native cached decoding

On the M5, each variant replayed eight held-out cached 128-token decode cases over five rounds. The benchmark uses the same native Accelerate path for the four replaced layers, with dense and hybrid controls using two packed products. It verifies each native cached output against full-context reference evaluation, then measures repeated steps with cache setup and reset excluded. All 64 argmax checks matched. The worst absolute logit difference was about 6.1e-5.

| Variant | Four replaced FFNs p50 | Whole model decode p50 / p95 |
| --- | ---: | ---: |
| Original pretrained model | 1929.4 μs | 28.32 / 53.46 ms |
| Dense with output refit | 406.4 μs | 26.07 / 32.89 ms |
| Affine + ReLU split | 398.8 μs | 26.02 / 37.30 ms |
| Hard top-k | 429.8 μs | 25.79 / 37.43 ms |
| Capped + folded output correction | 488.2 μs | 26.70 / 38.86 ms |
| Wider quality-matched dense | 549.0 μs | 26.30 / 33.44 ms |

The capped variant made the four FFNs about **11% faster** than the wider WikiText-quality-matched dense control. It did **not** make the whole model faster at that quality. The full cached median was **26.70 ms versus 26.30 ms** and its p95 was higher. At the equal-arithmetic dense control, the cap was also slower in this runtime. The packed hybrid uses the same arithmetic and had essentially the same p50 as dense, while improving test perplexity. The timing sample is a small same-host diagnostic. Raw timing and parity (`folded/latency.json`)

## Scope and reproducibility

The result shows that a conversion can beat an all-ReLU dense compression benchmark at this target-layer arithmetic budget. It covers a 331M-parameter model, one conversion seed, four changed layers, and two small next-token tests. The original teacher remained more accurate than the conversions. The capped paths retain the inactive weights in storage. The work has no external replication, larger-model capability tests, or NVIDIA latency measurements.

- Base capped conversion and strict prefix evaluation (`capped_gate/README.md`)
- Core-folded conversion, checkpoints, and raw paired results (`folded/results.json`)
- Stronger dense width search and selected control (`folded/quality_controls.json`)
- Hybrid linear and nonlinear split with stabilized regression (`residual_split/stabilized.json`)
- Exact recovery and residual routing (`route_opt/results.json`)
- Commands (`REPRODUCE.md`)
