
## Contextual neural scaling

| Work | Focus | Files |
| --- | --- | --- |
| A Simple Contextual Correction to Neural Scaling | Defines a contextual correction to an affine layer and proposes a test of when it helps. | [PDF](papers/a-simple-contextual-correction-to-neural-scaling/a-simple-contextual-correction-to-neural-scaling.pdf) · [LaTeX](papers/a-simple-contextual-correction-to-neural-scaling/source) · [Edition note](papers/a-simple-contextual-correction-to-neural-scaling/README.md) |
| Contextual neural scaling benchmark | Tests the proposed correction against affine, context, product, and gated baselines on six synthetic tasks. | [Report](reports/contextual-neural-scaling-benchmark/contextual-neural-scaling-benchmark.md) |

## Neural activation functions

| Work | Focus | Files |
| --- | --- | --- |
| Poker Hands as Neural Activation Functions | Characterizes the curves obtainable from ordered poker scores and tests their sensitivity to normalization on digits and Wine. | [PDF](papers/poker-hands-as-neural-activation-functions/poker-hands-as-neural-activation-functions.pdf) · [Source and reproducibility](papers/poker-hands-as-neural-activation-functions/README.md) · [Python](papers/poker-hands-as-neural-activation-functions/activation.py) |

## Group skipping and feed-forward routing

| Work | Focus | Files |
| --- | --- | --- |
| Exact Group Skipping in ReGLU with Shared Convex Gates | Uses shared gate scores to identify groups whose contribution is exactly zero. Measures the effect on accuracy and CPU latency. | [PDF](papers/exact-group-skipping-in-reglu-with-shared-convex-gates/exact-group-skipping-in-reglu-with-shared-convex-gates.pdf) · [LaTeX](papers/exact-group-skipping-in-reglu-with-shared-convex-gates/source) |
| Benchmark of trainable shared-anchor ReGLU | Benchmarks learned gates on Fashion-MNIST and Tiny Shakespeare. Includes the original proposal and controlled-occupancy measurements. | [Report](reports/benchmark-of-trainable-shared-anchor-reglu/benchmark-of-trainable-shared-anchor-reglu.md) · [Original proposal](reports/benchmark-of-trainable-shared-anchor-reglu/exact-group-skipping-with-shared-relu-gates.md) |
| Does exact group skipping win at equal budgets? | Compares tuned dense models at matched quality, latency, and arithmetic budgets, with follow-up GPU and pretrained-model tests. | [Report](reports/does-exact-group-skipping-win-at-equal-budgets/does-exact-group-skipping-win-at-equal-budgets.md) |
| Capped Feed-Forward Routing with Causal Compute Budgets | Converts four OPT-350M feed-forward layers using capped activations and a budget enforced at every sequence prefix. | [PDF](papers/capped-feed-forward-routing-with-causal-compute-budgets/capped-feed-forward-routing-with-causal-compute-budgets.pdf) · [LaTeX](papers/capped-feed-forward-routing-with-causal-compute-budgets/source) · [Experiment report](papers/capped-feed-forward-routing-with-causal-compute-budgets/notes/a-stronger-conversion-of-pretrained-feed-forward-layers.md) |
| Quality and Latency of Capped Feed-Forward Routing in OPT-350M | Extends the comparison to 12 OPT-350M layers and measures whole-model cached decoding. | [PDF](papers/quality-and-latency-of-capped-feed-forward-routing-in-opt-350m/quality-and-latency-of-capped-feed-forward-routing-in-opt-350m.pdf) · [LaTeX](papers/quality-and-latency-of-capped-feed-forward-routing-in-opt-350m/source) · [Experiment report](papers/quality-and-latency-of-capped-feed-forward-routing-in-opt-350m/notes/capped-routing-across-12-pretrained-opt-ffns.md) |
| Adaptive Tile Allocation and Signed Clipping in Qwen2.5 | Tests how much of the quality difference comes from allocating compute across tokens and how much comes from clipping activations. | [PDF](papers/adaptive-tile-allocation-and-signed-clipping-in-qwen2.5/adaptive-tile-allocation-and-signed-clipping-in-qwen2.5.pdf) · [LaTeX](papers/adaptive-tile-allocation-and-signed-clipping-in-qwen2.5/source) · [Experiment report](papers/adaptive-tile-allocation-and-signed-clipping-in-qwen2.5/notes/prospective-swiglu-follow-up.md) |

## Verified inference

| Work | Focus | Files |
| --- | --- | --- |
| Elastic Verified Inference on Qwen2.5-0.5B: A Cost-Frontier Study of Sparse SwiGLU Drafts | Measures whether sparse drafts can accelerate exact speculative generation on CPU. | [PDF](papers/elastic-verified-inference-on-qwen2.5-0.5b-a-cost-frontier-study-of-sparse-swiglu-drafts/elastic-verified-inference-on-qwen2.5-0.5b-a-cost-frontier-study-of-sparse-swiglu-drafts.pdf) · [LaTeX](papers/elastic-verified-inference-on-qwen2.5-0.5b-a-cost-frontier-study-of-sparse-swiglu-drafts/source) · [Related work](papers/elastic-verified-inference-on-qwen2.5-0.5b-a-cost-frontier-study-of-sparse-swiglu-drafts/notes/elastic-verified-inference-related-work-and-baseline-scope.md) |
| Elastic Verified Inference: Systems and Reproducibility Report | Documents the verifier, cache handling, compute accounting, and experiments behind the sparse-draft study. | [PDF](reports/elastic-verified-inference-systems-and-reproducibility-report/elastic-verified-inference-systems-and-reproducibility-report.pdf) · [LaTeX](reports/elastic-verified-inference-systems-and-reproducibility-report/source) |

## Machine learning for integer factorization

| Work | Focus | Files |
| --- | --- | --- |
| Can a Neural Classifier Make Factoring Faster? Divisor Ranking, Search Budgets and Sieve Filters | Tests neural classifiers for divisor ranking, search-budget selection, and quadratic-sieve filtering against arithmetic baselines. | [PDF](papers/can-a-neural-classifier-make-factoring-faster-divisor-ranking-search-budgets-and-sieve-filters/can-a-neural-classifier-make-factoring-faster-divisor-ranking-search-budgets-and-sieve-filters.pdf) |

## Communication in split inference

| Work | Focus | Files |
| --- | --- | --- |
| When Rounding Adds a Communication Dimension | Shows how sum-preserving rounding lets an affine decoder reconstruct all ten class scores from nine transmitted values in the tested digits classifiers. | [PDF](papers/when-rounding-adds-a-communication-dimension/when-rounding-adds-a-communication-dimension.pdf) |

## Skeletal biology

| Work | Focus | Files |
| --- | --- | --- |
| Can adult articular cartilage support longitudinal bone growth after epiphyseal fusion? | Hypothesis preprint modeling why cartilage thickness alone cannot establish adult bone lengthening. | [PDF](papers/adult-articular-cartilage-and-longitudinal-bone-growth/adult-articular-cartilage-and-longitudinal-bone-growth.pdf) · [Study note](papers/adult-articular-cartilage-and-longitudinal-bone-growth/README.md) · [Code](papers/adult-articular-cartilage-and-longitudinal-bone-growth/source/figures.py) |

To rebuild a typeset paper, run `latexmk -pdf main.tex` inside its `source` folder. For the systems report, run `latexmk -pdf systems.tex`.
