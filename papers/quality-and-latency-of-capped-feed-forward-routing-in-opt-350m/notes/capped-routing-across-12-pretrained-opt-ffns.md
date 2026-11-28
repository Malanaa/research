# Capped routing across 12 pretrained OPT FFNs

Companion experiment report for [the paper](../quality-and-latency-of-capped-feed-forward-routing-in-opt-350m.pdf). Relative filenames refer to artifacts in the original experiment workspace.

Converting half of OPT-350M's FFNs produces a measurable quality advantage for capped routing at similar arithmetic. The wider capped checkpoint also runs 3.3–4.7% faster than the packed hybrid at similar held-out perplexity. The experiment falls short of the joint target. The cap exceeds the 5% teacher-quality margin on Shakespeare, and its latency advantage against same-width fixed top-k varies with prefix length.

## Protocol

The experiment converts 12 of the 24 FFNs in a pinned OPT-350M. All methods use 32 calibration and 16 validation contexts from WikiText-2 and the same update count. Fixed top-k starts with the same groups and teacher weights as the cap, uses the same scorer targets, and receives the same type of core output correction. The hybrid uses a validation-selected affine rank within a packed affine and ReLU FFN. The dense control uses a teacher-prior output fit and a validation-selected refit. Each family scans widths 2,048, 2,560, 3,072, and 3,584.

The primary rule picks the cheapest measured configuration within 5% of teacher validation perplexity for each method. Holdout tests score 8,192 WikiText-2 targets and 5,120 Tiny Shakespeare targets. Both use source spans disjoint from the prior benchmark. Quality uncertainty comes from paired context resampling at a single conversion seed. Protocol and reproduction (`README.md`)

## Validation-selected quality

| Model | Selected width | Validation PPL | WikiText-2 test PPL | Shakespeare test PPL | Target FFN MACs/token, Wiki / Shakespeare |
| --- | ---: | ---: | ---: | ---: | ---: |
| Teacher | 4,096 | 48.963 | 55.439 | 56.496 | 100.663M / 100.663M |
| Capped routing | 2,560 | 50.948 | 59.267 | 63.200 | 61.150M / 62.793M |
| Fixed top-k | 3,072 | 51.105 | 58.262 | 60.638 | 75.792M / 75.792M |
| Packed hybrid | 3,584 | 50.635 | 57.052 | 61.310 | 88.080M / 88.080M |
| Refit dense | 3,584 | 50.298 | 56.869 | 61.167 | 88.080M / 88.080M |

The cap's held-out perplexity is 6.91% higher than the teacher's on WikiText-2 and 11.87% higher on Shakespeare. Both gaps exceed the 5% target. The higher-width top-k, hybrid, and dense controls all score better on both tests. The cap uses fewer leading MACs in the 12 changed FFNs. Validation grid, checkpoints, and held-out losses (`run/results.json`)

## Same-width comparison

At width 2,560, capped routing has lower perplexity than fixed top-k and the hybrid on both tests, with slightly lower realized leading MACs. Fixed top-k and the cap have the same per-prefix arithmetic ceiling.

| Model, width 2,560 | WikiText-2 PPL | Shakespeare PPL | Target FFN MACs/token, Wiki / Shakespeare |
| --- | ---: | ---: | ---: |
| Capped routing | 59.267 | 63.200 | 61.150M / 62.793M |
| Fixed top-k | 60.379 | 64.579 | 63.209M / 63.209M |
| Packed hybrid | 63.993 | 75.905 | 62.915M / 62.915M |
| Refit dense | 63.700 | 75.506 | 62.915M / 62.915M |

Relative to fixed top-k, the cap has 1.84% and 2.13% lower perplexity. Paired cap-minus-top-k loss differences are −0.0186 nats/token on WikiText-2 (95% context bootstrap interval [−0.0276, −0.0095]) and −0.0216 on Shakespeare ([−0.0344, −0.0088]). The hybrid differences are −0.0767 ([−0.0913, −0.0617]) and −0.1832 ([−0.2119, −0.1557]). MAC figures exclude weight packing, selector operations, attention, and the vocabulary head. Same-width losses (`run/same_width.json`)

## Tighter validation selection

A follow-up sensitivity analysis uses a 4% validation margin and the saved candidates. It selects the cap at width 3,072 and top-k, hybrid, and dense at 3,584. The follow-up was added after observing the primary WikiText-2 quality miss.

| Model | Width | WikiText-2 PPL | Shakespeare PPL | Target FFN MACs/token, Wiki / Shakespeare |
| --- | ---: | ---: | ---: | ---: |
| Capped routing | 3,072 | 57.385 | 60.467 | 73.606M / 75.328M |
| Fixed top-k | 3,584 | 56.469 | 58.063 | 88.375M / 88.375M |
| Packed hybrid | 3,584 | 57.052 | 61.310 | 88.080M / 88.080M |
| Refit dense | 3,584 | 56.869 | 61.167 | 88.080M / 88.080M |

The cap reaches 3.51% above the teacher on WikiText-2 and 7.03% above it on Shakespeare. The observed cap and hybrid perplexities differ by +0.58% and −1.37% on the two tests. Their paired loss intervals include zero on both corpora. The wider fixed top-k has better held-out perplexity on both. Tighter-selection losses (`run/stricter.json`)

At width 3,072, the cap reduces perplexity by 1.51% on WikiText-2 and 0.28% on Shakespeare relative to the width-matched top-k. The paired differences are −0.0152 nats/token (95% interval [−0.0217, −0.0090]) and −0.0028 ([−0.0121, 0.0064]). The Shakespeare interval includes zero. Tighter capped losses (`run/stricter.json`) · Width-3,072 top-k losses (`run/results.json`)

## Whole-model latency

We run two separate batch-one FP32 replay processes on the Apple M5 CPU, using the same eight held-out WikiText-2 cases and different randomized orders. Each process times five rounds of four consecutive cached decode steps at each of 64 and 124 prefix tokens. Full-step timing includes selecting and evaluating tiles, the online capped credit update, cache writes, and the vocabulary head. Prefix setup, cache restoration and sampling are excluded. Both routing methods use the same contiguous-tile run kernel. The wider dense, hybrid, and teacher projections use packed Accelerate products. Every one of the 896 native/reference argmax comparisons agrees. All 3,072 capped layer-credit checks agree, and the largest observed absolute logit difference is 0.000242.

| Model and width | Session 1, 64 | Session 1, 124 | Session 2, 64 | Session 2, 124 |
| --- | ---: | ---: | ---: | ---: |
| Teacher 4,096 | 25.96 / 28.08 | 26.80 / 31.51 | 25.98 / 27.24 | 26.68 / 28.52 |
| Capped 2,560 | 23.40 / 30.48 | 24.11 / 30.68 | 23.45 / 25.06 | 23.97 / 27.30 |
| Fixed top-k 3,072 | 24.13 / 26.33 | 25.33 / 33.30 | 24.30 / 25.99 | 25.08 / 28.72 |
| Packed hybrid 3,584 | 25.01 / 27.37 | 26.05 / 32.87 | 25.17 / 27.61 | 25.90 / 29.20 |
| Refit dense 3,584 | 25.10 / 27.70 | 26.00 / 32.33 | 25.23 / 26.42 | 25.75 / 28.43 |
| Capped 3,072 | 24.18 / 26.41 | 24.83 / 28.88 | 24.30 / 26.03 | 24.79 / 26.87 |
| Fixed top-k 3,584 | 24.89 / 27.91 | 26.06 / 29.76 | 25.08 / 26.54 | 25.91 / 27.45 |

Cells are median / p95 milliseconds per decode step, with 160 timed observations per model, prefix, and session. Session one with raw observations and paired intervals (`run/latency.json`) · Session two (`run/latency_repeat.json`)

- The primary cap has 3.1–4.8% lower median latency than the selected top-k and 6.5–7.5% lower median latency than the selected hybrid. It has higher perplexity on both holdouts than either control. At 64 prefix tokens in the first session, its p95 is higher than both.
- The wider cap has 3.3–4.7% lower median latency than the wider hybrid across both prefixes and sessions. Every paired median-ratio bootstrap interval lies below 1. Its leading target-layer MACs are 16.4% lower on WikiText-2 and 14.5% lower on Shakespeare.
- At width 3,072, the cap matches top-k's median latency within 0.2% at 64 prefix tokens. It is 1.1–2.0% faster at 124 tokens. The paired timing interval includes a tie at 64 tokens in both sessions and at 124 tokens in the second session.
- Against width-3,584 top-k, the width-3,072 cap is 2.8–4.7% faster across the two prefixes and sessions, with higher perplexity on both holdouts.

These results cover the tested width grid, one conversion seed, and one CPU with two short cache lengths. Capped and fixed top-k FFNs retain their full banks of weights in storage.
