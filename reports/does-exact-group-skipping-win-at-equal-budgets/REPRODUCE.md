# Follow-up experiment package

The follow-up measures whether trained shared convex gates improve quality per unit of compute and wall time. It supplements the earlier paper with dense width sweeps, a pretrained checkpoint conversion test, an Apple Metal implementation, reference quantization checks, and a separate checkpoint replay and retrain.

## Inputs and environment

In the original experiment workspace, the paper guide (`../paper/README.md`) provides the original checkpoints or instructions to regenerate them. The follow-up uses the same virtual environment for training, CPU timing, and Metal. Record the installed versions using `.venv/bin/python -m pip freeze`. The runs used PyTorch 2.15.0, with Torch MPS on an Apple M5 and CUDA unavailable. The local native CPU build needs a compatible macOS SDK. The pinned WikiText-2 data are loaded through PyArrow.

The converted model is [OPT-350M](https://huggingface.co/facebook/opt-350m/tree/08ab08cc4b72ff5593870b5d527cf4230323703c). The conversion driver verifies original checkpoint files by SHA-256 and downloads them from that revision if needed. The local copy of those original pretrained weights is a cache. Use the published weights from the model's source under its license.

## Budget-matched CPU frontier

[protocol.json](frontier/protocol.json) fixes the margins. Train 12 additional dense checkpoints with the same data, model width, optimizer schedule, and seeds as the width-512 paper experiments. This changes hidden FFN width only. Use new output paths for runs you want to keep separate.

CPU timings include the full cached next-byte step at context 64. KV prefill, setup, and packing are outside the timing window. The script uses the same contexts for all methods, warms each checkpoint, and shuffles contiguous blocks of calls across checkpoints. For float32, quality metrics are the archived full-window results of the selected trained checkpoints. The quantized control uses its own score run with dynamically quantized FFNs. Dynamic activation quantization can change slightly with batch shape, so the script preserves the cached versus full-window discrepancy checks. QNNPACK timing includes its actual dispatch. MACs count the two FFNs' leading terms, per token, using a split's mean active groups. Quantized candidates can enter the latency and quality matches. They are excluded from the like-for-like float32 MAC match.

Selection occurs separately for each seed using only validation quality and latency. Three comparisons are reported:

- Fastest alternative within 1% relative perplexity of the anchor checkpoint.
- Lowest-perplexity alternative within 5% of the anchor checkpoint's median latency.
- Lowest-perplexity float32 alternative at or below the anchor checkpoint's mean leading FFN MACs.

The test table checks whether the selected option still meets the intended constraint. Three paired seeds support descriptive comparisons. Timing under concurrency, thermals, and other implementations can change the ranking.

## Packed weights and independent replay

The packed reference checks signed group-local 8-bit and 4-bit weights, row scales, and float32 anchor scores. It measures compression and quality and executes the full and skip paths for the same representation. It unpacks to float32 for arithmetic. It supplies no low-bit kernel speed measurement.

See [the reproduction audit](reproduction/README.md) for the separate CPU scoring, latency replay, and fresh retraining procedures. The supplied audit was independently implemented within this session and run on the same Mac.
