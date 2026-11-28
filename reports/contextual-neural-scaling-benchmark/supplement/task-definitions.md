# Task definitions and sample generation

The canonical input generation is float64 NumPy, before neural casts:

```python
rng = np.random.default_rng(np.random.SeedSequence([seed, 10, split_id]))
a, c = rng.standard_normal((2, n, 8))
```

Split IDs are train=1, val=2, iid=3, scale025=4, scale4=5, corr_pos=6, corr_neg=7, probe=8. Each split is independent. The scale regimes multiply both arrays by 0.25 or 4. The correlation regimes replace `c` by `0.8*a + 0.6*c` or `-0.8*a + 0.6*c`. The probe replaces `a` with zeros and retains Gaussian `c`. A sample is uniquely identified by seed, split, configured n, and its zero-based row index. Changing n changes which generated values populate c, so preserve the saved configuration. [the data manifest](data_manifest.json) hashes each actual transformed a/c array. Final seeds are 11,22,33,44,55; the independent pilot seed is 999.

Let `beta_i=(-1)^i/sqrt(8)` and `gamma_i=(-1)^floor(i/2)/sqrt(8)`, with i=0,...,7. The deterministic targets, recomputed from each split's actual inputs, are:

| Task | Target |
| --- | --- |
| f1 | beta dot a |
| f2 | beta dot c |
| f3 | (beta dot a + gamma dot c)/sqrt(2) |
| f4 | beta dot (a*c) |
| f5 | beta dot (a*sigmoid(2*c)) |
| f6 | beta dot (a/(1+c*c)) |

Each task's training-label mean and population standard deviation are saved in every final fit and checkpoint. Normalized labels are `(y-mean)/std`. No input normalization is fitted and no sample-wise test scaling is removed.

Independent initialization, batch-order and corruption seeds are obtained as:

```python
stream_seed = int(np.random.SeedSequence([seed, stream]).generate_state(1)[0])
```

Streams 20,30,40 respectively seed explicit CPU `torch.Generator` instances. Initialization fills W, bias, head weights and head bias in that order, using uniform bounds `1/sqrt(8)` and `1/sqrt(hidden_width)`; contextual G is zero. Every width-40 model shares those draws. Width 72 has its own shape with the same stream rule. Every run uses the same sequence of training `randperm` orders for a seed, regardless of method, task or pilot learning rate. Each epoch visits every training example once; 4096 is divisible by batch size 256. Corruption permutes c only on IID data, preserving labels and using the same permutation for all contextual methods.
