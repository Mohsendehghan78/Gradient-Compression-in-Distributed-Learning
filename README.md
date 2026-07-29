# Gradient Compression in Distributed Learning

A reproducible empirical study of the trade-off between **model accuracy** and **network
communication volume** in distributed neural network training, implementing and comparing
three families of gradient compression: uniform quantization, Top-K sparsification, and
1-bit sign coding.

> **Author:** _(your name)_ · **Institution:** _(your university)_ · **Supervisor:** _(advisor)_

---

## 1. Abstract

In synchronous data-parallel SGD, every worker must upload a full gradient at every
optimizer step. For the `SimpleCNN` used here (586,250 parameters) that is
**2.24 MB per worker per step**. With 3 workers and 130 steps per epoch, 10 epochs of
training move roughly **8.5 GB** over the uplink. On bandwidth-constrained networks this
channel — not compute — becomes the bottleneck.

This project measures how much of that volume can be removed, and at what cost in accuracy.
The research question:

> Reducing uplink volume by a factor of 4x to 51x, how much accuracy do we lose, and which
> compressor lies on the Pareto front of *accuracy vs communication*?

Numerical results are generated automatically into [`results/REPORT.md`](results/REPORT.md).

---

## 2. Experimental Design

### 2.1 Algorithm

The implementation is **synchronous data-parallel SGD with a parameter server**. Each step:

1. The server exposes the current parameters `w` to all workers.
2. Each worker `i` computes a gradient `g_i` on its own mini-batch.
3. Each worker **compresses** `g_i` and transmits it (the **uplink** — the channel we compress).
4. The server averages the **reconstructed** gradients and takes one optimizer step:
   `w <- Adam(w, (1/W) * sum_i decode(encode(g_i)))`
5. The server broadcasts the updated parameters (the **downlink** — not compressed here).

The methodological point that matters: what the server aggregates is **exactly the tensor
reconstructed from the transmitted payload**. Compression error genuinely enters the
optimization path; compression is never run merely to measure a byte count.

### 2.2 Why this is a valid control

The global batch size is held constant at **384** across every experiment:

| Setting | Workers | Batch per worker | Effective batch | Steps per epoch |
|---|---|---|---|---|
| Centralized | 1 | 384 | 384 | 130 |
| Distributed | 3 | 128 | 384 | 130 |

With this choice, the distributed run **without compression** is mathematically equivalent
to the centralized run (averaging 3 gradients over 128 samples equals one gradient over 384
samples). The `Distributed FP32` row is therefore the only valid control condition: any
difference observed below it is attributable **solely to the compressor**, not to a change
in batch size, step count, or data ordering.

This is why the `Δ vs FP32` column is measured against that row rather than against the
centralized run.

*Empirical confirmation:* Centralized reaches 74.40% and Distributed FP32 reaches 74.49% —
a 0.09% gap, consistent with the equivalence the design predicts.

### 2.3 Data partitioning

The training set is fully shuffled and split into disjoint, **equally sized** shards, one per
worker. Equal shards serve two purposes: workers stay step-aligned, and the unweighted
gradient average remains an unbiased estimator of the full-batch gradient.

A non-IID mode is also implemented (`--partition dirichlet --dirichlet-alpha 0.5`), which
skews the label distribution across workers using a Dirichlet prior.

---

## 3. Compression Methods

All compressors share one interface, `encode -> Payload -> decode`, and report payload size
analytically.

### 3.1 Uniform `b`-bit quantization

Asymmetric affine mapping, per tensor:

```
scale      = (max(x) - min(x)) / (2^b - 1)
zero_point = round(-min(x) / scale)
q          = clamp(round(x / scale) + zero_point, 0, 2^b - 1)
x_hat      = (q - zero_point) * scale
```

- Payload cost: `ceil(n*b/8) + 8` bytes (8 bytes carry `scale` and `zero_point`).
- Compression ratio is approximately `32/b`: **4x at 8 bits**, **8x at 4 bits**.
- `zero_point` is rounded to an **integer** so that zero is exactly representable.
- A **stochastic rounding** variant is available (`quant:4:stochastic`). Round-to-nearest
  minimizes per-step error but is biased; stochastic rounding is unbiased
  (`E[x_hat] = x`), which is the assumption convergence proofs for compressed SGD normally rely on.

### 3.2 Top-K sparsification

Only the `k = r*n` largest-magnitude coordinates of each tensor are kept and sent as
`(value, index)` pairs.

- Payload cost: `k*(4 + w) + 8` bytes, where `w` is the index width — **2 bytes** when
  `n <= 65536`, otherwise **4 bytes**.
- Because indices must be transmitted, the achievable ratio is well below `1/r`: at
  `r = 10%` the ceiling is about **5x**, not 10x. Reporting 10x here is a common error.
- **Random-K** is implemented as a control, to separate the contribution of
  *magnitude-based selection* from the contribution of *sparsity alone*.

### 3.3 1-bit scaled sign

`x_hat = mean(|x|) * sign(x)`, costing `ceil(n/8) + 4` bytes — a ratio of roughly **32x**.

### 3.4 Error feedback

Top-K discards ~90% of the signal at every step. Left uncorrected, this bias accumulates and
training degrades badly. Error feedback carries the residual forward:

```
p_t = g_t + e_{t-1}
e_t = p_t - C(p_t)
transmit: C(p_t)
```

Each worker maintains its own residual memory. Information is **not destroyed, only
delayed** — a property verified numerically in `tests/test_compressors.py`.

Comparing `Top-K 10% + EF` against `Top-K 10% without EF` isolates the net contribution of
this mechanism, and is the most important design finding of the study.

---

## 4. Communication Accounting

Reports keep **uplink** and **downlink** separate:

- **Uplink** — total bytes sent from workers to the server. The only compressed channel, and
  the basis of every ratio reported.
- **Downlink** — parameter broadcast from server to workers, uncompressed.

End-to-end savings are therefore smaller than the uplink ratio alone. The figure
`bandwidth_projection.png` makes this explicit with a transfer-time model:

```
t_transfer = bytes * 8 / bandwidth_bps
```

**On bit-packing.** Quantized values are held in `uint8` tensors, but payload size is
computed analytically from the true bit-width. Real bit-packing is an implementation detail
with no effect on accuracy, so simulating the payload numerically while accounting for its
size analytically is equivalent and honest.

**On wall-clock time.** All workers are simulated sequentially on one device, so measured
wall-clock time is **not a speed-up measurement** and is never reported as one. The practical
value of compression is expressed only through the bandwidth model above.

---

## 5. Project Structure

```
gradcomp/                    core library
  compressors.py             compressors, Payload, error feedback
  trainer.py                 distributed training loop and evaluation
  data.py                    CIFAR-10 loading, IID / Dirichlet partitioning
  models.py                  SimpleCNN architecture
  comm.py                    communication ledger and bandwidth model
  experiment.py              experiment definitions and single-run execution
  utils.py                   seeding, device resolution, determinism

experiments/
  run_experiments.py         command-line driver for all experiments
  make_report.py             generates figures, summary.csv and REPORT.md

tests/
  test_compressors.py        compressor correctness and byte accounting
  test_training_loop.py      partitioning, training loop and ledger correctness

01_Baseline-Training.ipynb   setup, model, centralized reference
02_distributed.ipynb         distributed training and the communication ledger
03_quantization.ipynb        quantization study
04_sparsification.ipynb      sparsification and the error-feedback ablation
05_final_comparison.ipynb    aggregation, Pareto front and final report

results/
  raw/                       one JSON file per (experiment, seed)
  figures/                   generated figures
  results.json               full bundle including environment metadata
  summary.csv                aggregated table
  REPORT.md                  auto-generated report
```

The notebooks are deliberately **thin**: all algorithmic logic lives in the `gradcomp`
package so that the notebooks and the command-line driver execute the identical code path
and cannot diverge.

---

## 6. Running the Project

### Installation

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA build of PyTorch instead of the default CPU wheels — see
[GPU setup](#gpu-setup) below.

### Reproducing the results

```bash
# default: 4 core experiments, one seed
python experiments/run_experiments.py --preset core

# full sweep (11 experiments) with 3 seeds — recommended for the final report
python experiments/run_experiments.py --preset full --seeds 0 1 2

# generate figures and the report
python experiments/make_report.py
```

### Options

| Option | Description | Default |
|---|---|---|
| `--preset` | `core` or `full` | `core` |
| `--seeds` | list of seeds; multiple seeds produce error bars | `0` |
| `--epochs` | number of epochs | `10` |
| `--global-batch` | global batch size | `384` |
| `--partition` | `iid` or `dirichlet` | `iid` |
| `--dirichlet-alpha` | Dirichlet concentration for non-IID | `0.5` |
| `--augment` | enable standard CIFAR-10 augmentation | off |
| `--device` | `auto` / `cuda` / `cpu` | `auto` |
| `--only` | run a subset of experiments by name | all |

Each run is stored separately under `results/raw/`, so seeds can be added incrementally;
`make_report.py` automatically aggregates every file it finds.

### GPU setup

The default PyTorch wheels on PyPI are **CPU-only**. Verify with:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If this prints `+cpu` or `False`, install a CUDA build matching your driver:

```bash
pip install --force-reinstall torch==2.9.1 torchvision==0.24.1 \
    --index-url https://download.pytorch.org/whl/cu128
```

Then confirm the GPU is visible and run as usual — `--device auto` selects it automatically.

### Running the tests

```bash
python -m pytest tests/ -q
```

---

## 7. Results

The final table and figures are generated automatically:

- [`results/REPORT.md`](results/REPORT.md) — full table and Pareto front
- `results/figures/learning_curves.png` — convergence of every method
- `results/figures/accuracy_vs_communication.png` — Pareto front (accuracy vs uplink)
- `results/figures/compression_summary.png` — uplink volume and compression ratio
- `results/figures/bandwidth_projection.png` — projected training time across bandwidths

### Theoretical uplink compression ratios

| Method | Ratio | Basis |
|---|---|---|
| Quantization 8-bit | 4.00x | `32/8` |
| Quantization 4-bit | 8.00x | `32/4` |
| Top-K 10% | 5.13x | `4 / (0.1 * (4 + w))` |
| Top-K 1% | 51.25x | same, with `r = 0.01` |
| 1-bit sign | 31.98x | `32/1` |

These ratios are verified against measured payload sizes in `tests/test_compressors.py`.

### How to read the results

- `Δ vs FP32` is relative to `Distributed FP32`, the only pair differing solely in the compressor.
- Error bars are the standard deviation across seeds. With a single seed they are zero, and
  **differences smaller than roughly 1% should not be interpreted**.
- The "best method" is determined by **Pareto dominance** rather than an arbitrary composite
  score: a method is on the front if no other method is simultaneously cheaper and more accurate.

---

## 8. Validation

The test suite contains 53 tests covering:

**Compressor correctness**
- Quantization error is bounded by half a quantization step.
- Stochastic rounding averages away the bias of round-to-nearest as samples increase.
- Top-K keeps exactly `k` coordinates, and exactly the largest ones.
- A zero-range tensor (e.g. a zero gradient) is reconstructed exactly.
- A zero gradient stays zero under every compressor.

**Accounting correctness**
- Measured byte counts match the analytic formulas.
- An uncompressed run transmits exactly `steps * workers * params * 4` bytes.
- A centralized (single-node) run records no communication at all.

**Error-feedback correctness**
- `C(p) + e = p` holds at every step (signal conservation).
- Signal accumulated in memory is eventually transmitted in full.

**Training and data correctness**
- IID and Dirichlet partitions are disjoint and equally sized; Dirichlet genuinely skews labels.
- Workers are step-aligned.
- Training under compression actually reduces loss.
- Compression changes the optimization trajectory — a regression guard against silently
  reverting to a state where compression has no effect.

---

## 9. Limitations

These are deliberately out of scope and stated as limitations:

1. **Single-device simulation.** Workers run sequentially; no real speed-up is claimed, and
   practical value is expressed only through the bandwidth model.
2. **The downlink is not compressed.** The same compressors could be applied to the
   broadcast channel; this was not done.
3. **One architecture, one dataset.** Results are for `SimpleCNN` on CIFAR-10 and are not
   generalized to larger models.
4. **No momentum correction.** Deep Gradient Compression additionally uses momentum masking
   and gradient clipping; only plain error feedback is implemented here.
5. **Error feedback assumes a constant learning rate.** The residual accumulates on the
   gradient, which is valid at fixed learning rate; with a schedule the residual must be rescaled.
6. **FedAvg regime not covered.** The second compression regime — compressing **weight
   deltas** after several local epochs — is not implemented and is noted as future work.

---

## 10. Reproducibility

- Seeds are set for `random`, `numpy`, `torch` and CUDA; `cudnn.deterministic` is enabled.
- Every result file records the full configuration, the seed, and environment metadata:
  Python and PyTorch versions, platform, device/GPU, and the **git commit hash**.
- Data partitioning is a deterministic function of the seed.
- The exact provenance of reported results is traceable in `results/results.json`.

---

## 11. Methodological Note: Revision from Version 1

The first version of this project contained a methodological defect that invalidated its
conclusions. It has been corrected, and is recorded here as part of the scientific record.

**The defect:** gradients were compressed, but the result of that compression was **never
used**. `dequantize_model_gradients` was defined but never called, and
`desparsify_model_gradients` appeared only inside a comment. Aggregation was performed by
averaging **full-precision** weights. Compression therefore ran purely to measure byte
counts and had no effect on the model. The reported accuracy differences
(72.70% / 71.89% / 71.18%) were random-seed noise, not compression effects.

| Aspect | Version 1 | Current version |
|---|---|---|
| Compression applied | computed, then discarded | reconstructed tensor is aggregated |
| Gradient compressed | last mini-batch only | every worker, every step |
| Control condition | different batch and step counts | identical global batch and step count |
| Error feedback | absent | implemented, with ablation |
| Random seed | not set | set and recorded |
| Repetitions | single run | multiple seeds with standard deviation |
| Top-K index width | 8 bytes (int64) | 2 or 4 bytes by tensor size |
| Speed-up claim | "27% faster" | removed; replaced by a bandwidth model |
| Best-method selection | arbitrary composite score | Pareto dominance |
| Data partitioning | contiguous indices | random shuffle + Dirichlet option |
| Code | duplicated across 5 notebooks | shared package with tests |

---

## 12. References

1. Seide, F., Fu, H., Droppo, J., Li, G., Yu, D. (2014). *1-Bit Stochastic Gradient Descent
   and Application to Data-Parallel Distributed Training of Speech DNNs.* INTERSPEECH.
2. Alistarh, D., Grubic, D., Li, J., Tomioka, R., Vojnovic, M. (2017).
   *QSGD: Communication-Efficient SGD via Gradient Quantization and Encoding.* NeurIPS.
3. Lin, Y., Han, S., Mao, H., Wang, Y., Dally, W. J. (2018).
   *Deep Gradient Compression: Reducing the Communication Bandwidth for Distributed Training.* ICLR.
4. Stich, S. U., Cordonnier, J.-B., Jaggi, M. (2018). *Sparsified SGD with Memory.* NeurIPS.
5. Karimireddy, S. P., Rebjock, Q., Stich, S. U., Jaggi, M. (2019).
   *Error Feedback Fixes SignSGD and other Gradient Compression Schemes.* ICML.
6. Bernstein, J., Wang, Y.-X., Azizzadenesheli, K., Anandkumar, A. (2018).
   *signSGD: Compressed Optimisation for Non-Convex Problems.* ICML.
7. McMahan, H. B., Moore, E., Ramage, D., Hampson, S., Arcas, B. A. (2017).
   *Communication-Efficient Learning of Deep Networks from Decentralized Data.* AISTATS.
