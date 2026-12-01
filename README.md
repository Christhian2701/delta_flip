# Full Delta — selectable compression training

Set `training_pipeline` in `configs/config.yaml` to `delta_gzip` (default),
`huffman`, or `topk`. Only the selected codec executes. Its decoded client
weights enter the configured aggregator, followed by server momentum, and feed
the next training round. Clients own independent models and optimizers.

- Delta: shared-reference differences → global symmetric int8 scale → zero RLE → pickle → Gzip.
- Huffman: float16 full weights → pickle → byte Huffman. Lossless relative to float16, not float32.
- Top-k: largest-magnitude full-weight entries, with `topk_retention_fraction`
  controlling retention. Omitted entries reconstruct as zero; no error feedback.
  This is full-weight sparsification, not delta sparsification.

Each invocation writes a readable `new_results/run_METHOD_ALPHA/` directory
(for example, `run_huffman_0.5`). Repeated runs receive suffixes `_2`, `_3`,
and so on, preserving earlier results. Each directory contains `config.json`,
`metrics.json`, per-algorithm metrics, and final confusion matrices. All accuracy,
loss, F1, precision, and recall values describe the selected method's training.
`training_pipeline` identifies it in metrics, configuration, and confusion matrices.
`avg_compression_bytes` and `compression_total_bytes` measure actual payload bytes.
Per-client `traces_*/compression_track.csv` records bytes, codec time, and numeric
distortion. Reduction uses outgoing-weight pickle bytes in the original dtype as
its baseline. This baseline is accounting only. Inactive FedLAMA tensors remain
`None` and are excluded from delta quantization and numeric distortion.
There are no parallel diagnostic models, `delta_*` aliases, or `_topk` series.
For comparison, change YAML and launch separate runs. Seeds and augmented datasets
are reset per aggregation algorithm; GPU bitwise determinism is not guaranteed.
Historical artifacts and notes below describe earlier versions.

Run from the project root (for the CUDA libdevice symlink):

```bash
source /home/christhian/projects/delta_flip/flips/bin/activate
python run_experiment.py --rounds 1 --clients 2 --clients_per_round 2 --epochs 1
```

## Historical implementation notes

Implementation of the FLIPS algorithm for Vehicular Federated Learning.

## Implementation Status

### ✅ FASE 1: Basic FL + Non-IID Data (COMPLETE)
- [x] 5-layer CNN model (Conv32→Conv64→Conv128→FC256→Softmax)
- [x] CIFAR-100 dataset loading
- [x] Dirichlet non-IID data partitioning (α=0.5)
- [x] FedAvg aggregation
- [x] Basic FL client and server

### ✅ FASE 2: SHAP + Pruning + Quantization (COMPLETE)
- [x] SHAP-based layer importance evaluation (gradient-based approximation)
- [x] Selective layer pruning (Eq 412, 418)
- [x] Model quantization (float32 → float16)
- [x] Importance-weighted aggregation (Eq 440)
- [x] Context factor omega (Eq 305)

### ✅ FASE 3: Network + Mobility + Client Selection (COMPLETE)
- [x] Vehicle mobility simulation (Kalman filter)
- [x] Contact time prediction (Eq 472-476)
- [x] Network simulation (RSSI, bandwidth)
- [x] Multi-factor client selection (Eq 398)
- [x] Complete FLIPS integration (Algorithm 1)

## Quick Start

### Install dependencies:
```bash
pip install -r requirements.txt
```

### Run basic FL experiment (FASE 1):
```bash
python run_experiment.py --rounds 20
```

### Run with custom configuration:
```bash
python run_experiment.py --config configs/config.yaml --rounds 50 --clients 30
```

## Project Structure

```
flips_new/
├── src/
│   ├── model.py         # CNN architecture
│   ├── data.py          # CIFAR-100 + Dirichlet partitioning
│   └── flips.py         # FLIPS client, server, and all components
├── configs/
│   └── config.yaml      # Hyperparameters
├── run_experiment.py    # Main experiment script
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## SHAP Implementation

This implementation uses **gradient-based layer importance** as an efficient approximation of SHAP values:

### Method
- Computes `importance = mean(|gradient × weight|)` for each layer
- Gradient measures sensitivity of loss to weight changes
- Weight × gradient captures marginal contribution (SHAP concept)
- Uses validation data as specified in Eq 241

### Why Not Full DeepSHAP?
Full coalition-based DeepSHAP (Eq 236-241) is computationally expensive (O(2^L) subsets). Our gradient-based approach:
- ✅ Captures layer contribution to predictions
- ✅ Uses validation data for importance scoring
- ✅ Much faster (enables realistic VFL simulation)
- ✅ Theoretically grounded (gradient = marginal contribution)

### Fallback Methods
1. **Primary**: Gradient × weight importance
2. **Fallback**: Activation variance (if gradients fail)
3. **Last resort**: Weight magnitude

## Configuration

Edit `configs/config.yaml` to change:
- Number of clients, rounds, local epochs
- Dirichlet alpha (data heterogeneity)
- Learning rate, batch size
- SHAP samples (`shap_samples: 100`)
- Pruning parameters (theta_base, alpha_contact)
- Network parameters (RSSI, coverage, bandwidth)

## Results

### Top-k experiments (shared training trajectory)

Set `topk_retention_fraction` in `configs/config.yaml` to a value in `(0, 1]`
(for example 0.01, 0.05, 0.10, 0.20, or 0.50). Top-k runs alongside the
existing pipelines for every participating client. It uses full outgoing local
weights, before the full-model comparison's float16 cast. Unlike the delta
pipeline it does not subtract the global model. Retained values preserve their
original floating-point dtype and bits. Comparisons with float16/gzip or int8
deltas therefore compare complete compression schemes, including precision.

Global selection keeps `max(1, ceil(p*n))` eligible entries (zero for an empty
model). Magnitude ties favor the lowest flattened parameter index. Inactive
`None` tensors are excluded. Selected zeros still occupy a transmitted slot;
selection sparsity and actual zero sparsity are recorded separately. NaN and
infinite inputs are rejected. No error feedback or persistent residual is used.

The `TPK1` wire representation contains a magic/version tag, a 4-byte JSON
header length, JSON tensor shapes/dtypes and retained count, sorted uint32
indices (uint64 for vectors exceeding 2^32 entries), and original value bytes
grouped in tensor order. Payload accounting measures the exact length of this
representation, including all headers. No additional gzip is applied. At high
retention fractions the sparse format can be larger than the original.

The client encodes and the server reconstructs zeros at omitted positions.
Reconstructed weights enter the unchanged sample-count-weighted FedAvg
aggregator. A separate Top-k evaluation model is updated each round; it never
feeds client training or server momentum. Aggregation distortion is measured
against uncompressed FedAvg **before** server momentum, so it isolates the
sparsifier. The existing global metrics include server momentum and are not
an otherwise identical uncompressed diagnostic model. Non-FedAvg runs still
use a diagnostic FedAvg for Top-k; omitted FedLAMA tensors use baseline weights
in both diagnostic aggregates. Use FedAvg (the runner default) for direct
method comparisons. Independent compressed training trajectories are not
implemented; these curves measure immediate aggregation quality along the
shared trajectory, not independent convergence.

Each invocation writes to `new_results/run_<unique-id>/`, including `config.json`,
timestamped algorithm results, confusion matrices for the existing global model,
and `metrics_with_delta.json`. The latter includes a `<algorithm>_topk` entry
using the existing plotting schema. Per-server `traces_<unique-id>/` directories
contain all compression CSV/log files, including `topk_compression_track.csv`.
Existing files are preserved. Point plotting tools at the new run directory.

Top-k records per-client original serialized bytes, sparse bytes, retained and
eligible counts, index/value/metadata byte breakdown, ratio (original/sparse),
percentage reduction, selection/actual sparsity, compression/decompression
seconds, MSE, L2 and relative L2 error. Round JSON includes these client records,
total/average Top-k bytes, retained count, fraction, seed, aggregation distortion,
accuracy, loss, and macro/weighted F1, precision and recall. Existing metrics
remain available. Bytes estimate uplink application payload; packet counts,
delays, retransmissions and utilization are not simulated by this measurement.
Timing measurements vary between runs even with a fixed seed.

```bash
source /home/christhian/projects/delta_flip/flips/bin/activate
python run_experiment.py --config configs/config.yaml --rounds 2 --clients 2 --clients_per_round 2 --epochs 1
PYTHONPATH=src python -c "from plotting import plot_benchmark_results; plot_benchmark_results('new_results/run_<unique-id>/metrics_with_delta.json')"
PYTHONPATH=src TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests
```

The test suite includes a two-vehicle/two-round synthetic-data simulation without
dataset downloads. Change the YAML retention fraction between experiment runs;
there is no new command-line interface or automatic multi-fraction sweep.

### Parallel compression experiment

Each client update now also runs a Huffman transport experiment. The client
serializes its full outgoing weights as float16 (preserving inactive `None`
entries), then Huffman-encodes the serialized bytes. The server decodes the
payload and checks byte-for-byte equality. This branch measures transport size;
it does not replace training or aggregation or add a separate accuracy model.
Huffman is lossless relative to the float16 input; the float16 cast is lossy.

`pipeline_compression_track.csv` records algorithm, round, client ID, and:

| Field | Payload measured |
| --- | --- |
| `full_serialized_bytes` | Float16 full model plus pickle metadata |
| `full_gzip_bytes` | Gzip of that same serialization |
| `delta_gzip_bytes` | Existing int8 delta + RLE + pickle + gzip |
| `huffman_bytes` | Huffman of the full-model serialization, including header, frequency table, and bit padding |

The new Huffman format uses a byte alphabet and a deterministic tree rebuilt
from the transmitted frequency table. It adds no gzip compression. Compression
can increase size on some inputs. Delta measurements include the scale and
shape metadata but assume the server already has the baseline model. Missing
delta payloads are recorded as unavailable, not as zero-byte transmissions.
FedLAMA's existing delta path may include tensors omitted by its full-model
path; account for this when interpreting those comparisons.

Round JSON metrics include `<pipeline>_total_bytes` and `<pipeline>_avg_bytes`
for `full_serialized`, `full_gzip`, `delta_gzip`, and `huffman`. The experiment
runner saves these in `new_results/metrics_with_delta.json` and timestamped
per-algorithm files. The existing `avg_compression_bytes` field retains its
previous meaning and does not measure Huffman traffic.

For each hypothetical pipeline, sum its round totals to obtain uplink payload
volume. Ideal transmission time at R bits/s is `8 * total_bytes / R`. These
are application payload measurements, excluding downlink, transport headers,
retransmissions, latency, and codec execution time. The parallel branches are
alternative scenarios; do not sum them together as one deployment's traffic.
The runner currently selects FedAvg; edit its algorithm list to compare others.

Run codec checks with the project environment:

```bash
source /home/christhian/projects/delta_flip/flips/bin/activate
PYTHONPATH=src python -m unittest discover -s tests
```

Results are saved to `results/`:
- `metrics.npy` - Training metrics per round
- `plots/training_curves.png` - Accuracy and loss plots

## Paper Reference

Based on "Federated Learning Framework to Enhance Efficiency and Robustness in Vehicular Scenarios"
See `alg_description` for full paper details.

## Development Timeline

- **Dias 1-2**: FASE 1 - Basic FL ✅
- **Dias 3-4**: FASE 2 - SHAP + Compression
- **Dias 5-7**: FASE 3 - Full FLIPS
