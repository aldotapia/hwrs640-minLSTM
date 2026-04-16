<img src="assets/logo.png"/>

# hwrs640-minLSTM

![Version](https://img.shields.io/badge/version-0.1.0-blue)
![Python](https://img.shields.io/badge/python-%3E%3D3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.11-red)
![Linter](https://img.shields.io/badge/linter-ruff-purple)
![Pylint](https://img.shields.io/badge/pylint-10.00%2F10-brightgreen)
![License](https://img.shields.io/badge/license-MIT-green)

Rainfall-runoff modelling with a minimal LSTM ([Feng et al., 2024](https://arxiv.org/abs/2410.01201)) trained on the [CAMELS-US](https://ral.ucar.edu/solutions/products/camels) dataset via the [MiniCamels](https://github.com/BennettHydroLab/minicamels) interface.

---

## minLSTM background

minLSTM is a simplified LSTM proposed by [Feng et al. (2024)](https://arxiv.org/abs/2410.01201) in the paper *"Were RNNs All We Needed?"*. The key insight is that in practice the standard LSTM gates do not make use of the *previous hidden state* $\mathbf{h}_{t-1}$ in the gate computations (those terms can be absorbed into normalization). Removing this dependency yields a recurrence that can be evaluated with a **parallel prefix-scan** over the sequence dimension, achieving $\mathcal{O}(\log T)$ depth in parallel hardware instead of $\mathcal{O}(T)$ sequential steps.

The implementation uses a **log-space scan** for numerical stability, replacing the tanh candidate activation with the function $g(x)$ that is positive everywhere (required by the log-space formulation).

Multiple `MinLSTMBlock` layers are stacked (depth $D$), with GELU activations between blocks and a dropout-linear readout.

The diagram of the cell structure is the following:

<img src="assets/minLSTM.png" width="400"/>

## Installation

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/your-org/hwrs640-minLSTM.git
cd hwrs640-minLSTM
uv sync
```

---

## Project structure

```
hwrs640-minLSTM/
├── configs/
│   └── config.yaml
├── outputs/
├── src/
│   ├── data.py
│   ├── eval.py
│   ├── main.py
│   ├── model.py
│   ├── train.py
│   ├── utils.py
│   └── visualization.py
└── pyproject.toml
```

**Important things to note:**
 - All commands are run from `src/main.py` file
 - The core file. is `configs/config.yaml`. This file contains the configuration for the model, data, and training.
 - The `outputs/` directory is where the model checkpoints and figures are saved.
 - The `src/` directory contains the source code for the project.
 - The `pyproject.toml` file contains the project dependencies.

---

## CLI

All commands are run from the repo root:

```bash
python src/main.py <command> [options]
```

| Command | Description |
|---|---|
| `im-lazy` | Run everything in order: visualizations, then training, then evaluation |
| `train` | Train the model |
| `evaluate` | Evaluate the trained model on the eval period |
| `plot-forcings` | Histograms of forcing variables (training period) |
| `plot-attributes` | Histograms of static catchment attributes |
| `plot-availability` | Data availability heatmap per basin per year (3 panels: train / val / eval) |
| `plot-basin` | Forcing + streamflow time series for one basin |
| `basins` | List all available basin IDs |

Every command accepts `-c` / `--config` to point to a different YAML file. Plot commands accept `-o` / `--output` to save to a file instead of displaying interactively.


### `train`

```bash
python src/main.py train
python src/main.py train --debug # Display print statements for know what's happening
```

Outputs written to `outputs/`:

| File | Description |
|---|---|
| `best_model.pt` | Best model weights (lowest val loss) |
| `norm_stats.pt` | Training-period normalization statistics |
| `history.csv` | Per-epoch train loss, val loss, KGE |
| `loss.png` | Train / val loss curves |
| `kge.png` | KGE on the val set over epochs (reference line at −0.41, the mean-flow benchmark) |

### `evaluate`

Runs inference on the **eval period only**. Normalization statistics are loaded from `norm_stats.pt` saved during training — the training dataset is not reopened.

```bash
python src/main.py evaluate
python src/main.py evaluate --checkpoint outputs/best_model.pt
```

Outputs written to `outputs/`:

| File | Description |
|---|---|
| `eval_kge_panel.png` | 4-panel figure: ECDF of KGE, PDF of r, PDF of α, PDF of β |
| `eval_report.txt` | Plain-text report with per-basin metric statistics |

Basins with no valid windows in the eval period are skipped with a printed warning.

### `plot-availability`

Three-panel heatmap showing the fractional valid (non-NaN) streamflow days per basin per year, one panel per split.

```bash
python src/main.py plot-availability -o outputs/data_availability.png
```

# TL;DR — run everything with `im-lazy` command

<img src="assets/meme.jpg" width="400"/>

For people like me who are lazy and want to run everything in one go instead of running each command individually:

```bash
python src/main.py im-lazy
```

Runs most of the visualization commands (except `plot-basin`), training, and evaluation steps in sequence and writes all outputs to `outputs/`.

To run the whole process with a smaller test dataset, use the `config_small_test.yaml` configuration file:

```bash
python src/main.py im-lazy --config configs/config_small_test.yaml
```

This will use smaller datasets, less epochs and a small model to test the code.

Example output:

```bash
=== [1/5] Forcing histograms ===
Figure saved to outputs/forcing_hist.png
=== [2/5] Attribute histograms ===
Figure saved to outputs/attr_hist.png
=== [3/5] Data availability heatmap ===
Figure saved to outputs/data_availability.png
=== [4/5] Training ===
Device: mps
Building datasets...
Building the model...
Running the model...
Epoch   1/10 | train: 15.622497 | val: 9.598884 | KGE: 0.4574 | lr: 1.00e-03 | time: 8.5s *
Epoch   2/10 | train: 10.171950 | val: 8.393488 | KGE: 0.5722 | lr: 1.00e-03 | time: 8.3s *
Epoch   3/10 | train: 9.157125 | val: 7.796933 | KGE: 0.6169 | lr: 1.00e-03 | time: 8.5s *
Epoch   4/10 | train: 8.488712 | val: 7.423775 | KGE: 0.6433 | lr: 1.00e-03 | time: 9.0s *
Epoch   5/10 | train: 8.075551 | val: 7.207456 | KGE: 0.6703 | lr: 1.00e-03 | time: 8.7s *
Epoch   6/10 | train: 7.811996 | val: 7.041583 | KGE: 0.6790 | lr: 1.00e-03 | time: 8.5s *
Epoch   7/10 | train: 7.615425 | val: 6.998801 | KGE: 0.7005 | lr: 1.00e-03 | time: 8.5s *
Epoch   8/10 | train: 7.457693 | val: 6.824940 | KGE: 0.6995 | lr: 1.00e-03 | time: 8.9s *
Epoch   9/10 | train: 7.293506 | val: 6.767387 | KGE: 0.7086 | lr: 1.00e-03 | time: 8.9s *
Epoch  10/10 | train: 7.149749 | val: 6.606966 | KGE: 0.7148 | lr: 1.00e-03 | time: 8.7s *

Restored best checkpoint (val loss: 6.606966)
History saved to outputs/history.csv
Loss plot saved to outputs/loss.png
KGE plot saved to outputs/kge.png
=== [5/5] Evaluation ===
Device: mps
Loading normalisation stats from outputs/norm_stats.pt...
Building eval dataset...
Loading checkpoint from outputs/best_model.pt...
Running per-basin inference...
Evaluated 50 basins  |  median KGE: 0.3683
Eval panel saved to outputs/eval_kge_panel.png
Eval report saved to outputs/eval_report.txt
=== Done ===
```

Yes, performance is terrible, but it's a test to see if the code is working. One quick note: it's using the `mps` device if `cuda` is not available, else it uses `cuda`.

---

## Configuration

All experiment settings are defined in `configs/config.yaml`. Some important definitions are the following:

 - `data.sequence_length`: the look-back window fed to the model (days)
 - `data.forcing_vars`: the dynamic inputs to the model
 - `data.attribute_vars`: the static catchment attributes appended to each timestep
 - `periods.train.start`: the start date of the training period
 - `periods.train.end`: the end date of the training period
 - `periods.val.start`: the start date of the validation period
 - `periods.val.end`: the end date of the validation period
 - `periods.eval.start`: the start date of the evaluation period
 - `periods.eval.end`: the end date of the evaluation period
 - `model.hidden_dim`: the hidden dimension of the model
 - `model.output_dim`: the output dimension of the model
 - `model.output_len`: the number of timesteps predicted per forward pass
 - `model.depth`: the number of stacked MinLSTM blocks
 - `model.dropout`: the dropout rate (for the dropout layer between the last block and the linear head)
 - `training.batch_size`: the batch size
 - `training.epochs`: the number of epochs
 - `training.learning_rate`: the learning rate (for the Adam optimizer)
 - `training.weight_decay`: the weight decay (for the Adam optimizer)
 - `callbacks.early_stopping`: the early stopping callback
 - `callbacks.reduce_lr_on_plateau`: the reduce learning rate on plateau callback


**Changing inputs** — edit `forcing_vars` and/or `attribute_vars` and rerun `train`. `n_features` is derived automatically so the model resizes itself, no need to set the input size.

---

## Data

Inputs are z-score normalized per variable. Training statistics (mean and std) are computed from the training split, saved to `norm_stats.pt`, and reused for validation and eval — avoiding data leakage.

A sample window is valid if all forcing values are non-NaN over the full sequence length **and** the streamflow target at the last timestep is non-NaN. Intermediate streamflow NaNs do not invalidate a window.

Each sample returned by `CamelsDataset` has shape `(sequence_length, n_features)` where the first columns are the dynamic forcings and the remaining columns are the static catchment attributes tiled along the time axis.

---

## Training callbacks

| Callback | Behavior |
|---|---|
| `ModelCheckpoint` | Saves `state_dict` whenever val loss improves; best weights restored at end |
| `EarlyStopping` | Stops after `patience` epochs with no improvement |
| `ReduceLROnPlateau` | Halves the learning rate after `patience` plateau epochs, down to `min_lr` |
| `KGELogger` | Computes KGE on the val set each epoch |

