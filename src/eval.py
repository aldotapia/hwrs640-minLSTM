"""Evaluation utilities and CLI for hwrs640-minLSTM."""

from __future__ import annotations

import textwrap
from pathlib import Path

import click
import numpy as np
import torch
import yaml
from scipy.stats import gaussian_kde
from torch.utils.data import DataLoader

from data import CamelsDataset, load_camels
from model import MinLSTM
from utils import compute_all, get_device, pearson_r


@torch.no_grad()
def predict_per_basin(
    model: torch.nn.Module,
    dataset: CamelsDataset,
    batch_size: int,
    device: torch.device,
    output_len: int,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Run inference for each basin separately and return per-basin (obs, sim) pairs.

    Args:
        model: Trained MinLSTM model.
        dataset: CamelsDataset for the evaluation period.
        batch_size: DataLoader batch size.
        device: Compute device.
        output_len: Number of output timesteps per forward pass.

    Returns:
        Dict mapping basin_id (obs, sim) as 1-D float32 arrays.
    """
    model.eval()
    results: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    original_ids    = list(dataset.basin_ids)
    original_id_len = dataset.id_len
    original_indices = list(dataset.valid_indices)  # snapshot before per-basin restriction

    for basin_id in original_ids:
        dataset.restrict_to_basin(basin_id)

        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        obs_list, sim_list = [], []
        for x_batch, y_batch in loader:
            sim = model(x_batch.to(device)).squeeze(-1).cpu().numpy()
            obs = y_batch[:, -output_len:].numpy()
            obs_list.append(obs)
            sim_list.append(sim)

        if not obs_list:
            click.echo(f"  WARNING: basin {basin_id} skipped — no valid windows in eval period")
            continue
        results[basin_id] = (
            np.concatenate(obs_list).ravel(),
            np.concatenate(sim_list).ravel(),
        )

    dataset.restore_basins(original_ids, original_id_len, original_indices)

    return results

def kge_components(obs: np.ndarray, sim: np.ndarray) -> tuple[float, float, float, float]:
    """
    Return (KGE, r, alpha, beta) for a single basin.

    Args:
        obs: Observed streamflow (1-D array).
        sim: Simulated streamflow (1-D array).

    Returns:
        Tuple of (KGE, r, alpha, beta).
    """
    r     = pearson_r(obs, sim)
    alpha = float(sim.std()  / (obs.std()  + 1e-10))
    beta  = float(sim.mean() / (obs.mean() + 1e-10))
    kge_val = float(1.0 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2))
    return kge_val, r, alpha, beta


def all_metrics_per_basin(
    basin_results: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """
    Compute the full metric suite from utils.compute_all for every basin.

    Args:
        basin_results: Dict mapping basin_id to (obs, sim) pairs.

    Returns:
        Dict mapping metric name to 1-D array of per-basin values.
    """
    keys = ["nse", "log_nse", "kge", "kge_ss", "pbias", "rmse", "pearson_r"]
    rows: list[dict] = [compute_all(obs, sim) for obs, sim in basin_results.values()]
    return {k: np.array([r[k] for r in rows], dtype=np.float32) for k in keys}


def plot_eval_panel(
    kge_vals: np.ndarray,
    r_vals: np.ndarray,
    alpha_vals: np.ndarray,
    beta_vals: np.ndarray,
    output_path: str,
) -> None:
    """
    Four-panel figure: ECDF of KGE, PDF of r (correlation), PDF of alpha
    (variability ratio), PDF of beta (bias ratio).

    Args:
        kge_vals: Per-basin KGE values.
        r_vals: Per-basin Pearson r values.
        alpha_vals: Per-basin alpha (std ratio) values.
        beta_vals: Per-basin beta (mean ratio) values.
        output_path: File path to save the figure.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # color palette matching the project scheme
    c_kge   = "#023047"
    c_r     = "#219ebc"
    c_alpha = "#ffb703"
    c_beta  = "#fb8500"
    c_ref   = "gray"

    def _ecdf(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = np.sort(data[np.isfinite(data)])
        ys = np.arange(1, len(xs) + 1) / len(xs)
        return xs, ys

    def _kde(data: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
        clean = data[np.isfinite(data)]
        if len(clean) < 2 or clean.std() < 1e-10:
            return np.array([]), np.array([])
        try:
            xs = np.linspace(clean.min(), clean.max(), n)
            ys = gaussian_kde(clean)(xs)
        except (ValueError, np.linalg.LinAlgError):
            return np.array([]), np.array([])
        return xs, ys

    fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)

    # ECDF of KGE
    ax = axes[0]
    xs, ys = _ecdf(kge_vals)
    ax.step(xs, ys, color=c_kge, linewidth=2)
    ax.axvline(0.6, color=c_ref, linewidth=0.8, linestyle=":",  label="$KGE = 0.6$")
    ax.set_xlabel("$KGE$")
    ax.set_ylabel("ECDF")
    ax.set_title("KGE")
    ax.set_xlim(0.0, 1.0)
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)

    # PDF of r
    ax = axes[1]
    xs, ys = _kde(r_vals)
    ax.fill_between(xs, ys, alpha=0.25, color=c_r)
    ax.plot(xs, ys, color=c_r, linewidth=2)
    ax.axvline(1, color=c_ref, linewidth=0.8, linestyle="--", label="$r = 1$")
    ax.set_xlabel("$KGE_{r}$")
    ax.set_ylabel("Density")
    ax.set_title("Correlation component of KGE")
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)

    # PDF of alpha
    ax = axes[2]
    xs, ys = _kde(alpha_vals)
    ax.fill_between(xs, ys, alpha=0.25, color=c_alpha)
    ax.plot(xs, ys, color=c_alpha, linewidth=2)
    ax.axvline(1, color=c_ref, linewidth=0.8, linestyle="--", label="$\\alpha = 1$")
    ax.set_xlabel("$KGE_{\\alpha}$")
    ax.set_ylabel("Density")
    ax.set_title("Variability ratio component of KGE")
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)

    # PDF of beta
    ax = axes[3]
    xs, ys = _kde(beta_vals)
    ax.fill_between(xs, ys, alpha=0.25, color=c_beta)
    ax.plot(xs, ys, color=c_beta, linewidth=2)
    ax.axvline(1, color=c_ref, linewidth=0.8, linestyle="--", label="$\\beta = 1$")
    ax.set_xlabel("$KGE_{\\beta}$")
    ax.set_ylabel("Density")
    ax.set_title("Bias ratio component of KGE")
    ax.legend(fontsize=8)
    ax.grid(linestyle=":", alpha=0.4)

    fig.suptitle("KGE decomposition - all basins",
                 fontsize=13, fontweight="bold")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    click.echo(f"Eval panel saved to {output_path}")

def _stats_block(name: str, values: np.ndarray) -> str:
    """Format a summary statistics block for one metric."""
    clean = values[np.isfinite(values)]
    lines = [f"  {name}", f"    n        : {len(clean)}"]
    if len(clean) == 0:
        lines.append("    (all values are NaN — no valid basins)")
    else:
        lines += [
            f"    min      : {clean.min():.4f}",
            f"    Q25      : {np.percentile(clean, 25):.4f}",
            f"    median   : {np.median(clean):.4f}",
            f"    mean     : {clean.mean():.4f}",
            f"    Q75      : {np.percentile(clean, 75):.4f}",
            f"    max      : {clean.max():.4f}",
        ]
    return "\n".join(lines)


def write_report(
    cfg: dict,
    r_vals: np.ndarray,
    alpha_vals: np.ndarray,
    beta_vals: np.ndarray,
    all_metrics: dict[str, np.ndarray],
    output_path: str,
) -> None:
    """
    Write a plain-text evaluation report.

    Args:
        cfg: Full config dict loaded from YAML.
        r_vals: Per-basin Pearson r values.
        alpha_vals: Per-basin alpha values.
        beta_vals: Per-basin beta values.
        all_metrics: Dict of metric name → per-basin array (from compute_all).
        output_path: Destination file path.
    """
    m_cfg = cfg["model"]
    d_cfg = cfg["data"]
    p_cfg = cfg["periods"]

    model_desc = textwrap.dedent(f"""\
        MinLSTM — minimal Long Short-Term Memory (Feng et al., 2024)
        Architecture : {m_cfg['depth']} stacked MinLSTMBlock layers
                       hidden_dim={m_cfg['hidden_dim']}, dropout={m_cfg['dropout']}
                       output_dim={m_cfg['output_dim']}, output_len={m_cfg['output_len']}
        Inputs       : {len(d_cfg['forcing_vars'])} dynamic forcing(s): {', '.join(d_cfg['forcing_vars'])}
                       {len(d_cfg['attribute_vars'])} static attribute(s)
        Sequence len : {d_cfg['sequence_length']} days
        Train period : {p_cfg['train']['start']} – {p_cfg['train']['end']}
        Val period   : {p_cfg['val']['start']}   – {p_cfg['val']['end']}
        Eval period  : {p_cfg['eval']['start']}  – {p_cfg['eval']['end']}
        Optimizer    : Adam  lr={cfg['training']['learning_rate']}  wd={cfg['training']['weight_decay']}
    """)

    metric_labels = {
        "nse":       "NSE        (Nash-Sutcliffe Efficiency)",
        "log_nse":   "logNSE     (NSE on log-transformed flows)",
        "kge":       "KGE        (Kling-Gupta Efficiency)",
        "kge_ss":    "KGE_ss     (KGE Skill Score vs mean-flow)",
        "pbias":     "PBIAS      (Percent Bias, %)",
        "rmse":      "RMSE       (Root Mean Square Error)",
        "pearson_r": "Pearson r  (correlation)",
    }

    metric_blocks = []
    for key, label in metric_labels.items():
        if key in all_metrics:
            metric_blocks.append(_stats_block(label, all_metrics[key]))

    report = "\n".join([
        "=" * 60,
        "  minimalLSTM for MiniCamels Report",
        "=" * 60,
        "",
        "MODEL",
        "-----",
        model_desc,
        "",
        "EVALUATION PERIOD",
        "-----------------",
        f"  {p_cfg['eval']['start']} – {p_cfg['eval']['end']}",
        "",
        "ALL METRICS — PER-BASIN SUMMARY",
        "--------------------------------",
        "\n".join(metric_blocks),
        "",
        "KGE DECOMPOSITION",
        "------------------",
        _stats_block("Pearson r  (timing)", r_vals),
        "",
        _stats_block("alpha  (variability ratio  std_sim / std_obs)", alpha_vals),
        "",
        _stats_block("beta   (bias ratio  mean_sim / mean_obs)", beta_vals),
        "",
        "=" * 60,
    ])

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    click.echo(f"Eval report saved to {output_path}")

DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "config.yaml"

@click.command()
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--checkpoint", "-k",
    default=None,
    type=click.Path(),
    help="Path to model checkpoint (.pt). Defaults to outputs.dir/outputs.model from config.",
)
def evaluate(config: str, checkpoint: str | None) -> None:
    """Evaluate the trained model on the test period and write report + panel plot."""
    with open(config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    d_cfg = cfg["data"]
    p_cfg = cfg["periods"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    o_cfg = cfg.get("outputs", {})

    out_dir = Path(o_cfg.get("dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = checkpoint or str(out_dir / o_cfg.get("model", "best_model.pt"))
    eval_plot   = str(out_dir / o_cfg.get("eval_plot",   "eval_kge_panel.png"))
    eval_report = str(out_dir / o_cfg.get("eval_report", "eval_report.txt"))

    device = get_device()
    click.echo(f"Device: {device}")

    stats_path = str(out_dir / o_cfg.get("norm_stats", "norm_stats.pt"))
    click.echo(f"Loading normalization stats from {stats_path}...")
    stats = torch.load(stats_path, map_location="cpu")

    click.echo("Building eval dataset...")
    ds = load_camels()
    dataset_test = CamelsDataset(
        ds,
        start_date=p_cfg["eval"]["start"],
        end_date=p_cfg["eval"]["end"],
        sequence_length=d_cfg["sequence_length"],
        forcing_vars=d_cfg["forcing_vars"],
        attribute_vars=d_cfg["attribute_vars"],
        mean=stats["mean"],
        std=stats["std"],
        attr_mean=stats["attr_mean"],
        attr_std=stats["attr_std"],
    )

    click.echo(f"Loading checkpoint from {ckpt_path}...")
    model = MinLSTM(
        input_dim=dataset_test.n_features,
        hidden_dim=m_cfg["hidden_dim"],
        output_dim=m_cfg["output_dim"],
        output_len=m_cfg["output_len"],
        depth=m_cfg["depth"],
        dropout=m_cfg["dropout"],
    ).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    click.echo("Running per-basin inference...")
    basin_results = predict_per_basin(
        model, dataset_test,
        batch_size=t_cfg["batch_size"],
        device=device,
        output_len=m_cfg["output_len"],
    )

    # Compute per-basin KGE components (for plot decomposition)
    kge_vals, r_vals, alpha_vals, beta_vals = [], [], [], []
    for obs, sim in basin_results.values():
        k, r, a, b = kge_components(obs, sim)
        kge_vals.append(k)
        r_vals.append(r)
        alpha_vals.append(a)
        beta_vals.append(b)

    kge_arr   = np.array(kge_vals,   dtype=np.float32)
    r_arr     = np.array(r_vals,     dtype=np.float32)
    alpha_arr = np.array(alpha_vals, dtype=np.float32)
    beta_arr  = np.array(beta_vals,  dtype=np.float32)

    # Compute full metric suite for the report
    metrics = all_metrics_per_basin(basin_results)

    n_basins = len(basin_results)
    click.echo(f"Evaluated {n_basins} basins  |  median KGE: {float(np.nanmedian(kge_arr)):.4f}")

    plot_eval_panel(kge_arr, r_arr, alpha_arr, beta_arr, eval_plot)
    write_report(cfg, r_arr, alpha_arr, beta_arr, metrics, eval_report)


if __name__ == "__main__":
    evaluate()
