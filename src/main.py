"""CLI entry point for hwrs640-minLSTM."""

from pathlib import Path

import click
import yaml
from torch.utils.data import DataLoader

from data import CamelsDataset, load_camels
from eval import evaluate as run_evaluate
from model import MinLSTM
from train import train as run_train
from utils import get_device
from visualization import (
    list_basins,
    plot_attribute_histograms,
    plot_basin,
    plot_data_availability,
    plot_forcing_histograms,
)

# default config file
DEFAULT_CONFIG = Path(__file__).parent.parent / "configs" / "config.yaml"

@click.group()
def cli():
    """hwrs640-minLSTM: rainfall-runoff modelling with minLSTM."""

# training command

@cli.command()
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--debug", "-d",
    is_flag=True,
    help="Print debug messages.",
)
def train(config, debug):
    """Train the minLSTM model."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = get_device()
    click.echo(f"Device: {device}")

    d_cfg = cfg["data"]
    p_cfg = cfg["periods"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    ds = load_camels()

    click.echo("Building datasets...")
    dataset_train = CamelsDataset(
        ds,
        start_date=p_cfg["train"]["start"],
        end_date=p_cfg["train"]["end"],
        sequence_length=d_cfg["sequence_length"],
        forcing_vars=d_cfg["forcing_vars"],
        attribute_vars=d_cfg["attribute_vars"],
    )
    dataset_val = CamelsDataset(
        ds,
        start_date=p_cfg["val"]["start"],
        end_date=p_cfg["val"]["end"],
        sequence_length=d_cfg["sequence_length"],
        forcing_vars=d_cfg["forcing_vars"],
        attribute_vars=d_cfg["attribute_vars"],
        mean=dataset_train.mean,
        std=dataset_train.std,
        attr_mean=dataset_train.attr_mean,
        attr_std=dataset_train.attr_std,
    )
    dataset_test = CamelsDataset(
        ds,
        start_date=p_cfg["eval"]["start"],
        end_date=p_cfg["eval"]["end"],
        sequence_length=d_cfg["sequence_length"],
        forcing_vars=d_cfg["forcing_vars"],
        attribute_vars=d_cfg["attribute_vars"],
        mean=dataset_train.mean,
        std=dataset_train.std,
        attr_mean=dataset_train.attr_mean,
        attr_std=dataset_train.attr_std,
    )

    if debug:
        click.echo(f"Features ({dataset_train.n_features}): {dataset_train.feature_names}")

    dataloaders = {
        "train": DataLoader(dataset_train, batch_size=t_cfg["batch_size"], shuffle=True),
        "val":   DataLoader(dataset_val,   batch_size=t_cfg["batch_size"], shuffle=False),
        "test":  DataLoader(dataset_test,  batch_size=t_cfg["batch_size"], shuffle=False),
    }

    click.echo("Building the model...")

    model = MinLSTM(
        input_dim=dataset_train.n_features,
        hidden_dim=m_cfg["hidden_dim"],
        output_dim=m_cfg["output_dim"],
        output_len=m_cfg["output_len"],
        depth=m_cfg["depth"],
        dropout=m_cfg["dropout"],
    ).to(device)

    click.echo('Running the model...')

    run_train(model, dataloaders, cfg, device, debug)


# print basin ID and names

@cli.command()
def basins():
    """List all available basin IDs."""
    ds = load_camels()
    list_basins(ds)


# plot the forcings and streamflow for a given basin

@cli.command("plot-basin")
@click.argument("basin_id")
@click.option("--start", default="1980-10-01", show_default=True, help="Start date.")
@click.option("--end",   default="2010-09-30", show_default=True, help="End date.")
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(),
    help="Save figure to this path instead of displaying it.",
)
def plot_basin_cmd(basin_id, start, end, output):
    """Plot raw forcings and streamflow for BASIN_ID."""
    ds = load_camels()
    plot_basin(ds, basin_id, start_date=start, end_date=end, output_path=output)


@cli.command("plot-forcings")
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(),
    help="Save figure to this path instead of displaying it.",
)
def plot_forcings_cmd(config, output):
    """Plot histograms of forcing variables for the training period."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = load_camels()
    basin_ids = ds.basins()["basin_id"].tolist()
    p_cfg = cfg["periods"]["train"]
    plot_forcing_histograms(
        ds,
        basin_ids=basin_ids,
        start_date=p_cfg["start"],
        end_date=p_cfg["end"],
        forcing_vars=cfg["data"]["forcing_vars"],
        output_path=output,
    )


@cli.command("plot-attributes")
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(),
    help="Save figure to this path instead of displaying it.",
)
def plot_attributes_cmd(config, output):
    """Plot histograms of static catchment attributes."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    ds = load_camels()
    plot_attribute_histograms(
        ds,
        attribute_vars=cfg["data"]["attribute_vars"],
        output_path=output,
    )


@cli.command("plot-availability")
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--output", "-o",
    default=None,
    type=click.Path(),
    help="Save figure to this path instead of displaying it.",
)
def plot_availability_cmd(config, output):
    """Plot streamflow data availability heatmap across basins and years."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p_cfg = cfg["periods"]
    periods = {
        "train": (p_cfg["train"]["start"], p_cfg["train"]["end"]),
        "val":   (p_cfg["val"]["start"],   p_cfg["val"]["end"]),
        "eval":  (p_cfg["eval"]["start"],  p_cfg["eval"]["end"]),
    }
    ds = load_camels()
    plot_data_availability(ds, periods, output_path=output)


@cli.command("evaluate")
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
@click.pass_context
def evaluate_cmd(ctx, config, checkpoint):
    """Evaluate the trained model on the test period."""
    ctx.invoke(run_evaluate, config=config, checkpoint=checkpoint)


@cli.command("im-lazy")
@click.option(
    "--config", "-c",
    default=str(DEFAULT_CONFIG),
    show_default=True,
    type=click.Path(exists=True),
    help="Path to config YAML.",
)
@click.option(
    "--debug", "-d",
    is_flag=True,
    help="Print debug messages during training.",
)
@click.pass_context
def im_lazy(ctx, config, debug):
    """Run everything: data visualizations, training, and evaluation."""
    with open(config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    o_cfg = cfg.get("outputs", {})
    out_dir = Path(o_cfg.get("dir", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)

    click.echo("=== [1/5] Forcing histograms ===")
    ctx.invoke(plot_forcings_cmd, config=config,
               output=str(out_dir / o_cfg.get("forcing_hist", "forcing_hist.png")))

    click.echo("=== [2/5] Attribute histograms ===")
    ctx.invoke(plot_attributes_cmd, config=config,
               output=str(out_dir / o_cfg.get("attr_hist", "attr_hist.png")))

    click.echo("=== [3/5] Data availability heatmap ===")
    ctx.invoke(plot_availability_cmd, config=config,
               output=str(out_dir / o_cfg.get("availability_plot", "data_availability.png")))

    click.echo("=== [4/5] Training ===")
    ctx.invoke(train, config=config, debug=debug)

    click.echo("=== [5/5] Evaluation ===")
    ctx.invoke(evaluate_cmd, config=config, checkpoint=None)

    click.echo("=== Done ===")


if __name__ == "__main__":
    cli()
