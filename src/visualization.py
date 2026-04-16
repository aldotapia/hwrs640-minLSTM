"""Plotting helpers for hwrs640-minLSTM."""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from minicamels import MiniCamels

# color palette from https://coolors.co/palette/8ecae6-219ebc-023047-ffb703-fb8500
_TRAIN_COLOR = "#8ECAE6"
_VAL_COLOR   = "#219EBC"
_TEST_COLOR  = "#023047"
_KGE_COLOR   = "#023047"
_KGE_BENCHMARK = 1.0 - np.sqrt(2.0)

_ATTR_COLORS = [
    "#8ecae6", "#219ebc", "#023047", "#ffb703", "#fb8500",
    "#6a994e", "#a7c957", "#bc4749", "#606c38", "#dda15e",
]

_PERIOD_COLORS: dict[str, str] = {
    "train": _TRAIN_COLOR,
    "val":   _VAL_COLOR,
    "eval":  _TEST_COLOR,
}

_FORCING_META: dict[str, tuple[str, str]] = {
    "prcp": ("Precipitation (mm/day)", "#8ecae6"),
    "tmax": ("T max (°C)", "#219ebc"),
    "tmin": ("T min (°C)", "#023047"),
    "srad": ("Solar radiation (W/m²)", "#ffb703"),
    "vp": ("Vapor pressure (Pa)", "#fb8500"),
}
_Q_COLOR = "dodgerblue"


def plot_forcing_histograms(
    ds: MiniCamels,
    basin_ids: list[str],
    start_date: str,
    end_date: str,
    forcing_vars: list[str],
    output_path: str | None = None,
) -> None:
    """
    Plot histograms of forcing variables across all basins for a given period.

    Args:
        ds: MiniCamels dataset instance
        basin_ids: List of basin identifiers to include
        start_date: Start date of the period (YYYY-MM-DD)
        end_date: End date of the period (YYYY-MM-DD)
        forcing_vars: List of forcing variable names to plot
        output_path: If given, save the figure to this path instead of showing it
    """
    start = pd.to_datetime(start_date)
    end   = pd.to_datetime(end_date)

    data: dict[str, list] = {v: [] for v in forcing_vars}
    for basin_id in basin_ids:
        forcings = ds.get_forcings(basin_id, start, end).to_array()
        all_vars: list[str] = forcings.coords["variable"].values.tolist()
        for var in forcing_vars:
            if var in all_vars:
                data[var].append(forcings.sel(variable=var).values.ravel())

    n = len(forcing_vars)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), constrained_layout=True)
    axes_flat = [axes] if n == 1 else (axes.ravel() if hasattr(axes, "ravel") else list(axes))

    for ax, var in zip(axes_flat, forcing_vars):
        values = data[var]
        if not values:
            ax.set_visible(False)
            continue
        combined = pd.concat([pd.Series(v) for v in values], ignore_index=True).dropna()
        label, color = _FORCING_META.get(var, (var, "#7f7f7f"))
        ax.hist(combined, bins=50, color=color, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(label, fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_title(var, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle(f"Forcing distributions  ({start_date} – {end_date})", fontsize=12, fontweight="bold")

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {output_path}")
    else:
        plt.show()


def plot_attribute_histograms(
    ds: MiniCamels,
    attribute_vars: list[str],
    output_path: str | None = None,
) -> None:
    """
    Plot histograms of static catchment attributes across all basins.

    Args:
        ds: MiniCamels dataset instance
        attribute_vars: List of attribute column names to plot
        output_path: If given, save the figure to this path instead of showing it
    """
    attrs = ds.attributes()
    cols  = [c for c in attribute_vars if c in attrs.columns]

    n = len(cols)
    ncols = min(3, n)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), constrained_layout=True)
    axes_flat = [axes] if n == 1 else (axes.ravel() if hasattr(axes, "ravel") else list(axes))

    for i, (ax, col) in enumerate(zip(axes_flat, cols)):
        values = attrs[col].dropna()
        color = _ATTR_COLORS[i % len(_ATTR_COLORS)]
        ax.hist(values, bins=30, color=color, edgecolor="white", linewidth=0.3)
        ax.set_xlabel(col, fontsize=9)
        ax.set_ylabel("Count", fontsize=9)
        ax.set_title(col, fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    for ax in axes_flat[n:]:
        ax.set_visible(False)

    fig.suptitle("Static attribute distributions", fontsize=12, fontweight="bold")

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {output_path}")
    else:
        plt.show()


def plot_loss_history(history: pd.DataFrame, output_path: str) -> None:
    """
    Plot training and validation loss curves from a history DataFrame.

    Args:
        history: DataFrame with columns ``epoch``, ``train_loss``, ``val_loss``.
        output_path: File path to save the figure (PNG/PDF/SVG).
    """
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(history["epoch"], history["train_loss"], color=_TRAIN_COLOR,
            linewidth=1.5, label="Train loss")
    ax.plot(history["epoch"], history["val_loss"],   color=_VAL_COLOR,
            linewidth=1.5, label="Val loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.grid(linestyle=":", alpha=0.4)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_kge_history(history: pd.DataFrame, output_path: str) -> None:
    """
    Plot KGE curve from a history DataFrame.

    Args:
        history: DataFrame with columns ``epoch`` and ``kge``.
        output_path: File path to save the figure (PNG/PDF/SVG).
    """
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    ax.plot(history["epoch"], history["kge"], color=_KGE_COLOR,
            linewidth=1.5, label="KGE (val)")
    ax.axhline(_KGE_BENCHMARK, color="gray", linewidth=0.8, linestyle="--",
               label="KGE = -0.41 (mean-flow benchmark)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("KGE")
    ax.set_title("Kling-Gupta Efficiency on validation set")
    ax.legend()
    ax.grid(linestyle=":", alpha=0.4)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def list_basins(ds: MiniCamels) -> None:
    """Print all available basin IDs and names to stdout.

    Args:
        ds: MiniCamels dataset instance

    Returns:
        None
    """
    basins = ds.basins()
    id_col   = "basin_id"
    name_col = "basin_name" if "basin_name" in basins.columns else None

    click_width = max(len(str(b)) for b in basins[id_col])
    header = f"{'ID':<{click_width}}"
    if name_col:
        header += f"  {'Name'}"
    print(header)
    print("-" * (len(header) + 20))
    for _, row in basins.iterrows():
        line = f"{row[id_col]:<{click_width}}"
        if name_col:
            line += f"  {row[name_col]}"
        print(line)


def plot_basin(
    ds: MiniCamels,
    basin_id: str,
    start_date: str = "1980-10-01",
    end_date: str = "2010-09-30",
    output_path: str | None = None,
) -> None:
    """
    Plot raw forcings and streamflow time series for a given basin.

    Args:
        ds: MiniCamels dataset instance
        basin_id: CAMELS basin identifier (e.g. '01013500')
        start_date: first date of the plot window
        end_date: last date of the plot window
        output_path: if given, save the figure to this path instead of showing it

    Returns:
        None
    """
    start = pd.to_datetime(start_date)
    end   = pd.to_datetime(end_date)

    forcings   = ds.get_forcings(basin_id, start, end).to_array()
    streamflow = ds.get_streamflow(basin_id, start, end)

    all_vars: list[str] = forcings.coords["variable"].values.tolist()
    plot_vars = [v for v in _FORCING_META if v in all_vars] + \
                [v for v in all_vars if v not in _FORCING_META]

    n_panels = len(plot_vars) + 1            # forcings + streamflow
    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(14, 2.5 * n_panels),
        sharex=True,
        constrained_layout=True,
    )

    time = forcings.coords["time"].values

    for ax, var in zip(axes[:-1], plot_vars):
        values = forcings.sel(variable=var).values
        label, color = _FORCING_META.get(var, (var, "#7f7f7f"))
        ax.plot(time, values, color=color, linewidth=0.8)
        ax.set_ylabel(label, fontsize=9)
        ax.grid(axis="x", linestyle=":", alpha=0.4)

    # Streamflow panel
    axes[-1].plot(streamflow.coords["time"].values, streamflow.values, color=_Q_COLOR, linewidth=0.8)
    axes[-1].set_ylabel("Streamflow (mm/day)", fontsize=9)
    axes[-1].grid(axis="x", linestyle=":", alpha=0.4)

    # X-axis formatting on the bottom panel only (sharex handles the rest)
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(5))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[-1].xaxis.set_minor_locator(mdates.YearLocator())

    attrs = ds.attributes()
    basin_name = ""
    if "basin_name" in attrs.columns and basin_id in attrs.index:
        basin_name = f" – {attrs.loc[basin_id, 'basin_name']}"
    fig.suptitle(f"Basin {basin_id}{basin_name}", fontsize=12, fontweight="bold")

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Figure saved to {output_path}")
    else:
        plt.show()


def plot_data_availability(
    ds: MiniCamels,
    periods: dict[str, tuple[str, str]],
    output_path: str | None = None,
) -> None:
    """
    Three-panel heatmap of fractional streamflow data availability per basin per year,
    one panel per split (train / val / eval).

    Each cell shows the fraction of non-NaN streamflow days in that calendar year
    for that basin.

    Args:
        ds: MiniCamels dataset instance.
        periods: Dict mapping split name → (start_date, end_date) strings.
                 Expected keys: "train", "val", "eval".
        output_path: If given, save figure here; otherwise show interactively.
    """
    basin_ids = ds.basins()["basin_id"].tolist()

    # Pre-load all streamflow data once across the full span
    all_starts = [pd.to_datetime(v[0]) for v in periods.values()]
    all_ends   = [pd.to_datetime(v[1]) for v in periods.values()]
    global_start = min(all_starts)
    global_end   = max(all_ends)

    series: dict[str, pd.Series] = {}
    for basin_id in basin_ids:
        q = ds.get_streamflow(basin_id, global_start, global_end)
        series[basin_id] = pd.Series(
            q.values, index=pd.to_datetime(q.coords["time"].values)
        )

    n_splits = len(periods)
    panel_height = max(4, len(basin_ids) * 0.18)
    fig, axes = plt.subplots(
        1, n_splits,
        figsize=(sum(
            max(3, (pd.to_datetime(end).year - pd.to_datetime(start).year + 1) * 0.45)
            for _, (start, end) in periods.items()
        ), panel_height),
        constrained_layout=True,
    )
    if n_splits == 1:
        axes = [axes]

    for ax, (split, (start_str, end_str)) in zip(axes, periods.items()):
        t0 = pd.to_datetime(start_str)
        t1 = pd.to_datetime(end_str)
        years = list(range(t0.year, t1.year + 1))

        matrix = np.full((len(basin_ids), len(years)), np.nan)
        for i, basin_id in enumerate(basin_ids):
            ser = series[basin_id]
            for j, yr in enumerate(years):
                yr_data = ser[ser.index.year == yr]
                if len(yr_data) == 0:
                    continue
                matrix[i, j] = (~np.isnan(yr_data.values)).mean()

        color = _PERIOD_COLORS.get(split, "gray")
        im = ax.imshow(
            matrix,
            aspect="auto",
            interpolation="nearest",
            cmap="jet_r",
            vmin=0.0,
            vmax=1.0,
            origin="upper",
        )

        ax.set_xticks(range(len(years)))
        ax.set_xticklabels(
            [str(y) if y % 5 == 0 or len(years) <= 10 else "" for y in years],
            fontsize=8, rotation=45, ha="right",
        )
        ax.set_yticks(range(len(basin_ids)))
        ax.set_yticklabels(basin_ids, fontsize=6)
        ax.set_xlabel("Year", fontsize=9)
        ax.set_ylabel("Basin ID", fontsize=9)
        ax.set_title(split, fontsize=11, fontweight="bold", color=color)

        cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
        cbar.set_label("Fraction valid", fontsize=8)
        cbar.ax.tick_params(labelsize=7)

    fig.suptitle("Streamflow data availability (fraction of valid days per year)",
                 fontsize=12, fontweight="bold")

    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Figure saved to {output_path}")
    else:
        plt.show()
