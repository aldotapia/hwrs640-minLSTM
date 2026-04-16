"""CAMELS dataset loading and PyTorch Dataset wrapper for hwrs640-minLSTM."""

import numpy as np
import pandas as pd
import torch
from minicamels import MiniCamels
from torch.utils.data import Dataset


def load_camels() -> MiniCamels:
    """Load and return the MiniCamels dataset."""
    return MiniCamels()


class CamelsDataset(Dataset):
    """Dataset class for the MiniCamels dataset."""

    def __init__(
        self,
        ds: MiniCamels,
        start_date: str = "1980-10-01",
        end_date: str = "2010-09-30",
        sequence_length: int = 365,
        forcing_vars: list[str] | None = None,
        attribute_vars: list[str] | None = None,
        mean: torch.Tensor | None = None,
        std: torch.Tensor | None = None,
        attr_mean: torch.Tensor | None = None,
        attr_std: torch.Tensor | None = None,
    ):
        self.ds = ds
        _all_attrs = ds.attributes()
        self.basin_ids = ds.basins()["basin_id"].to_list()
        self.sequence_length = sequence_length

        # Filter attribute columns to those requested in config
        self.attrs = _all_attrs[attribute_vars] if attribute_vars is not None else _all_attrs

        try:
            self.start = pd.to_datetime(start_date) - pd.Timedelta(days=sequence_length - 1)
        except Exception as exc:
            print(f"Date error (out of bounds): {exc}")
            raise

        self.end = pd.to_datetime(end_date)
        self.id_len = len(self.basin_ids)
        self.date_len = ((self.end - self.start).days + 1) - self.sequence_length

        # Resolve forcing variable names and their indices once at init
        _sample = ds.get_forcings(self.basin_ids[0], self.start, self.start)
        _all_forcing_vars: list[str] = _sample.to_array().coords["variable"].values.tolist()
        self._forcing_names: list[str] = forcing_vars if forcing_vars is not None else _all_forcing_vars
        self._forcing_indices: list[int] = [_all_forcing_vars.index(v) for v in self._forcing_names]

        # Pre-load all data into memory to avoid lagging on training.
        self._forcings:   dict[str, np.ndarray] = {}
        self._streamflow: dict[str, np.ndarray] = {}
        self._load_data(ds)

        # Build index of valid
        self._valid_indices: list[tuple[int, int]] = self._build_valid_indices()
        self.len = len(self._valid_indices)

        if mean is None or std is None:
            self._mean, self._std = self._compute_stats()
        else:
            self._mean = mean
            self._std = std

        if attr_mean is None or attr_std is None:
            self._attr_mean, self._attr_std = self._compute_attr_stats()
        else:
            self._attr_mean = attr_mean
            self._attr_std = attr_std

    def _load_data(self, ds: MiniCamels) -> None:
        """Read every basin's forcings and streamflow once and cache in RAM for speeding up training."""
        for basin_id in self.basin_ids:
            raw = ds.get_forcings(basin_id, self.start, self.end)
            arr = raw.to_array().values[self._forcing_indices, :].T  # (n_days, n_forcing)
            self._forcings[basin_id] = arr.astype(np.float32)

            y = ds.get_streamflow(basin_id, self.start, self.end)
            self._streamflow[basin_id] = y.values.astype(np.float32)

    def _build_valid_indices(self) -> list[tuple[int, int]]:
        """Return all (id_idx, date_idx) pairs where:
        - the last streamflow value in the window (the prediction target) is not NaN, and
        - the full forcing sequence contains no NaN values.
        """
        valid = []
        for id_idx, basin_id in enumerate(self.basin_ids):
            q = self._streamflow[basin_id]
            x = self._forcings[basin_id]
            for date_idx in range(self.date_len):
                target_idx = date_idx + self.sequence_length - 1
                sl = slice(date_idx, date_idx + self.sequence_length)
                if not (np.isnan(q[target_idx]) or np.isnan(x[sl]).any()):
                    valid.append((id_idx, date_idx))
        return valid

    def _compute_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-variable mean and std of forcings across all basins and the dataset period."""
        all_values = np.concatenate(
            [v.T for v in self._forcings.values()], axis=1   # (n_forcing, total_days)
        )
        mean = torch.tensor(all_values.mean(axis=1), dtype=torch.float32)
        std  = torch.tensor(all_values.std(axis=1),  dtype=torch.float32)
        return mean, std

    def _compute_attr_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-attribute mean and std across all basins."""
        values = self.attrs.values.astype(np.float32)            # (n_basins, n_attrs)
        mean = torch.tensor(values.mean(axis=0), dtype=torch.float32)
        std  = torch.tensor(values.std(axis=0),  dtype=torch.float32)
        return mean, std

    def restrict_to_basin(self, basin_id: str) -> None:
        """Temporarily restrict the dataset to a single basin and rebuild valid indices."""
        self.basin_ids = [basin_id]
        self.id_len = 1
        self._valid_indices = self._build_valid_indices()
        self.len = len(self._valid_indices)

    def restore_basins(self, basin_ids: list[str], id_len: int,
                       valid_indices: list[tuple[int, int]]) -> None:
        """Restore the dataset to a previously saved set of basins and valid indices."""
        self.basin_ids = basin_ids
        self.id_len = id_len
        self._valid_indices = valid_indices
        self.len = len(self._valid_indices)

    @property
    def valid_indices(self) -> list[tuple[int, int]]:
        """Current list of valid (basin_idx, date_idx) sample pairs."""
        return self._valid_indices

    @property
    def mean(self) -> torch.Tensor:
        """Per-variable forcing mean computed from the training split."""
        return self._mean

    @property
    def std(self) -> torch.Tensor:
        """Per-variable forcing standard deviation computed from the training split."""
        return self._std

    @property
    def attr_mean(self) -> torch.Tensor:
        """Per-attribute mean across all basins."""
        return self._attr_mean

    @property
    def attr_std(self) -> torch.Tensor:
        """Per-attribute standard deviation across all basins."""
        return self._attr_std

    @property
    def feature_names(self) -> list[str]:
        """All X column names in order: dynamic forcings then static attributes."""
        return self._forcing_names + self.attrs.columns.tolist()

    @property
    def n_features(self) -> int:
        """Total number of input features (forcings + attributes)."""
        return len(self.feature_names)

    def __len__(self) -> int:
        return self.len

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        id_idx, date_idx = self._valid_indices[idx]
        basin_id = self.basin_ids[id_idx]

        # Pure in-memory slicing — no disk I/O
        x_raw = self._forcings[basin_id][date_idx: date_idx + self.sequence_length]
        y_raw = self._streamflow[basin_id][date_idx: date_idx + self.sequence_length]

        x_tensor = torch.from_numpy(x_raw.copy())
        x_tensor = (x_tensor - self._mean) / (self._std + 1e-8)

        # Static catchment attributes: normalize, tile, concatenate
        xat = self.attrs.loc[basin_id].values.astype(np.float32)
        xat_tensor = torch.tensor(xat)
        xat_tensor = (xat_tensor - self._attr_mean) / (self._attr_std + 1e-8)
        xat_tensor = xat_tensor.unsqueeze(0).expand(self.sequence_length, -1)

        x_tensor = torch.cat([x_tensor, xat_tensor], dim=1)

        return x_tensor, torch.from_numpy(y_raw.copy())
