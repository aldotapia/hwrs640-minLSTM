"""MinLSTM model implementation for hwrs640-minLSTM."""

import torch
import torch.nn.functional as F
from torch import nn


class MinLSTMBlock(nn.Module):
    """
    Single MinLSTM layer from "Were RNNs All We Needed?"

    Args:
        dim: The number of input features.
        dim_inner: The number of inner features.
        output_len: The length of the output.
        activation: The activation function to use.

    Returns:
        The output of the layer.
    """

    def __init__(self, dim: int, dim_inner: int, output_len: int | None = 1, activation=None):
        super().__init__()
        # One projection for all three components: forget gate, input gate, candidate
        self.to_fiz = nn.Linear(dim, dim_inner * 3, bias=False)
        self.output_len = output_len
        self.act = activation

    def parallel_scan_log(self, log_coeffs: torch.Tensor, log_values: torch.Tensor) -> torch.Tensor:
        """
        Computes the log-space parallel prefix-sum scan (h_0 = 0 implicit).
        # log_coeffs: (batch_size, seq_len, input_size)
        # log_values: (batch_size, seq_len, input_size)

        Args:
            log_coeffs: The log coefficients.
            log_values: The log values.

        Returns:
            The output of the layer.
        """
        a_star = log_coeffs.cumsum(dim=1)
        log_h0_plus_b_star = (log_values - a_star).logcumsumexp(dim=1)
        log_h = a_star + log_h0_plus_b_star
        return log_h.exp()

    def g(self, x: torch.Tensor) -> torch.Tensor:
        """
        The g function.

        Args:
            x: The input tensor.

        Returns:
            The output of the g function.
        """
        return torch.where(x >= 0, x + 0.5, x.sigmoid())

    def log_g(self, x: torch.Tensor) -> torch.Tensor:
        """
        The log of the g function.

        Args:
            x: The input tensor.

        Returns:
            The output of the log of the g function.
        """
        return torch.where(x >= 0, (F.relu(x) + 0.5).log(), -F.softplus(-x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Implementation for parallel mode training (h_0 = 0 implicitly).

        Args:
            x: The input tensor.

        Returns:
            The output of the layer.
        """
        # x: (batch_size, seq_len, input_size)
        if self.output_len is None:
            self.output_len = x.shape[1]

        f_raw, i_raw, z = self.to_fiz(x).chunk(3, dim=-1)

        diff = F.softplus(-f_raw) - F.softplus(-i_raw)
        log_f = -F.softplus(diff)
        log_i = -F.softplus(-diff)

        log_tilde_h = self.log_g(z)
        log_values = log_i + log_tilde_h

        out = self.parallel_scan_log(log_f, log_values)
        out = out[:, -self.output_len:, :]
        if self.act is not None:
            out = self.act(out)
        return out


class MinLSTM(nn.Module):
    """
    Stacked MinLSTM cells with GELU activations between blocks and a
    dropout-linear readout followed by ReLU to enforce non-negative flows.

    Args:
        input_dim: The number of input features.
        hidden_dim: The number of hidden features.
        output_dim: The number of output features.
        output_len: The length of the output.
        depth: The number of layers.
        dropout: The dropout rate.

    Returns:
        The output of the model.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        output_len: int,
        depth: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        act = nn.GELU()
        # Only the last MinLSTMBlock truncates to output_len; all others pass the full sequence.
        # For depth=1 the single block must truncate, so first_output_len = output_len.
        first_output_len = output_len if depth == 1 else None
        self.model = nn.Sequential(
            MinLSTMBlock(input_dim, hidden_dim, output_len=first_output_len, activation=act),
            *[
                MinLSTMBlock(
                    hidden_dim,
                    hidden_dim,
                    output_len=None if _ < depth - 2 else output_len,
                    activation=act,
                )
                for _ in range(depth - 1)
            ],
            nn.Dropout(dropout),
            nn.Linear(in_features=hidden_dim, out_features=output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through all stacked MinLSTM blocks and the linear head.

        Args:
            x: Input tensor of shape (batch, seq_len, n_features).

        Returns:
            Output tensor of shape (batch, output_len, output_dim).
        """
        return self.model(x)
