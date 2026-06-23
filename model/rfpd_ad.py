import torch
import torch.nn as nn


def build_activation(name):
    key = str(name).strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


class _PredictionBranch(nn.Module):
    """One bank of full-variable 2D large kernels."""

    def __init__(
        self,
        input_dim,
        pred_len,
        out_channels,
        sample_points,
        activation="relu",
        dropout=0.0,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.pred_len = int(pred_len)
        self.out_channels = int(out_channels)
        self.sample_points = int(sample_points)

        # The two branches receive already-selected [N, M] views.  Therefore
        # both kernels contain exactly N temporal weights; dilation controls
        # which source points form the sparse view, not how many weights exist.
        self.conv = nn.Conv2d(
            in_channels=1,
            out_channels=self.out_channels,
            kernel_size=(self.sample_points, self.input_dim),
        )
        self.activation = build_activation(activation)
        self.dropout = nn.Dropout(float(dropout))
        self.head = nn.Linear(self.out_channels, self.pred_len * self.input_dim)

    def forward(self, sampled_view):
        features = self.conv(sampled_view.unsqueeze(1))
        features = self.activation(features)
        features = self.dropout(features)
        features = torch.flatten(features, start_dim=1)
        prediction = self.head(features)
        return prediction.reshape(sampled_view.size(0), self.pred_len, self.input_dim)


class DenseLargeKernelBranch(_PredictionBranch):
    pass


class DilatedLargeKernelBranch(_PredictionBranch):
    pass


class RFPDAD(nn.Module):
    """RFPD-AD with equal-count dense and dilated temporal sampling.

    ``sample_points=N`` has one unambiguous meaning: the dense branch takes the
    latest N consecutive time points, while the dilated branch takes N points
    spaced ``dilation_t`` steps apart.  Each point contains all M variables.
    The two kernel banks may contain different numbers of kernels through
    ``dense_channels=m`` and ``dilated_channels=n``.
    """

    def __init__(
        self,
        input_dim,
        history_len,
        sample_points,
        pred_len=1,
        dense_channels=64,
        dilated_channels=64,
        dilation_t=2,
        mask_ratio=0.2,
        dropout=0.1,
        activation="relu",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.history_len = int(history_len)
        self.sample_points = int(sample_points)
        self.pred_len = int(pred_len)
        self.dense_channels = int(dense_channels)
        self.dilated_channels = int(dilated_channels)
        self.dilation_t = int(dilation_t)
        self.mask_ratio = float(mask_ratio)

        self._validate_config()

        dense_indices = torch.arange(
            self.history_len - self.sample_points,
            self.history_len,
            dtype=torch.long,
        )
        dilated_indices = (
            self.history_len
            - 1
            - torch.arange(self.sample_points - 1, -1, -1, dtype=torch.long)
            * self.dilation_t
        )
        self.register_buffer("dense_indices", dense_indices, persistent=False)
        self.register_buffer("dilated_indices", dilated_indices, persistent=False)
        self.last_point_mask = None
        self.last_temporal_mask = None  # compatibility alias

        self.dense_branch = DenseLargeKernelBranch(
            input_dim=self.input_dim,
            pred_len=self.pred_len,
            out_channels=self.dense_channels,
            sample_points=self.sample_points,
            activation=activation,
            dropout=dropout,
        )
        self.dilated_branch = DilatedLargeKernelBranch(
            input_dim=self.input_dim,
            pred_len=self.pred_len,
            out_channels=self.dilated_channels,
            sample_points=self.sample_points,
            activation=activation,
            dropout=dropout,
        )

    @property
    def dilated_effective_kernel_t(self):
        return (self.sample_points - 1) * self.dilation_t + 1

    @property
    def masked_points(self):
        total_points = self.sample_points * self.input_dim
        # Keep at least one observed variable in every time row.  This makes
        # the corruption genuinely point-wise instead of accidentally turning
        # back into full time-step dropout.
        mask_capacity = self.sample_points * max(0, self.input_dim - 1)
        if self.mask_ratio <= 0.0 or mask_capacity == 0:
            return 0
        count = int(round(total_points * self.mask_ratio))
        return min(mask_capacity, max(1, count))

    def _validate_config(self):
        if self.input_dim <= 0:
            raise ValueError("input_dim must be > 0")
        if self.history_len <= 0:
            raise ValueError("history_len must be > 0")
        if self.sample_points <= 0:
            raise ValueError("sample_points must be > 0")
        if self.pred_len <= 0:
            raise ValueError("pred_len must be > 0")
        if self.dense_channels <= 0:
            raise ValueError("dense_channels (m) must be > 0")
        if self.dilated_channels <= 0:
            raise ValueError("dilated_channels (n) must be > 0")
        if self.dilation_t <= 0:
            raise ValueError("dilation_t must be > 0")
        if not 0.0 <= self.mask_ratio < 1.0:
            raise ValueError("mask_ratio must satisfy 0 <= mask_ratio < 1")
        if self.sample_points > self.history_len:
            raise ValueError(
                f"sample_points={self.sample_points} exceeds history_len={self.history_len}"
            )
        required = self.dilated_effective_kernel_t
        if required > self.history_len:
            raise ValueError(
                f"N={self.sample_points} with dilation_t={self.dilation_t} needs "
                f"history_len>={required}, got {self.history_len}"
            )

    def _validate_history(self, history):
        if history.dim() != 3:
            raise ValueError(f"RFPDAD expects history [B,L,M], got {tuple(history.shape)}")
        if int(history.size(1)) != self.history_len:
            raise ValueError(f"Expected history length {self.history_len}, got {int(history.size(1))}")
        if int(history.size(2)) != self.input_dim:
            raise ValueError(f"Expected input_dim {self.input_dim}, got {int(history.size(2))}")

    def _sample_point_mask(self, batch_size, device):
        count = self.masked_points
        if count == 0:
            return None

        # Randomly protect one variable in each time row, then sample Omega_i
        # from the remaining (time, variable) positions.  The resulting mask
        # has shape [B, N, M] and never removes a complete M-variable row.
        protected_variables = torch.randint(
            self.input_dim,
            (batch_size, self.sample_points, 1),
            device=device,
        )
        protected = torch.zeros(
            batch_size,
            self.sample_points,
            self.input_dim,
            dtype=torch.bool,
            device=device,
        )
        protected.scatter_(2, protected_variables, True)

        random_scores = torch.rand_like(protected, dtype=torch.float32)
        random_scores = random_scores.masked_fill(protected, float("inf"))
        selected = random_scores.flatten(start_dim=1).argsort(dim=1)[:, :count]
        mask = torch.zeros_like(random_scores, dtype=torch.bool).flatten(start_dim=1)
        mask.scatter_(1, selected, True)
        return mask.reshape(batch_size, self.sample_points, self.input_dim)

    def select_views(self, history, apply_mask=None):
        """Return the exact dense/sparse N-point views consumed by the kernels."""
        self._validate_history(history)
        dense_view = history.index_select(1, self.dense_indices)
        dilated_view = history.index_select(1, self.dilated_indices)

        if apply_mask is None:
            apply_mask = self.training
        point_mask = None
        if apply_mask and self.mask_ratio > 0.0:
            point_mask = self._sample_point_mask(history.size(0), history.device)
            if point_mask is not None:
                # Omega_i is a subset of the N x M time-variable grid.  The
                # same relative positions are hidden in both sampled views.
                dense_view = dense_view.masked_fill(point_mask, 0.0)
                dilated_view = dilated_view.masked_fill(point_mask, 0.0)

        self.last_point_mask = point_mask.detach() if point_mask is not None else None
        self.last_temporal_mask = self.last_point_mask
        return dense_view, dilated_view

    def forward(self, history):
        dense_view, dilated_view = self.select_views(history)
        pred_dense = self.dense_branch(dense_view)
        pred_dilated = self.dilated_branch(dilated_view)
        return pred_dense, pred_dilated
