import torch
import torch.nn as nn


class FlattenPointwiseViewEncoder(nn.Module):
    """
    Last-point flatten local-window encoder.

    Input:
        [B, >=L, M]

    Output:
        [B, M, 2C] or [B, M, 3C] when the half-context branch is enabled.
    """

    def __init__(
        self,
        num_variables: int,
        embed_dim: int = 128,
        history_len: int = 20,
        dropout: float = 0.0,
        activation: str = "relu",
        conv_channels: int = 0,
        use_half_context: bool = False,
    ):
        super().__init__()
        self.num_variables = int(num_variables)
        self.history_len = int(history_len)
        if self.num_variables <= 0:
            raise ValueError("num_variables must be > 0")
        if self.history_len <= 0:
            raise ValueError("history_len must be > 0")

        configured_channels = int(conv_channels)
        self.conv_channels = (
            configured_channels if configured_channels > 0 else max(1, int(embed_dim) // 2)
        )
        self.use_half_context = bool(use_half_context)
        self.flat_len = self.num_variables * self.history_len
        self.half_flat_len = max(1, self.flat_len // 2)
        self.flat_context_conv = nn.Conv1d(
            in_channels=1,
            out_channels=self.conv_channels,
            kernel_size=self.flat_len,
            bias=False,
        )
        self.half_context_conv = None
        if self.use_half_context:
            self.half_context_conv = nn.Conv1d(
                in_channels=1,
                out_channels=self.conv_channels,
                kernel_size=self.half_flat_len,
                bias=False,
            )
        self.variable_dilated_conv = nn.Conv1d(
            in_channels=1,
            out_channels=self.conv_channels,
            kernel_size=self.history_len,
            dilation=self.num_variables,
            bias=False,
        )
        self.output_dim = (2 + int(self.use_half_context)) * self.conv_channels

        del activation
        self.dropout = nn.Dropout(float(dropout))
        self._init_weights()

    def _init_weights(self):
        modules = [self.flat_context_conv, self.variable_dilated_conv]
        if self.half_context_conv is not None:
            modules.append(self.half_context_conv)
        for module in modules:
            nn.init.normal_(module.weight, mean=0.0, std=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _validate_input(self, x: torch.Tensor):
        if x.dim() != 3:
            raise ValueError(f"FlattenPointwiseViewEncoder expects [B,L,M], got {tuple(x.shape)}")
        available_flat_len = int(x.size(1)) * self.num_variables
        required_flat_len = self.flat_len + self.num_variables - 1
        if available_flat_len < required_flat_len:
            raise ValueError(
                "FlattenPointwiseViewEncoder needs enough rows to take one "
                f"L*M window ending at each target variable point: need flat length "
                f"{required_flat_len}, got {available_flat_len} "
                f"(sequence length {int(x.size(1))}, M={self.num_variables})."
            )
        if int(x.size(2)) != self.num_variables:
            raise ValueError(f"Expected M={self.num_variables}, got M={int(x.size(2))}")

    def _flatten_features(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = int(x.size(0))
        x_flat = x.contiguous().reshape(batch_size, 1, -1)
        x_flat = torch.flip(x_flat, dims=(-1,))

        full_context = self.flat_context_conv(x_flat)[..., : self.num_variables]
        full_context = full_context.transpose(1, 2).contiguous()
        full_context = torch.flip(full_context, dims=(1,))

        contexts = [full_context]
        if self.half_context_conv is not None:
            half_context = self.half_context_conv(x_flat)[..., : self.num_variables]
            half_context = half_context.transpose(1, 2).contiguous()
            half_context = torch.flip(half_context, dims=(1,))
            contexts.append(half_context)

        variable_context = self.variable_dilated_conv(x_flat)[..., : self.num_variables]
        variable_context = variable_context.transpose(1, 2).contiguous()
        variable_context = torch.flip(variable_context, dims=(1,))
        contexts.append(variable_context)

        features = torch.cat(contexts, dim=-1)
        return features.reshape(batch_size, self.num_variables, self.output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)
        features = self._flatten_features(x)
        return self.dropout(features)
