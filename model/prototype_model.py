import torch
import torch.nn as nn
import torch.nn.functional as F


from model.pointwise_view_encoder import FlattenPointwiseViewEncoder


def build_activation(name):
    key = str(name).strip().lower()
    if key == "relu":
        return nn.ReLU()
    if key == "gelu":
        return nn.GELU()
    raise ValueError(f"Unsupported activation: {name}")


def compute_topk_weights(relative_distances, log_weight_scale):
    weight_scale = torch.exp(log_weight_scale)
    logits = -weight_scale * relative_distances
    return torch.softmax(logits, dim=-1), weight_scale


def normalize_prototype_top_k(top_k, num_prototypes):
    return min(max(1, int(top_k)), int(num_prototypes))


class SharedPrototypeMemory(nn.Module):
    def __init__(
        self,
        num_prototypes=50,
        embed_dim=128,
        prototype_top_k=3,
    ):
        super().__init__()
        self.num_prototypes = int(num_prototypes)
        self.embed_dim = int(embed_dim)
        self.top_k = normalize_prototype_top_k(prototype_top_k, self.num_prototypes)
        if self.num_prototypes <= 0:
            raise ValueError("num_prototypes must be > 0")
        if self.embed_dim <= 0:
            raise ValueError("embed_dim must be > 0")

        self.prototypes = nn.Parameter(torch.empty(self.num_prototypes, self.embed_dim))
        self.log_weight_scale = nn.Parameter(torch.tensor(3.0))
        nn.init.normal_(self.prototypes, mean=0.0, std=0.02)
        self.last_topk_indices = None
        self.last_topk_distances = None
        self.last_topk_weights = None
        self.last_topk_weight_scale = None

    def forward(self, z):
        if z.dim() not in {2, 3}:
            raise ValueError(f"Prototype memory expects [B,d] or [B,M,d], got {tuple(z.shape)}")
        embed_dim = z.shape[-1]
        if int(embed_dim) != self.embed_dim:
            raise ValueError(f"Expected d={self.embed_dim}, got d={int(embed_dim)}")

        if z.dim() == 2:
            z_norm = (z ** 2).sum(dim=-1, keepdim=True)
            proto_norm = (self.prototypes ** 2).sum(dim=-1).view(1, -1)
            dot = torch.matmul(z, self.prototypes.t())
            distances = z_norm + proto_norm - 2.0 * dot
        else:
            z_norm = (z ** 2).sum(dim=-1, keepdim=True)
            proto_norm = (self.prototypes ** 2).sum(dim=-1).view(1, 1, -1)
            dot = torch.einsum("bmd,kd->bmk", z, self.prototypes)
            distances = z_norm + proto_norm - 2.0 * dot

        top_distances, top_indices = torch.topk(
            distances,
            k=int(self.top_k),
            dim=-1,
            largest=False,
            sorted=True,
        )
        relative_distances = top_distances - top_distances[..., :1]
        top_weights, top_weight_scale = compute_topk_weights(
            relative_distances,
            self.log_weight_scale,
        )

        top_prototypes = self.prototypes[top_indices]
        z_proto = (top_prototypes * top_weights.unsqueeze(-1)).sum(dim=-2)

        nearest_idx = top_indices[..., 0]
        min_distances = top_distances[..., 0]
        self.last_topk_indices = top_indices.detach()
        self.last_topk_distances = top_distances.detach()
        self.last_topk_weights = top_weights.detach()
        self.last_topk_weight_scale = top_weight_scale.detach()
        return z_proto, nearest_idx, min_distances


class PointwisePrototypeModel(nn.Module):
    def __init__(
        self,
        input_dim,
        embed_dim=128,
        win_size=20,
        dropout=0.1,
        activation="relu",
        recon_hidden_dim=0,
        prototype_k=50,
        prototype_top_k=3,
        flatten_conv_channels=0,
    ):
        super().__init__()
        input_dim = int(input_dim)
        embed_dim = int(embed_dim)
        self.win_size = int(win_size)
        self.input_dim = input_dim

        prototype_top_k = normalize_prototype_top_k(prototype_top_k, prototype_k)

        self.encoder = FlattenPointwiseViewEncoder(
            num_variables=input_dim,
            embed_dim=embed_dim,
            history_len=int(win_size),
            dropout=float(dropout),
            activation=activation,
            conv_channels=flatten_conv_channels,
        )
        latent_dim = int(self.encoder.output_dim)
        self.prototype_memory = SharedPrototypeMemory(
            num_prototypes=int(prototype_k),
            embed_dim=latent_dim,
            prototype_top_k=prototype_top_k,
        )
        self.embed_dim = int(latent_dim)
        hidden_dim = int(recon_hidden_dim) if int(recon_hidden_dim) > 0 else embed_dim
        self.reconstructor = nn.Sequential(
            nn.Linear(self.embed_dim, hidden_dim),
            build_activation(activation),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_dim, 1),
        )

    def encode_local(self, x_local):
        return self.encoder(x_local)

    def reconstruct(self, z):
        return self.reconstructor(z).squeeze(-1)

    def forward(self, x_local):
        z_local = self.encode_local(x_local)
        z_proto, _, _ = self.prototype_memory(z_local)
        xhat_local = self.reconstruct(z_local)
        xhat_proto = self.reconstruct(z_proto)
        return z_local, z_proto, xhat_local, xhat_proto
