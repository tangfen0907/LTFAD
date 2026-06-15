import torch
import torch.nn.functional as F


def reconstruction_loss(prediction, target):
    return F.mse_loss(prediction, target)


def prototype_anchor_ap_loss(z, prototypes, temperature=1.0):
    points = z.reshape(-1, z.size(-1))
    anchors = prototypes.reshape(-1, prototypes.size(-1))
    if points.size(0) <= 0 or anchors.size(0) <= 0:
        return z.new_tensor(0.0)

    point_norm = (points ** 2).sum(dim=-1).unsqueeze(0)
    anchor_norm = (anchors ** 2).sum(dim=-1).unsqueeze(1)
    distances = (anchor_norm + point_norm - 2.0 * torch.matmul(anchors, points.t())).clamp_min(0.0)
    relative_distances = distances - distances.min(dim=1, keepdim=True).values
    distance_scale = relative_distances.detach().mean(dim=1, keepdim=True).clamp_min(1e-6)
    weights = torch.softmax(
        -relative_distances / (float(temperature) * distance_scale),
        dim=1,
    )
    return (weights * distances).sum(dim=1).mean()


def training_loss(
    local_loss,
    prototype_loss,
    consistency_loss,
    ap_loss,
    local_loss_weight=1.0,
    prototype_loss_weight=1.0,
    prototype_consistency_weight=1.0,
    ap_loss_weight=1.0,
):
    return (
        float(local_loss_weight) * local_loss
        + float(prototype_loss_weight) * prototype_loss
        + float(prototype_consistency_weight) * consistency_loss
        + float(ap_loss_weight) * ap_loss
    )
