import torch
import torch.nn.functional as F


def reconstruction_loss(prediction, target):
    return F.mse_loss(prediction, target)


def _shared_prototype_distances(z, prototypes, detach_prototypes=False):
    if detach_prototypes:
        prototypes = prototypes.detach()
    if prototypes.dim() != 2:
        raise ValueError(f"Shared prototype loss expects prototypes [K,d], got {tuple(prototypes.shape)}")
    if z.dim() == 2:
        z_norm = (z ** 2).sum(dim=-1, keepdim=True)
        proto_norm = (prototypes ** 2).sum(dim=-1).view(1, -1)
        dot = torch.matmul(z, prototypes.t())
        return z_norm + proto_norm - 2.0 * dot
    if z.dim() == 3:
        z_norm = (z ** 2).sum(dim=-1, keepdim=True)
        proto_norm = (prototypes ** 2).sum(dim=-1).view(1, 1, -1)
        dot = torch.einsum("bmd,kd->bmk", z, prototypes)
        return z_norm + proto_norm - 2.0 * dot
    raise ValueError(f"Expected embedding [B,d] or [B,M,d], got {tuple(z.shape)}")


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


def prototype_hub_loss(z, prototypes, temperature=0.1, cap=0.5):
    distances = _shared_prototype_distances(z, prototypes).clamp_min(0.0)
    relative_distances = distances - distances.min(dim=-1, keepdim=True).values
    distance_scale = relative_distances.detach().mean(dim=-1, keepdim=True).clamp_min(1e-6)
    assignments = torch.softmax(
        -relative_distances / (float(temperature) * distance_scale),
        dim=-1,
    )
    usage = assignments.reshape(-1, assignments.size(-1)).mean(dim=0)
    max_usage = usage.max().view(1)
    return F.relu(max_usage - float(cap)).pow(2).mean()


def inject_apn_negative(x):
    if x.dim() != 3:
        raise ValueError(f"APN injection expects [B,L,M], got {tuple(x.shape)}")
    batch_size, seq_len, num_variables = int(x.size(0)), int(x.size(1)), int(x.size(2))
    x_negative = x.detach().clone()
    if batch_size <= 0 or seq_len <= 0 or num_variables <= 0:
        variable_mask = torch.zeros(batch_size, num_variables, dtype=torch.bool, device=x.device)
        return x_negative, variable_mask

    variable_mask = torch.zeros(batch_size, num_variables, dtype=torch.bool, device=x.device)
    max_variables = max(1, min(num_variables, int(round(0.12 * float(num_variables)))))
    short_limit = max(1, min(5, seq_len))
    mid_min = max(1, seq_len // 10)
    mid_max = max(mid_min, seq_len // 3)
    long_min = max(1, seq_len // 2)

    for batch_idx in range(batch_size):
        k = int(torch.randint(1, max_variables + 1, (1,), device=x.device).item())
        variable_indices = torch.randperm(num_variables, device=x.device)[:k]
        variable_mask[batch_idx, variable_indices] = True

        segment_kind = float(torch.rand((), device=x.device).item())
        if segment_kind < 0.50:
            segment_len = int(torch.randint(1, short_limit + 1, (1,), device=x.device).item())
        elif segment_kind < 0.90:
            segment_len = int(torch.randint(mid_min, mid_max + 1, (1,), device=x.device).item())
        else:
            segment_len = int(torch.randint(long_min, seq_len + 1, (1,), device=x.device).item())
        segment_len = max(1, min(seq_len, segment_len))

        latest_start = seq_len - segment_len
        earliest_start = min(latest_start, seq_len // 2)
        if latest_start <= earliest_start:
            start = latest_start
        else:
            start = int(torch.randint(earliest_start, latest_start + 1, (1,), device=x.device).item())
        end = start + segment_len

        values = x_negative[batch_idx, :, variable_indices]
        var_std = values.std(dim=0, unbiased=False).clamp_min(1e-6)
        anomaly_type = int(torch.randint(0, 6, (1,), device=x.device).item())
        segment = x_negative[batch_idx, start:end, variable_indices]

        if anomaly_type == 0:
            amplitude = (2.0 + 3.0 * torch.rand(k, device=x.device, dtype=x.dtype)) * var_std
            direction = torch.where(
                torch.rand(k, device=x.device) > 0.5,
                torch.ones(k, device=x.device, dtype=x.dtype),
                -torch.ones(k, device=x.device, dtype=x.dtype),
            )
            x_negative[batch_idx, start:end, variable_indices] = segment + direction.view(1, -1) * amplitude.view(1, -1)
        elif anomaly_type == 1:
            offset = (0.5 + 1.5 * torch.rand(k, device=x.device, dtype=x.dtype)) * var_std
            direction = torch.where(
                torch.rand(k, device=x.device) > 0.5,
                torch.ones(k, device=x.device, dtype=x.dtype),
                -torch.ones(k, device=x.device, dtype=x.dtype),
            )
            x_negative[batch_idx, start:end, variable_indices] = segment + direction.view(1, -1) * offset.view(1, -1)
        elif anomaly_type == 2:
            segment_mean = segment.mean(dim=0, keepdim=True)
            low_scale = 0.3 + 0.4 * torch.rand(k, device=x.device, dtype=x.dtype)
            high_scale = 1.3 + 0.7 * torch.rand(k, device=x.device, dtype=x.dtype)
            use_high = torch.rand(k, device=x.device) > 0.5
            scale = torch.where(use_high, high_scale, low_scale)
            x_negative[batch_idx, start:end, variable_indices] = segment_mean + (segment - segment_mean) * scale.view(1, -1)
        elif anomaly_type == 3:
            ramp = torch.linspace(0.0, 1.0, steps=segment_len, device=x.device, dtype=x.dtype).view(-1, 1)
            drift = (1.0 + 2.0 * torch.rand(k, device=x.device, dtype=x.dtype)) * var_std
            direction = torch.where(
                torch.rand(k, device=x.device) > 0.5,
                torch.ones(k, device=x.device, dtype=x.dtype),
                -torch.ones(k, device=x.device, dtype=x.dtype),
            )
            x_negative[batch_idx, start:end, variable_indices] = segment + ramp * direction.view(1, -1) * drift.view(1, -1)
        elif anomaly_type == 4:
            source_index = max(0, start - 1)
            flat_value = x_negative[batch_idx, source_index, variable_indices].view(1, -1)
            x_negative[batch_idx, start:end, variable_indices] = flat_value.expand(segment_len, k)
        else:
            if batch_size > 1:
                donor = int(torch.randint(0, batch_size - 1, (1,), device=x.device).item())
                if donor >= batch_idx:
                    donor += 1
                x_negative[batch_idx, start:end, variable_indices] = x[donor, start:end, variable_indices].detach()
            else:
                x_negative[batch_idx, start:end, variable_indices] = torch.flip(segment, dims=(0,))
    return x_negative, variable_mask


def local_apn_encoder_loss(
    x_anchor,
    x_positive,
    encode_local,
    make_local_view,
    z_anchor=None,
    pos_margin=0.1,
    neg_margin=1.0,
):
    if x_positive is None:
        return x_anchor.new_tensor(0.0)
    if x_positive.shape != x_anchor.shape:
        raise ValueError(
            f"APN anchor/positive shape mismatch: {tuple(x_anchor.shape)} vs {tuple(x_positive.shape)}"
        )
    if z_anchor is None:
        z_anchor = encode_local(make_local_view(x_anchor))
    z_positive = encode_local(make_local_view(x_positive))
    x_negative, variable_mask = inject_apn_negative(x_anchor)
    z_negative = encode_local(make_local_view(x_negative))
    if z_anchor.dim() != 3 or z_positive.dim() != 3 or z_negative.dim() != 3:
        raise ValueError("APN expects flatten embeddings shaped [B,M,d].")

    pos_dist = torch.norm(z_anchor - z_positive, dim=-1)
    pos_loss = F.relu(pos_dist - float(pos_margin)).pow(2).mean()

    neg_dist = torch.norm(z_anchor - z_negative, dim=-1)
    active_neg = neg_dist[variable_mask]
    if active_neg.numel() == 0:
        neg_loss = neg_dist.sum() * 0.0
    else:
        neg_loss = F.relu(float(neg_margin) - active_neg).pow(2).mean()
    return pos_loss + neg_loss


def weighted_training_loss(
    local_loss,
    prototype_loss,
    consistency_loss,
    ap_loss,
    apn_loss,
    hub_loss,
    local_weight=1.0,
    prototype_weight=1.0,
    consistency_weight=0.0,
    ap_weight=0.0,
    apn_weight=0.0,
    hub_weight=0.0,
):
    return (
        float(local_weight) * local_loss
        + float(prototype_weight) * prototype_loss
        + float(consistency_weight) * consistency_loss
        + float(ap_weight) * ap_loss
        + float(apn_weight) * apn_loss
        + float(hub_weight) * hub_loss
    )
