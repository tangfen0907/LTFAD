import numpy as np
import torch


def print_random_prototype_initialization(model):
    memory = model.prototype_memory
    prototypes = memory.prototypes.detach()
    print("\n========== Random prototype initialization ==========")
    print(
        "prototype_init=random | "
        f"shape={tuple(prototypes.shape)} | "
        f"mean={float(prototypes.mean().item()):.6f} | "
        f"std={float(prototypes.std(unbiased=False).item()):.6f}"
    )


def print_prototype_usage_diagnostics(
    model,
    train_loader,
    device,
    prototype_k,
    make_local_view,
    progress_bar=None,
):
    memory = model.prototype_memory
    num_prototypes = int(getattr(memory, "num_prototypes", prototype_k))
    top_k = int(getattr(memory, "top_k", 1))
    model.eval()

    print("\n========== Prototype Usage Diagnostics ==========")
    counts = torch.zeros(num_prototypes, dtype=torch.long)
    weight_sum = torch.zeros(top_k, dtype=torch.float64)
    max_weight_sum = 0.0
    entropy_sum = 0.0
    hard_count = 0
    uniform_count = 0
    weight_count = 0

    iterable = train_loader
    if progress_bar is not None:
        iterable = progress_bar(
            train_loader,
            desc="Prototype usage train",
            leave=True,
            dynamic_ncols=True,
        )

    with torch.no_grad():
        for input_data, _ in iterable:
            x = input_data.float().to(device)
            x_local = make_local_view(x)
            z_local = model.encode_local(x_local)
            _, nearest_idx, _ = memory(z_local)

            nearest_idx = nearest_idx.detach().cpu().reshape(-1)
            counts += torch.bincount(nearest_idx, minlength=num_prototypes)

            top_weights = getattr(memory, "last_topk_weights", None)
            if top_weights is not None:
                top_weights = top_weights.detach().cpu().reshape(-1, top_k)
                max_weights = top_weights.max(dim=-1).values
                entropies = -(
                    top_weights * torch.log(top_weights.clamp_min(1e-12))
                ).sum(dim=-1)

                weight_sum += top_weights.sum(dim=0).double()
                max_weight_sum += float(max_weights.sum().item())
                entropy_sum += float(entropies.sum().item())
                hard_count += int((max_weights > 0.90).sum().item())
                uniform_count += int((max_weights < 0.45).sum().item())
                weight_count += int(top_weights.size(0))

    total = int(counts.sum().item())
    used = int((counts > 0).sum().item())
    dead = int(num_prototypes - used)

    if total > 0:
        top_values = torch.topk(counts, k=min(5, num_prototypes)).values
        top1_share = float(counts.max().item() / total)
        top5_share = float(top_values.sum().item() / total)
    else:
        top1_share = 0.0
        top5_share = 0.0

    print(
        f"flatten prototypes: used {used}/{num_prototypes}, dead {dead}, "
        f"top1 {top1_share:.4f}, top5 {top5_share:.4f}"
    )

    if weight_count > 0:
        mean_weights = weight_sum / float(weight_count)
        weights_csv = ",".join(f"{float(value):.3f}" for value in mean_weights.tolist())
        weight_scale = getattr(memory, "last_topk_weight_scale", None)
        scale_text = ""
        if weight_scale is not None:
            scale_text = f", weight_scale={float(weight_scale.detach().cpu().item()):.4f}"
        print(
            f"flatten top-k weights: k={top_k}, w=[{weights_csv}], "
            f"w_max={max_weight_sum / weight_count:.4f}, "
            f"w_entropy={entropy_sum / weight_count:.4f}, "
            f"hard_weight>0.9 {hard_count / weight_count:.4f}, "
            f"uniform_weight<0.45 {uniform_count / weight_count:.4f}"
            f"{scale_text}"
        )
