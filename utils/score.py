import torch


VARIABLE_SCORE_REDUCTIONS = {"max", "top2_mean", "top3_mean", "top5_mean", "mean"}


def target_from_window(x):
    return x[:, -1, :]


def normalize_variable_score_reduction(reduction):
    key = str(reduction or "max").strip().lower()
    aliases = {
        "top1": "max",
        "top1_mean": "max",
    }
    key = aliases.get(key, key)
    if key not in VARIABLE_SCORE_REDUCTIONS:
        allowed = ", ".join(["max/top1", "top2_mean", "top3_mean", "top5_mean", "mean"])
        raise ValueError(f"variable_score_reduction should be one of: {allowed}.")
    return key


def variable_max_score(diff):
    if diff.dim() != 2:
        raise ValueError(f"Expected variable-wise score tensor [B,M], got {tuple(diff.shape)}")
    return diff.max(dim=-1).values


def variable_reduce_score(diff, reduction="max"):
    if diff.dim() != 2:
        raise ValueError(f"Expected variable-wise score tensor [B,M], got {tuple(diff.shape)}")

    reduction = normalize_variable_score_reduction(reduction)
    if reduction == "max":
        return variable_max_score(diff)
    if reduction == "mean":
        return diff.mean(dim=-1)

    top_k = int(reduction.removeprefix("top").removesuffix("_mean"))
    top_k = min(top_k, diff.size(-1))
    return diff.topk(k=top_k, dim=-1).values.mean(dim=-1)


def score_from_reconstruction(xhat_local, xhat_proto, variable_score_reduction="max"):
    """Anomaly score: diff only, reduced across variables by the configured rule."""
    return variable_reduce_score((xhat_local - xhat_proto) ** 2, variable_score_reduction)


def embedding_std(z):
    z = z.detach().reshape(-1, z.size(-1))
    if z.size(0) <= 1:
        return 0.0
    return float(z.std(dim=0, unbiased=False).mean().item())
