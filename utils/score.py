import torch


HORIZON_SCORE_REDUCTIONS = {"last", "mean", "max"}
VARIABLE_SCORE_REDUCTIONS = {"max", "mean", "top3_mean", "top5_mean"}


def normalize_horizon_score_reduction(reduction):
    key = str(reduction or "mean").strip().lower()
    if key not in HORIZON_SCORE_REDUCTIONS:
        allowed = ", ".join(sorted(HORIZON_SCORE_REDUCTIONS))
        raise ValueError(f"horizon_score_reduction should be one of: {allowed}.")
    return key


def normalize_variable_score_reduction(reduction):
    key = str(reduction or "max").strip().lower()
    aliases = {
        "top1": "max",
        "top1_mean": "max",
    }
    key = aliases.get(key, key)
    if key not in VARIABLE_SCORE_REDUCTIONS:
        allowed = ", ".join(["max/top1", "mean", "top3_mean", "top5_mean"])
        raise ValueError(f"variable_score_reduction should be one of: {allowed}.")
    return key


def _reduce_horizon(diff, reduction):
    reduction = normalize_horizon_score_reduction(reduction)
    if reduction == "last":
        return diff[:, -1, :]
    if reduction == "mean":
        return diff.mean(dim=1)
    if reduction == "max":
        return diff.max(dim=1).values
    raise AssertionError(f"Unhandled horizon reduction: {reduction}")


def _reduce_variables(diff, reduction):
    reduction = normalize_variable_score_reduction(reduction)
    if reduction == "max":
        return diff.max(dim=-1).values
    if reduction == "mean":
        return diff.mean(dim=-1)

    top_k = int(reduction.removeprefix("top").removesuffix("_mean"))
    top_k = min(top_k, int(diff.size(-1)))
    return diff.topk(k=top_k, dim=-1).values.mean(dim=-1)


def score_from_prediction_discrepancy(
    pred_dense,
    pred_dilated,
    horizon_score_reduction="mean",
    variable_score_reduction="max",
):
    if pred_dense.shape != pred_dilated.shape:
        raise ValueError(
            "prediction tensors must have the same shape, got "
            f"{tuple(pred_dense.shape)} and {tuple(pred_dilated.shape)}"
        )
    if pred_dense.dim() != 3:
        raise ValueError(f"Expected predictions [B,H,M], got {tuple(pred_dense.shape)}")

    diff = (pred_dense - pred_dilated) ** 2
    diff = _reduce_horizon(diff, horizon_score_reduction)
    return _reduce_variables(diff, variable_score_reduction)


def tensor_std(value):
    if value.numel() <= 1:
        return 0.0
    return float(value.detach().reshape(-1).std(unbiased=False).item())
