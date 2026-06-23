import torch.nn.functional as F


def prediction_loss(prediction, target):
    return F.mse_loss(prediction, target)
