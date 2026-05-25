from torch import nn
import torch.nn.functional as F

from .mask import Mask


def nm_linear_forward(self: nn.Linear, input):
    weight = self.mask.apply_to_weight(self.weight)
    return F.linear(input, weight, self.bias)


def make_nm_linear_(model: nn.Linear, N, M, **mask_init_kwargs):
    n_group = (model.in_features * model.out_features) // M
    mask = Mask(n_group, N, M, **mask_init_kwargs)
    setattr(model, "mask", mask)
    model.forward = nm_linear_forward.__get__(model)
    return model
