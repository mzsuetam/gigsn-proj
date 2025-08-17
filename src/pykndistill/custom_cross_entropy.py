import torch
import numpy as np
import pandas as pd
import os

from fastai.vision.all import *


class SoftmaxTemp:
    """
    Softmax with temperature
    """

    def __init__(self, t=1):
        self.t = t

    def __call__(self, x):
        x_temperatured = x / self.t
        x_exp = torch.exp(x_temperatured)
        x_exp_sum = x_exp.sum(dim=1, keepdim=True)

        return x_exp / x_exp_sum


class CustomCrossEntropyLoss(Module):
    """
    CrossEntropyLoss with support for own activation function and soft targets
    """

    def __init__(
        self,
        reduction: str = 'mean',
        act=None,
        ignore_index=-100,
    ):
        if act is None:
            act = SoftmaxTemp(t=1)
        self.act = act
        self.reduction = reduction
        self.ignore_index = ignore_index

    def __call__(self, input_, target):
        input_ = self.act(input_).log()

#         if len(targets.shape) == 1: # hard labels
#             loss = -outputs[range(targets.shape[0]), targets]
#             targets = F.one_hot(targets, num_classes=outputs.shape[1])
#         else: # soft labels
#             loss = -(targets*outputs)

        if len(target.shape) == 1:  # hard labels
            target = F.one_hot(target, num_classes=input_.shape[1])

        ignored = target == self.ignore_index
        target = target.clone()
        target[ignored] = 0
        ignored = ignored.type(torch.FloatTensor)
        wt = (1 - ignored)
        wt = wt.to(target.device)

        loss = -wt * (target*input_)

        if self.reduction == 'mean':
            return torch.sum(loss / torch.sum(wt, axis=0))
        elif self.reduction == 'sum':
            return torch.sum(loss)
        elif self.reduction == 'none':
            return loss.sum(axis=1)
        raise ValueError(
            f"{self.reduction} is not a valid value for reduction")

    def decodes(self, x):
        return torch.argmax(x, axis=1)

    def activation(self, x):
        return self.act(x)



if __name__ == '__main__':
    # supplementary function

    def generate_dummy_input_and_target(_batch_size=1, _n_classes=10, soft=True):
        v_input = x = torch.randn(_batch_size, _n_classes)
        if soft:
            v_target = F.one_hot(torch.randint(_n_classes, size=(
                _batch_size,), dtype=torch.long), num_classes=_n_classes).float()
        else:
            v_target = torch.randint(_n_classes, size=(
                _batch_size,), dtype=torch.long)
        return v_input, v_target

    print("--- Testing SoftmaxTemp ---")

    def softmax(x):
        return np.exp(x) / np.exp(x).sum(dim=1, keepdim=True)

    v_input, v_target = generate_dummy_input_and_target(2, soft=True)
    v_input, v_target

    softmax_t_1 = SoftmaxTemp(t=1)
    softmax_t_4 = SoftmaxTemp(t=4)

    print("Input:", v_input)
    print("Softmax GT:", softmax(v_input))
    print("SoftmaxTemp t=1:", softmax_t_1(v_input))
    print("SoftmaxTemp t=4:", softmax_t_4(v_input))

    print("\n--- Testing CustomCrossEntropyLoss ---")

    v_target_2 = v_target.detach().clone()
    v_target_2[0][4] = 1
    v_target_2[1][7] = 1
    v_target_2

    for reduction in ['mean', 'sum', 'none']:
        loss_custom = CustomCrossEntropyLoss(
            act=softmax_t_1, reduction=reduction)
        loss_gt = nn.CrossEntropyLoss(reduction=reduction)

        print(f"CrossEntropyLoss GT ({reduction}):",
              loss_gt(v_input, v_target_2))
        print(f"CustomCrossEntropyLoss ({reduction}):", loss_custom(
            v_input, v_target_2))
        if reduction != 'none':
            print("")
