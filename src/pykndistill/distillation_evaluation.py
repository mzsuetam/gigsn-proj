import torch
import torch.nn.functional as F
import numpy as np
from fastai.vision.all import *
import matplotlib.pyplot as plt


class CustomClassificationInterpretation(ClassificationInterpretation):
    def confusion_matrix(self):
        "Confusion matrix as an `np.ndarray`."
        x = torch.arange(0, len(self.vocab))
        _, targs, decoded = self.learn.get_preds(dl=self.dl, with_decoded=True, with_preds=True,
                                                 with_targs=True, act=self.act)
        if len(targs.shape) > 1:
            # because we use multi-label classification only for distillation, and we really just care about multiclass classification
            targs = self.learn.loss_func.decodes(targs)

        d, t = flatten_check(decoded, targs)
        cm = ((d == x[:, None]) & (t == x[:, None, None])).long().sum(2)
        return to_np(cm)


def plot_history(df, model_name=None, squeeze_plots=False):
    fig, axs = plt.subplots(1, 2, figsize=(25, 5 if not squeeze_plots else 3))


    # @FIXME: this could be more dynamic
    if 'train_accuracy' in df.columns:
        cols_1 = ['epoch', 'train_accuracy', 'valid_accuracy']
    else:
        cols_1 = ['epoch', 'train_custom_accuracy', 'valid_custom_accuracy']

    df[cols_1].plot(x='epoch', ax=axs[0], colormap='bwr')
    axs[0].set_title("Train/Valid Accuracy" +
                     (f" ({model_name})" if model_name else ""))

    df[['epoch', 'train_loss', 'valid_loss']].plot(
        x='epoch', ax=axs[1], colormap='bwr')
    axs[1].set_title("Loss" + (f" ({model_name})" if model_name else ""))

    return fig, axs


def custom_accuracy(inp, targ, thresh=0.5, sigmoid=True, axis=-1):
    """
        # # Orginal implementations:

        # def accuracy(inp, targ, axis=-1):
        #     "Compute accuracy with `targ` when `pred` is bs * n_classes"
        #     pred,targ = flatten_check(inp.argmax(dim=axis), targ)
        #     return (pred == targ).float().mean()

        # def accuracy_multi(inp, targ, thresh=0.5, sigmoid=True):
        #     "Compute accuracy when `inp` and `targ` are the same size."
        #     inp,targ = flatten_check(inp,targ)
        #     if sigmoid: inp = inp.sigmoid()
        #     return ((inp>thresh)==targ.bool()).float().mean()
    """

    if len(targ.shape) > 1:
        targ = targ.argmax(dim=axis)

    pred, targ = flatten_check(inp.argmax(dim=axis), targ)
    return (pred == targ).float().mean()


# @NOTE: this is not used in the project
# def get_val_acc(learn, valid=True, act=None):
#     ds_idx = 1 if valid else 0
#     preds, targs, preds_dec = learn.get_preds(
#         ds_idx, with_decoded=True, act=act)  # default valid (1) use (0 for train)

#     if len(targs.shape) > 1:
#         # because we use multi-label classification only for distillation, and we really just care about multiclass classification
#         targs = learn.loss_func.decodes(targs)

#     acc = (targs == preds_dec).float().mean()

#     return acc


if __name__ == '__main__':
    inp = torch.randn(16, 10)
    y = inp.argmax(dim=1)
    p = y + torch.randint(-1, 1, (16,))
    print((y == p).sum(), 'of 16')
    accuracy(inp, y) == custom_accuracy(inp, y), accuracy(
        inp, p) == custom_accuracy(inp, p)
