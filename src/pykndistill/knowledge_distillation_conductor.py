import torch
import numpy as np
import pandas as pd
from .utils_datasets import *
from .distillation_evaluation import *
import os

from fastai.vision.all import *


class KnowledgeDistillationConductor:

    _VERBOSE_PREFIX = '[KD:Cnd]'

    def __init__(
        self,
        learn_cumbersome,
        t=4,
        verbose=True
    ):
        self._learn_cumbersome = learn_cumbersome
        self._model_distilled = None
        self._t = t

        self._distilled_dls = None

        self._verbose = verbose

    def __log(self, msg):
        if self._verbose:
            print(self._VERBOSE_PREFIX, msg)

    def prepare_distilled_dataset(
            self, 
            df,
            train_size_fraction=0.01,
            bs=32,
            splitter=ColSplitter(col='is_valid'),
            get_x=None,
            get_y=None,
        ):
        vocab = self._learn_cumbersome.dls.vocab
        vocab = list(np.array(vocab).astype('str'))

        df_distilled = load_soft_values_to_df(
            df,
            self._learn_cumbersome,
            train_size_fraction=train_size_fraction,
            cumbersome_temp=self._t,
            x_col_regex=get_x.x_col_regex,
            y_col_regex=get_y.y_col_regex
        )

        self.__log("Distilled dataset prepared.")

        self._distilled_dls = get_dls_multcat(
            df_distilled, 
            bs=bs,
            splitter=splitter,
            get_x=get_x,
            get_y=get_y,
            hard=False,
            vocab=vocab
            )

        self.__log("Distilled DataLoaders prepared.")

        return df_distilled

    def prepare_distilled_learner(
        self,
        model_distilled=None,
        to_cuda=True,
        csv_log_path='distilled_history.csv'
    ):

        if self._distilled_dls is None:
            raise RuntimeError(
                "Dataset not prepared. Run prepare_distilled_dataset() method first."
            )

        if model_distilled is None:
            raise ValueError(
                "model_distilled must be provided."
            )

        if to_cuda:
            model_distilled = model_distilled.to('cuda')

        learn_distilled = Learner(
            self._distilled_dls,
            model_distilled,
            loss_func=CustomCrossEntropyLoss(act=SoftmaxTemp(t=self._t)),
            metrics=[custom_accuracy],
            cbs=CSVLogger(csv_log_path)
        )
        learn_distilled.recorder.train_metrics = True
        learn_distilled.recorder.valid_metrics = True

        self._learn_distilled = learn_distilled

        self.__log("Distilled learner prepared.")

    def train_distilled_learner(
        self,
        n_epochs_while_freezed=3,
        lr_while_freezed=3e-3,
        n_epochs_while_unfreezed=4,
        lr_while_unfreezed=slice(1e-6, 1e-4)
    ):

        if self._learn_distilled is None:
            raise RuntimeError(
                "Model not prepared. Run prepare_distilled_learner() method first."
            )

        if n_epochs_while_freezed > 0:
            self._learn_distilled.fit_one_cycle(
                n_epochs_while_freezed,
                lr_max=lr_while_freezed
            )
        self._learn_distilled.unfreeze()
        self._learn_distilled.fit_one_cycle(
            n_epochs_while_unfreezed,
            lr_max=lr_while_unfreezed
        )

        self.__log("Distilled model learned.")

    def set_distilled_model_t(self, t=1):
        self._t = t
        self._learn_distilled.loss_func.act.t = t
