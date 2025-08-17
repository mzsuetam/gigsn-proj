import numpy as np
import pandas as pd
from fastai.vision.all import *
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from .custom_cross_entropy import *


def add_valid_col(df, valid_pct=0.2):
    n = len(df)
    valid_idx = np.random.choice(n, int(valid_pct*n), replace=False)
    df['is_valid'] = False
    df.loc[valid_idx, 'is_valid'] = True
    return df


class GetX:
    def __init__(
        self,
        x_col_regex='^pixel\d+$',
        reshape_size=(28, 28), 
        rgb=True
    ):
        self.x_col_regex = x_col_regex
        self.reshape_size = reshape_size
        self.rgb = rgb

    def __call__(self, r):
        img = r[r.index[r.index.str.match(self.x_col_regex)]].to_numpy() \
            .reshape(self.reshape_size).astype(np.uint8)
        if not self.rgb:
            img = np.stack((img,)*3, axis=-1)
        return img
    
    def get_columns(self, df):
        return df.columns[df.columns.str.match(self.x_col_regex)]


class GetY:
    def __init__(
        self,
        y_col_name='label',
        multicat_labels='none',
        n_labels=10,
        y_col_regex='^label_\d+$'
    ):

        if multicat_labels not in ['none', 'hard', 'soft']:
            raise ValueError(
                "Argument multicat_labels can only have values: none, hard, soft.")

        self.y_col_name = y_col_name
        self.multicat_labels = multicat_labels
        self.n_labels = n_labels
        self.y_col_regex = y_col_regex

    def __call__(self, r):

        if self.multicat_labels == 'none':
            return r[self.y_col_name]

        if self.multicat_labels == 'hard':
            labels = np.zeros(self.n_labels)
            l = r[self.y_col_name].astype(int)
            if l >= self.n_labels:
                raise RuntimeError(
                    "Value of the given y_col_name is not in range 0 - given n_labels")
            labels[l] = 1.0
            return labels

        if self.multicat_labels == 'soft':
            y_cols = r[r.index[r.index.str.match(self.y_col_regex)]].to_numpy()
            if y_cols.shape[0] == 0:
                raise RuntimeError(
                    "Given y_col_regex does not match any columns.")
            if y_cols.shape[0] > self.n_labels:
                raise RuntimeError("Given y_col_regex match too many columns.")
            return y_cols.astype(float)
        
    def get_columns(self, df):
        return df.columns[df.columns.str.match(self.y_col_regex)]


def get_dls(
    df,
    bs=32,
    splitter=ColSplitter(col='is_valid'),
    get_x=None,
    get_y=None,
    mean=None,
    std=None
):
    if get_x is None:
        get_x = GetX()
    if get_y is None:
        get_y = GetY()

    batch_tfms = []
    if mean is not None and std is not None:
        batch_tfms.append(Normalize.from_stats(mean, std))

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock),
        get_x=get_x,
        get_y=get_y,
        splitter=splitter,
        batch_tfms=batch_tfms
    )
    dls = dblock.dataloaders(df, bs=bs)

    return dls


def get_class_distribution(dls, plot=True, model_name=''):
    _, y = zip(*dls.train_ds)
    _, yv = zip(*dls.valid_ds)
    vocab = dls.vocab

    if len(np.array(y).shape) > 1:

        y = np.argmax(np.array(y), axis=1)
        yv = np.argmax(np.array(yv), axis=1)

    y_labels = np.array(y)
    yv_labels = np.array(yv)

    df = pd.DataFrame([
        pd.Series(y_labels).value_counts(),
        pd.Series(yv_labels).value_counts()
    ]).T

    df.columns = ["train", "valid"]

    if plot:
        ylims = np.array([df['train'].max(), df['valid'].max()])
        l10 = 10 ** np.log10(ylims).astype(int)
        ylims = max(np.ceil(ylims / l10).astype(int)+1) * l10

        ax = df.plot.bar(secondary_y='valid', ylim=(0, ylims[1]))
        ax.set_ylim(0, ylims[0])
        ax.set_title(f"Class distribution ({model_name})")

    df["train_pct"] = df["train"]/df["train"].sum()
    df["valid_pct"] = df["valid"]/df["valid"].sum()

    return df


def get_dummy_class_labels(n=10):
    #     return pd.Series([str(i) for i in range(10)])
    return [f"{i}" for i in range(10)]


def get_dls_multcat(
        df,
        bs=32,
        splitter=ColSplitter(col='is_valid'),
        get_x=None,
        get_y=None,
        hard=False,
        vocab=get_dummy_class_labels(),
        mean=None, 
        std=None
):

    if get_x is None:
        get_x = GetX()
    if get_y is None:
        get_y = GetY(multicat_labels='hard' if hard else 'soft')

    batch_tfms = []
    if mean is not None and std is not None:
        batch_tfms.append(Normalize.from_stats(mean, std))

    dblock = DataBlock(
        blocks=(
            ImageBlock,
            MultiCategoryBlock(
                encoded=True,
                vocab=vocab,
                add_na=False
            )
        ),
        get_x=get_x,
        get_y=get_y,
        splitter=splitter,
        batch_tfms=batch_tfms
    )
    dls = dblock.dataloaders(df, bs=bs)

    dls.device = default_device()

    return dls


def load_cumbersome_values(df, learn, x_col_regex='^pixel\d+$', y_col_regex='^label_\d+$', use_tqdm=True):

    df = df.copy(deep=True)
    x = df[df.columns[df.columns.str.match(x_col_regex)]]
    y_cols = df.columns[df.columns.str.match(y_col_regex)]
    y = df[y_cols]
    y = y.astype(float)

    tqdm_ = tqdm if use_tqdm else lambda x: x

    with learn.no_bar() as learn:
        for i in tqdm_(range(len(x))):
            pred = learn.predict(x.iloc[i])
            y.iloc[i] = pred[2].cpu().numpy()

    df[y_cols] = y

    return df


def load_soft_values_to_df(
    df,
    learn_cumbersome,
    train_size_fraction=0.01,
    cumbersome_temp=4,
    x_col_regex='^pixel\d+$',
    y_col_regex='^label_\d+$'
):

    df_training_samples = df[df['is_valid'] == False]
    size = int(len(df_training_samples) * train_size_fraction)
    # print(f"New train size: {size}")

    df_valid_samples = df[df['is_valid'] == True]
    random_indexes = np.random.choice(df_training_samples.index, size=size)
    random_indexes_with_valid = np.concatenate(
        (random_indexes, df_valid_samples.index.to_numpy()))

    soft_dummies = pd.get_dummies(df['label'], prefix='label').astype(int)
    df_soft = pd.concat([soft_dummies, df.drop('label', axis=1)], axis=1)
    df_soft = pd.concat([df['label'], df_soft], axis=1)
    # df_soft.head()

    df_soft = df_soft.loc[random_indexes_with_valid]
    df_soft.reset_index(drop=True, inplace=True)

    # We dont want to assume, that the model has our CustomCrossEntropyLoss as loss function
    # t_org = learn_cumbersome.loss_func.act.t
    # learn_cumbersome.loss_func.act.t = cumbersome_temp
    # df_soft = self._load_cumbersome_values(df_soft, learn_cumbersome)
    # learn_cumbersome.loss_func.act.t = t_org
    loss_func_org = learn_cumbersome.loss_func
    learn_cumbersome.loss_func = CustomCrossEntropyLoss(
        act=SoftmaxTemp(t=cumbersome_temp)
    )
    df_soft = load_cumbersome_values(
        df_soft, 
        learn_cumbersome,
        x_col_regex=x_col_regex,
        y_col_regex=y_col_regex
    )
    learn_cumbersome.loss_func = loss_func_org

    return df_soft
