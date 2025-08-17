# Research topic

**Model Compression: Knowledge distillation in Neural Networks**\

## The idea behind knowledge distillation

**Knowledge distillation** is a useful technique to build smaller high-performing models that solve the multiclass classification problem. 
\newline

> We should be willing to train very cumbersome models if that makes it easier to extract structure from the data. The cumbersome model could be an ensemble of separately trained models or a single very large model trained with a very strong regularizer such as dropout. Once the cumbersome model has been trained, we can then use a different kind of training, which we call “distillation” to transfer the knowledge from the cumbersome model to a small model that is more suitable for deployment. 
[@hinton2015distilling]

---

::: columns
:::: {.column width=60%}

When we are distilling the knowledge from a large model into a small one **we can train the small model to generalize in the same way as the large model** (As shown using a metafore in figure \ref{fig:panda}). If the cumbersome model generalizes well because, for example, it is the average of a large ensemble of different models, a small model trained to generalize in the same way will typically do much better on test data than a small model that is trained in the normal way on the same training set as was used to train the ensemble. 

::::
:::: {.column width=40%}

![A metaphore of knowledge distillation from large model ensemble to one small model. \label{fig:panda}](img/panda.png){width=85%}

::::
:::

# Knowledge distillation

## How does it work?

A way to transfer the generalization ability of the cumbersome model to a small model **is
to use the class probabilities produced by the cumbersome model as “soft targets” for training the
small model**. We convert the multiclass classification problem to multi-label classification problem supplying the small model with the probabilities of the classes instead of the hard labels.

<!-- For this transfer stage, we could use the same training set or a separate “transfer” set. -->

<!-- When the cumbersome model is a large ensemble of simpler models, we can use an arithmetic or
geometric mean of their individual predictive distributions as the soft targets.  -->

When the soft targets
have high entropy, they provide much more information per training case than hard targets and much
less variance in the gradient between training cases, so the small model can often be trained on much
less data than the original cumbersome model and using a much higher learning rate.

The idea is presented in figure \ref{fig:soft-targets}.

---

![Infographic from the article "Knowledge Distillation: Simplified". \newline Source: towardsdatascience.com. \label{fig:soft-targets}](img/soft-targets.png){width=70%}

---

## Extracting the soft targets

For tasks like MNIST in which the cumbersome model almost always produces the correct answer with very high confidence, **much of the information about the learned function resides in the ratios of very small probabilities in the soft targets (because of the softmax function)**. \
\

### Softmax

Softmax output layer converts the logit, $z_i$ , computed for each class into a probability, $q_i$, by comparing $z_i$ with the other logits.

$$ q_i = \frac{exp(z_i/T)}{\sum_j exp(z_j/T)} $$

where **T is a temperature that is normally set to 1**. Using a higher value for T produces a softer probability distribution over classes.

---

**Why does it matter?**

For example, one version of a 2 may be given a
probability of $10^{-6}$ of being a 3 and $10^{-9}$ of being a 7 whereas for another version it may be the
other way around. This is valuable information that defines a rich similarity structure over the data
(i.e. it says which 2’s look like 3’s and which look like 7’s) **but it has very little influence on the
cross-entropy cost function during the transfer stage because the probabilities are so close to zero**. \
\

> Our [...] solution, called “distillation”, is to raise the temperature of the final softmax until the cumbersome model produces a suitably soft set of targets. We then use the same high temperature when training the small model to match these soft targets.

##  Examples of application

1. **Distillation of ensemble knowledge** (example from speech recognition experiment)

Table \ref{table:frame-classification} shows that the distillation approach is able to extract more useful information from the training set than simply using the hard labels to train a single model. More than 80% of the
improvement in frame classification accuracy achieved by using an ensemble of 10 models is transferred to the distilled model.

![Frame classification accuracy and WER showing that the distilled single model performs
about as well as the averaged predictions of 10 models that were used to create the soft targets. \label{table:frame-classification}](img/frame-classification.png){height=20%}

---

2. **Less data $\implies$ better generalization ?** (example from speech recognition experiment)

Table \ref{table:soft-targets-training-set-sizes} shows that with only 3% of the data, training the baseline model with hard targets leads to severe overfitting (early stopping was done, as the accuracy dropped sharply after reaching 44.5%), whereas the same model trained with soft targets is able to recover almost all the information in the full training set (about 2% shy).

![Soft targets allow a new model to generalize well from only 3% of the training set. The soft
targets are obtained by training on the full training set. \label{table:soft-targets-training-set-sizes}](img/soft-targets-training-set-sizes.png){height=20%}

# Aim of the project \label{section:aim-of-the-project}

My idea is to perform experiments with knowledge distillation considering computer vision to examine the idea proposed in [@hinton2015distilling].

### Project outline and ideas

1. Discuss the idea behind knowledge distillation.
2. Compare the performance of the widely known and used architectures (e.g VGGNet or ResNet) with their smaller variants learned using knowledge distillation.
3. Investigate the impact of the size of the dataset on the performance of the distilled models.
<!-- 4. Make state-of-the-art distilled model from an ensemble of big models such as EfficientNet, ResNet, and VGGNet. -->
5. Discuss the potential and limits of using knowledge distillation.

# Milestone 1: Distillation implementation

## Progress report

The aim of the milestone 1 was to **implement the knowledge distillation technique** and test it on a simple dataset. 

---

::: columns
:::: {.column width=70%}

1. Dataset preparation (MNIST, 4200 samples, batch presented in the figure \ref{fig:exp-0-ds}).
\newline

2. Implement and test:
   - custom Softmax that supports temperature parameter,
   - custom CrossEntropyLoss that supports custom Softmax.
   - patch several methods in fastai/pytorch library to treat multiclassification problem as classification, e.g. `confusion_matrix()` method of&nbsp;`ClassificationInterpretation` class.
\newline

1. Prepare and train the cumbersome model (Resnet50).

::::
:::: {.column width=30%}

![Batch from the dataset used in the 1st experiment. \label{fig:exp-0-ds}](img/experiment-0/dataset.png){width=95%}

::::
:::

--- 

::: columns
:::: {.column width=60%}

4. Distilled and control datasets preparation: MNIST, 420 samples (**1% of the original dataset!**; distribution showed in the figure \ref{fig:exp-0-ds-dis-dist}) with:
   - hard targets (control)
   - soft targets generated by the cumbersome model with Softmax with t=4 (distilled).
\newline

5. Prepare and train:
   - the control model (Resnet18) with hard targets,
   - the distilled model (Resnet18) with soft targets.

::::
:::: {.column width=40%}

![Distribution of samples from each class in the distilled dataset. \label{fig:exp-0-ds-dis-dist}](img/experiment-0/dataset-distilled-distribution.png){width=100%}

::::
:::

---

![Example of target values in the distilled dataset. \label{fig:exp-0-ds-dist}](img/experiment-0/dataset-distilled.png){width=100%}

Figure \ref{fig:exp-0-ds-dist} presents the example of the target values in the distilled dataset. The values are the probabilities of the classes generated by the cumbersome model with Softmax with t=4.
\newline

> Using a higher value for T produces a softer probability distribution over classes.

---

Learning histories of the control and distilled models are presented in the figures \ref{fig:exp-0-history-control} and \ref{fig:exp-0-history-distilled}. Please note the scales of the y-axis on the loss plots. 

![Learning history of the control model. \label{fig:exp-0-history-control}](img/experiment-0/history-control.png){width=100%}

![Learning history of the distilled model. \label{fig:exp-0-history-distilled}](img/experiment-0/history-distilled.png){width=100%}

--- 

6. Compare the results (table \ref{table:exp-0-results}).

Table: Comparison of the training and validation accuracies of tested models. \label{table:exp-0-results}

| Model         | training set size | Train accuracy    | Validation accuracy   |
|---------------|-------------------|-------------------|-----------------------|
| Cumbersome    | 100%              | 0.9977            | 0.9935                |
| Control       | 1%                | 1.0               | 0.85                  |
| Distilled     | 1%                | 0.98              | 0.92                  |

7. Conclusions:
   
   - The distilled model performs better than the control model.
   - The distilled model is able to generalize well from only 1% of the training set.
   - The distilled model is able to recover a lot of information from the cumbersome model.

## Next steps

1. Prepare the next experiment with a more complex dataset.
2. Carry on with the experiments discussed in the section \ref{section:aim-of-the-project}

# Milestone 2: The experiments

The aim of the milestone 2 was to conduct experiments to evaluate **the knowledge distillation technique**. The following experiments were performed:

1. Investigation of the impact of the size of the distilled training dataset on the performance of the distilled models.
2. Investigation of the impact of the distilled model size on its performance.
3. Investigation of the impact of missing classes from distilled dataset on the performance of the distilled models.

## Experiments outline 

**The dataset**

All the experiments were conducted on the [Imagenette](https://www.kaggle.com/datasets/jhoward/imagenette-160-px) dataset. It is a subset of 10 classes from Imagenet, with 12894 training and 500 validation images. The images are originally about 160x240 pixels, but they were resized to 120x80 pixels due to the computational constraints.

In the experiments the term *distilled dataset* refers to the dataset with the soft targets generated by the cumbersome model with Softmax with t=4. It's size is described shortly by the percentage, which is in fact the percentage of only the training set of the original dataset. **The validation set is always the same, for all the experiments.**

---

**The learning process**

Most of the experiments were conducted using the ResNet18 architecture. The cumbersome model was ResNet152, trained for 3 freezed epochs and 3 unfreezed epochs.

The distilled models were trained using the same hyperparameters as the control models. The only difference was the temperature parameter in the Softmax function, which was set to 4. Training was done for 10 epochs, with learning rate sliced between $10^{-3}$ and $10^{-4}$.

Sample learning histories of the control and distilled models are presented in the fig. \ref{fig:sample-learning-history}.

---

![The learning histories of the control and distilled models. \label{fig:sample-learning-history}](img/experiments-summary/sample-learning-history.png){width=95%}


## Experiment 1: The impact of the size of the distilled training dataset

In this experiment a performance comparison of the distilled ResNet18 models trained on the distilled datasets with the sizes of 0.1, 0.2, 0.5 and 1.0 of the original training set has been conducted. 

Table \ref{table:exp-1-results} presents the results of the experiment 1. 

Figure \ref{fig:exp-1-results} shows the comparison of the models' performance.

---

Table: Experiment 1 results \label{table:exp-1-results}

| type   | model     |   ds. size  |   train acc. |   train loss |   valid acc. |   valid loss |
|:-------|:----------|------------:|-----------------:|-------------:|-----------------:|-------------:|
| cumb.  | resnet152 |        1    |             0.8  |         0.67 |             0.83 |         0.55 |
| dist.  | resnet18  |        0.2  |             0.88 |         1.94 |             0.84 |         1.92 |
| dist.  | resnet18  |        0.1  |             0.86 |         1.95 |             0.77 |         1.95 |
| dist.  | resnet18  |        0.5  |             0.91 |         1.93 |             0.9  |         1.9  |
| dist.  | resnet18  |        1    |             0.94 |         1.92 |             0.93 |         1.89 |

---

![The impact of the size of the distilled training dataset \label{fig:exp-1-results}](img/experiments-summary/ds-size-comparison.png)


## Experiment 2 - The impact of the distilled model size on its performance.

In this experiment a performance comparison of ResNet152 and its distilled variants of ResNet18, ResNet34, ResNet50, ResNet101 and ResNet152 has been conducted. The distilled models were trained on the distilled datasets with the size of 0.2 of the original training set.

Table \ref{table:exp-2-results} presents the results of the experiment 2. 

Figure \ref{fig:exp-2-results} shows the comparison of the models' performance.

---

Table: Experiment 2 results \label{table:exp-2-results}

| type       | model     |      ds. size   |   train acc.     |   train loss |      valid acc.  |   validloss |
|:-----------|:----------|----------------:|-----------------:|-------------:|-----------------:|-------------:|
| cumb.      | resnet152 |            1    |             0.8  |         0.67 |             0.83 |         0.55 |
| cont.      | resnet18  |            0.2  |             0.86 |         0.5  |             0.74 |         0.88 |
| dist.      | resnet18  |            0.2  |             0.88 |         1.94 |             0.84 |         1.92 |
| cont.      | resnet34  |            0.2  |             0.87 |         0.49 |             0.71 |         0.92 |
| dist.      | resnet34  |            0.2  |             0.89 |         1.95 |             0.84 |         1.92 |
| cont.      | resnet50  |            0.2  |             0.83 |         0.57 |             0.72 |         0.88 |
| dist.      | resnet50  |            0.2  |             0.89 |         1.94 |             0.84 |         1.92 |
| cont.      | resnet101 |            0.2  |             0.87 |         0.45 |             0.73 |         0.87 |
| dist.      | resnet101 |            0.2  |             0.89 |         1.94 |             0.84 |         1.92 |
| cont.      | resnet152 |            0.2  |             0.82 |         0.61 |             0.72 |         0.89 |
| dist.      | resnet152 |            0.2  |             0.88 |         1.94 |             0.87 |         1.91 |

---

![The impact of the model size on the performance of the distilled models. \label{fig:exp-2-results}](img/experiments-summary/model-size-comparison.png){width=90%}


## Experiment 3 - Removing classes instances from distilled dataset

In this experiment the impact of removing classes instances from the distilled dataset has been investigated. The distilled ResNet18 model was trained on the distilled dataset with the size of 0.14 (0.2 * 7/10) of the original training set. 3 (of 10) classes were completely removed from the distilled dataset.

Table \ref{table:exp-3-results} presents the results of the experiment 3.

Figure \ref{fig:exp-3-results} shows the comparison of the models' performance.

---

Table: Experiment 3 results \label{table:exp-3-results}

| type      | model     |   ds. size |   train acc. |   train loss |   valid acc. |   valid loss |
|:----------|:----------|----------------:|-----------------:|-------------:|-----------------:|-------------:|
| cumb.     | resnet152 |            1    |             0.8  |         0.67 |             0.83 |         0.55 |
| cont.     | resnet18  |            0.14 |             0.8  |         0.68 |             0.68 |         0.94 |
| dist.     | resnet18  |            0.14 |             0.9  |         0.77 |             0.61 |         1.27 |

---

![The impact of removing classes instances from the distilled dataset. \label{fig:exp-3-results}](img/experiments-summary/70-percent-classes-learning-history.png){width=95%}



# Summary

## Conclusions

- The knowledge distillation technique is a powerful tool to build smaller high-performing models that solve the multiclass classification problem converting it to the multi-label classification problem.
- The distilled models are able to generalize well from only a fraction of the training set, but the size of the distilled dataset unarguably influences the performance of the distilled models.
- The generalization ability of the distilled models is far better than the one of the models trained using traditional technique (control models).
- For chosen problem, the generalization abilities of the distilled models are comparable to the cumbersome model and sometimes even outperform it.
- In the case of limiting the distilled dataset to only 70% of the classes, the distilled model was not able to recover the information from the cumbersome model and performed worse than the control model.

---

What is worth a note is the fact that in the conducted experiments the distilled models outperformed the control models. 
In this case it is probably due to the fact that the chosen problem is relatively simple for the chosen architectures.
Unfortunately, the technical constraints did not allow me to conduct the experiments on the more complex dataset.
\newline

### Possible future work 

- Redoing experiment 2 with the more complex dataset. This would allow to more deeply investigate the influence of the distilled model size on its performance in a more complex problem.

- Continue the work on the case of limiting the classes in the distilled dataset (experiment 3). It would be interesting to investigate the influence of the number of removed classes on the performance of the distilled models. 



<!-- # Thank you for your \newline attention (mechanism, hehe) -->
# Thank you for your attention

# Bibliography
