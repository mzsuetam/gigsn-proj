import numpy as np
import pandas as pd

from .utils_datasets import *
from .knowledge_distillation_conductor import *
from .distillation_evaluation import *


class KDExperiment:

    _DATA_DIR = 'datasets'
    _MODELS_DIR = 'models'
    _HISTORIES_DIR = 'histories'
    _EVAL_DIR = 'evaluation'

    _MODEL_CUMBERSOME = 'cumbersome'
    _MODEL_CONTROL = 'control'
    _MODEL_DISTILLED = 'distilled'

    _VERBOSE_PREFIX = '[KD:Exp]'

    def __init__(
        self,
        name,  # name of the experiment
        dir_name=None,  # directory where the experiment will be saved
        use_control_learner=True,  # whether to use control learner
        verbose=True
    ):
        self._verbose = verbose

        self._name = name.replace(' ', '_').lower().strip()

        self.__log(f"Initializing experiment {name}...")

        self._dir_name = os.path.join("experiments", f"{self._name}_experiment") \
            if dir_name is None \
            else dir_name

        self._df = None
        self._dls = None
        self._learn_cumbersome = None
        self._superclass_dict = None

        self._kd_conductor = None

        self._df_distilled = None
        # the following two are stored in self._kd_conductor
        # self._dls_distilled = None
        # self._learn_distilled = None
        self._use_control_learner = use_control_learner
        self._dls_control = None
        self._learn_control = None

        self.__log("Experiment initialized.")

        self._make_directories()

        self.__log("Created directories for the experiment.")

        self.__log("Done.")

    def __log(self, msg):
        if self._verbose:
            print(self._VERBOSE_PREFIX, msg)

    def _make_directories(self):
        os.makedirs(self._dir_name, exist_ok=True)
        os.makedirs(os.path.join(self._dir_name,
                    self._DATA_DIR), exist_ok=True)
        os.makedirs(os.path.join(self._dir_name,
                    self._MODELS_DIR), exist_ok=True)
        os.makedirs(os.path.join(self._dir_name,
                    self._HISTORIES_DIR), exist_ok=True)
        os.makedirs(os.path.join(self._dir_name,
                    self._EVAL_DIR), exist_ok=True)

    def prepare_dataset(
        self,
        df,
        add_valid_column=True,
        valid_pct=0.2,
        bs=32,
        splitter=ColSplitter(col='is_valid'),
        get_x=None,
        get_y=None,
        plot_class_distribution_and_batch=True,
        superclass_dict=None,
        mean=None,
        std=None
    ):
        if add_valid_column:
            df = add_valid_col(
                df,
                valid_pct=valid_pct
            )
        self._df = df
        self._superclass_dict = superclass_dict

        self.__log("Dataset prepared.")

        if get_x is None:
            get_x = GetX()
        if get_y is None:
            get_y = GetY()

        dls = get_dls(
            df,
            bs=bs,
            splitter=splitter,
            get_x=get_x,
            get_y=get_y,
            mean=mean,
            std=std
        )
        self._dls = dls

        self.__log("DataLoaders prepared.")

        if plot_class_distribution_and_batch:

            get_class_distribution(
                dls,
                plot=True,
                model_name='cumbersome'
            )
            plt.savefig(
                os.path.join(
                    self._dir_name,
                    self._DATA_DIR,
                    'dls_class_distribution.png'
                )
            )

            self.__log("Class distribution plot saved.")

            self._dls.show_batch()
            plt.savefig(
                os.path.join(
                    self._dir_name,
                    self._DATA_DIR,
                    'dls_sample_batch.png'
                )
            )

            self.__log("Sample batch plot saved.")

    def prepare_cumbersome_learner(
        self,
        model_cumbersome=None,
        to_cuda=True
    ):
        # model_cumbersome = xresnet50(
        #     pretrained=True,
        #     n_out=10
        # )

        if self._dls is None:
            raise RuntimeError(
                "Dataset not prepared. Run prepare_dataset() method first."
            )

        if model_cumbersome is None:
            raise ValueError(
                "model_cumbersome must be provided."
            )

        if to_cuda:
            model_cumbersome = model_cumbersome.to('cuda')

        l = Learner(
            self._dls,
            model_cumbersome,
            # which is the same as normal CrossEntropyLoss
            loss_func=CustomCrossEntropyLoss(act=SoftmaxTemp(t=1)),
            metrics=accuracy,
            cbs=CSVLogger(
                os.path.join(
                    self._dir_name,
                    self._HISTORIES_DIR,
                    'cumbersome_history.csv'
                ),
                append=True
            )
        )
        l.recorder.train_metrics = True
        l.recorder.valid_metrics = True

        self._learn_cumbersome = l

        self.__log("Cumbersome learner prepared.")

    def _train_learner(
        self,
        learner,
        n_epochs_while_freezed=3,
        lr_while_freezed=3e-3,
        n_epochs_while_unfreezed=4,
        lr_while_unfreezed=slice(1e-6, 1e-4)
    ):

        if learner is None:
            raise RuntimeError(
                "learner not prepared."
            )

        if n_epochs_while_freezed > 0:
            learner.fit_one_cycle(
                n_epochs_while_freezed,
                lr_max=lr_while_freezed
            )
        learner.unfreeze()
        learner.fit_one_cycle(
            n_epochs_while_unfreezed,
            lr_max=lr_while_unfreezed
        )

    def train_cumbersome_learner(
        self,
        **kwargs
    ):
        """
        n_epochs_while_freezed=3,
        lr_while_freezed=3e-3,
        n_epochs_while_unfreezed=4,
        lr_while_unfreezed=slice(1e-6, 1e-4)
        """

        self._train_learner(
            self._learn_cumbersome,
            **kwargs
        )

        self.__log("Cumbersome model learned.")

    def prepare_kd_conductor(
        self,
        t=4
    ):
        if self._learn_cumbersome is None:
            raise RuntimeError(
                "Model not prepared. Run prepare_cumbersome_model() method first and train it."
            )

        self._kd_conductor = KnowledgeDistillationConductor(
            self._learn_cumbersome,
            t=t,
            verbose=self._verbose
        )

        self.__log("Knowledge distillation conductor prepared.")

    def prepare_distillation_dataset(
        self,
        train_size_fraction=0.01,
        bs=32,
        splitter=ColSplitter(col='is_valid'),
        get_x=None,
        get_y=None,
        get_y_control=None,
        plot_class_distribution=False,
        mean=None,
        std=None
    ):
        if self._kd_conductor is None:
            raise RuntimeError(
                "Conductor not prepared. Run prepare_kd_conductor() method first."
            )
        
        if get_x is None:
            get_x = GetX()
        if get_y is None:
            get_y = GetY()

        self._df_distilled = self._kd_conductor.prepare_distilled_dataset(
            self._df,
            train_size_fraction=train_size_fraction,
            bs=bs,
            splitter=splitter,
            get_x=get_x,
            get_y=get_y,
        )

        if self._use_control_learner:
            self._dls_control = get_dls(
                self._df_distilled,
                bs=bs,
                splitter=splitter,
                get_x=get_x,
                get_y=get_y_control,
                mean=mean,
                std=std
            )

            self.__log("Control DataLoaders prepared.")

        if plot_class_distribution:

            get_class_distribution(
                self._kd_conductor._distilled_dls,
                plot=True,
                model_name='distilled'
            )
            plt.savefig(
                os.path.join(
                    self._dir_name,
                    self._DATA_DIR,
                    'dls_distilled_class_distribution.png'
                )
            )

            self.__log("Class distribution plot saved.")

    def prepare_distilled_learner(
        self,
        model_distilled=None,
        model_control=None,
        to_cuda=True
    ):
        if self._kd_conductor is None:
            raise RuntimeError(
                "Conductor not prepared. Run prepare_kd_conductor() method first."
            )

        if self._use_control_learner and self._dls_control is None:
            raise RuntimeError(
                "Dataset not prepared. Run prepare_distillation_dataset() method first."
            )

        if model_distilled is None:
            raise ValueError(
                "model_distilled must be provided."
            )

        if model_control is None and self._use_control_learner:
            raise ValueError(
                "model_control must be provided only if use_control_learner is True."
            )
        if model_control is not None and not self._use_control_learner:
            raise ValueError(
                "model_control must not be provided if use_control_learner is False."
            )

        if model_control is not None and to_cuda:
            model_control = model_control.to('cuda')

        if self._use_control_learner:
            self._learn_control = Learner(
                self._dls_control,
                model_control,
                loss_func=CrossEntropyLossFlat(),
                metrics=accuracy,
                cbs=CSVLogger(
                    os.path.join(
                        self._dir_name,
                        self._HISTORIES_DIR,
                        'control_history.csv'
                    ),
                    append=True
                )
            )
            self._learn_control.recorder.train_metrics = True
            self._learn_control.recorder.valid_metrics = True

            self.__log("Control learner prepared.")

        self._kd_conductor.prepare_distilled_learner(
            model_distilled=model_distilled,
            to_cuda=to_cuda,
            csv_log_path=os.path.join(
                self._dir_name,
                self._HISTORIES_DIR,
                'distilled_history.csv'
            )
        )

    def train_control_learner(
        self,
        **kwargs
    ):
        """
        n_epochs_while_freezed=3,
        lr_while_freezed=3e-3,
        n_epochs_while_unfreezed=4,
        lr_while_unfreezed=slice(1e-6, 1e-4)
        """

        if self._kd_conductor is None:
            raise RuntimeError(
                "Conductor not prepared. Run prepare_kd_conductor() method first."
            )

        if self._dls_control is None:
            raise RuntimeError(
                "Dataset not prepared. Run prepare_distillation_dataset() method first."
            )

        if self._learn_control is None and self._use_control_learner:
            raise RuntimeError(
                "Control learner not prepared. Run prepare_distilled_learner() method first."
            )

        self._train_learner(
            self._learn_control,
            **kwargs
        )

        self.__log("Control model learned.")

    def train_distilled_learner(
        self,
        **kwargs
    ):
        """
        n_epochs_while_freezed=3,
        lr_while_freezed=3e-3,
        n_epochs_while_unfreezed=4,
        lr_while_unfreezed=slice(1e-6, 1e-4)
        """

        if self._kd_conductor is None:
            raise RuntimeError(
                "Conductor not prepared. Run prepare_kd_conductor() method first."
            )

        if self._dls_control is None:
            raise RuntimeError(
                "Dataset not prepared. Run prepare_distillation_dataset() method first."
            )

        if self._learn_control is None and self._use_control_learner:
            raise RuntimeError(
                "Control learner not prepared. Run prepare_distilled_learner() method first."
            )

        self._kd_conductor.train_distilled_learner(
            **kwargs
        )

    def set_distilled_model_t(self, t=1):
        self._kd_conductor.set_distilled_model_t(t=t)

    def evaluate_model(self, model_name, return_full_history=False, ds_idx=1):
        self._check_model_name(model_name)

        if model_name == 'cumbersome':
            learn = self._learn_cumbersome
            dls = self._dls[ds_idx]
        elif model_name == 'control':
            learn = self._learn_control
            dls = self._dls_control[ds_idx]
        elif model_name == 'distilled':
            learn = self._kd_conductor._learn_distilled
            dls = self._kd_conductor._distilled_dls[ds_idx]

        interp = CustomClassificationInterpretation.from_learner(
            learn,
            dl=dls
        )
        interp.plot_confusion_matrix(
            figsize=(5, 5),
            title=f'Confusion matrix ({model_name})'
        )
        plt.savefig(
            os.path.join(
                self._dir_name,
                self._EVAL_DIR,
                f"confusion_matrix_{model_name}.png"
            )
        )

        df_history = pd.read_csv(
            os.path.join(
                self._dir_name,
                self._HISTORIES_DIR,
                f"{model_name}_history.csv"
            )
        )

        plot_history(df_history, model_name=model_name)
        plt.savefig(
            os.path.join(
                self._dir_name,
                self._EVAL_DIR,
                f"history_{model_name}.png"
            )
        )

        # print(learn.validate())
        #   not used because it returns the last epoch's metrics
        #   what is returned using df_history.iloc[-1]

        if return_full_history:
            return df_history
        return df_history.iloc[-1]

    def _check_model_name(self, model_name):
        if model_name not in ['cumbersome', 'control', 'distilled']:
            raise ValueError(
                "model_name must be one of the following: 'cumbersome', 'control', 'distilled'"
            )

    def _save_pickle(self, obj, f_name, dir_name='.'):
        with open(os.path.join(dir_name, f_name), "wb") as f:
            pickle.dump(obj, f)

    @classmethod
    def _load_pickle(cls, f_name, dir_name='.'):
        with open(os.path.join(dir_name, f_name), "rb") as f:
            return pickle.load(f)

    def _export_learn(self, learn, model_name, remove_cb=True):
        self._check_model_name(model_name)

        if remove_cb:
            cvs_logger_cb = learn.cbs.filter(
                lambda cb: isinstance(cb, CSVLogger)
            )
            learn.remove_cb(
                CSVLogger  # CSVLogger is not pickleable
            )
        learn.export(
            os.path.join(
                self._dir_name,
                self._MODELS_DIR,
                f"learn_{model_name}.pkl"
            )
        )
        if remove_cb:
            for cb in cvs_logger_cb:
                learn.add_cb(
                    cb
                )

    def _export_dls(self, dls_name):
        self._check_model_name(dls_name)
        if dls_name == 'cumbersome':
            dls_name = ''
            dls = self._dls
        elif dls_name == 'control':
            dls_name = '_' + dls_name
            dls = self._dls_control
        elif dls_name == 'distilled':
            dls_name = '_' + dls_name
            dls = self._kd_conductor._distilled_dls
        
        self._save_pickle(
            dls,
            f_name=f'dls{dls_name}.pkl',
            dir_name=os.path.join(
                self._dir_name, self._DATA_DIR
            )
        )

    def export_dlss(self):
        self._export_dls('cumbersome')

        if self._use_control_learner:
            self._export_dls('control')

        self._export_dls('distilled')

    def export_learns(self, remove_cb=True):
        self._export_learn(
            self._learn_cumbersome,
            'cumbersome',
            remove_cb=remove_cb
        )
        if self._use_control_learner:
            self._export_learn(
                self._learn_control,
                'control',
                remove_cb=remove_cb
            )
        self._export_learn(
            self._kd_conductor._learn_distilled,
            'distilled',
            remove_cb=remove_cb
        )

    def export_experiment(self):
        csv_logger_cbs = []
        for l in [self._learn_cumbersome, self._learn_control, self._kd_conductor._learn_distilled]:
            if l is not None:
                csv_logger_cbs.append(
                    l.cbs.filter(
                        lambda cb: isinstance(cb, CSVLogger)
                    )
                )
                l.remove_cb(
                    CSVLogger
                )

        # self.export_dls()
        # self.export_learns()
        self._save_pickle(
            self,
            f_name=f'{self._name}.pkl',
            dir_name=self._dir_name
        )

        for l, cbs in zip([self._learn_cumbersome, self._learn_control, self._kd_conductor._learn_distilled], csv_logger_cbs):
            if l is not None:
                for cb in cbs:
                    l.add_cb(
                        cb
                    )

    @classmethod
    def load_experiment(cls, f_name):
        return KDExperiment._load_pickle(
            f_name=f_name
        )
