"""
Dataset, data loaders, and config builders for use with the :class:`~lobotomy.cli.trainer.Trainer`.

Overview
--------

For text-based data you should prepare your data by writing token IDs to numpy arrays on disk, using
the
`Dolma toolkit <https://allenai.github.io/dolma/>`_ for example.
Then configure and build your dataset and data loader using either the
:mod:`lobotomy.data.composable` API or one of the
:class:`~lobotomy.data.numpy_dataset.NumpyDatasetConfigBase` builders
(e.g. :class:`~lobotomy.data.numpy_dataset.NumpyFSLDatasetConfig`) with the
:class:`~lobotomy.data.data_loader.NumpyDataLoaderConfig`
builder. Data loaders can be passed to :meth:`TrainerConfig.build()
<lobotomy.cli.trainer.TrainerConfig.build>`.

Choosing how to describe a mix
------------------------------

There are two supported ways to combine several shards into one training set:

1. :class:`~lobotomy.data.mixes.DataMix` for the names the pretrainer and experiment
drivers already know. Each member is a manifest under ``lobotomy/data/mixes/<name>.txt``
with one shard per line, as ``label,path`` or ``label,data_root,path``. Use this when a
named mix already describes the data you want.
2. :mod:`lobotomy.data.composable` for programmatic mixing. ``MixingTokenSource``,
``MixingDocumentSource``, and ``MixingInstanceSource`` compose recursively with ratios,
labels, and repetition limits. Use this when a named manifest does not fit.
"""

from lobotomy.modeling.tokenizer import TokenizerConfig, TokenizerName

from . import composable
from .collator import DataCollator, PaddingDirection
from .data_loader import (
    DataLoaderBase,
    DataLoaderConfig,
    NumpyDataLoaderBase,
    NumpyDataLoaderConfig,
    NumpyFSLDataLoader,
    NumpyVSLDataLoader,
    TextDataLoaderBase,
)
from .mixes import DataMix, DataMixBase
from .numpy_dataset import (
    InstanceFilterConfig,
    NumpyDatasetBase,
    NumpyDatasetConfig,
    NumpyFSLDataset,
    NumpyFSLDatasetBase,
    NumpyFSLDatasetConfig,
    NumpyInterleavedFSLDatasetConfig,
    NumpyPackedFSLDataset,
    NumpyPackedFSLDatasetConfig,
    NumpyPaddedFSLDataset,
    NumpyPaddedFSLDatasetConfig,
    NumpyVSLDataset,
    NumpyVSLDatasetConfig,
    VSLCurriculum,
    VSLCurriculumConfig,
    VSLCurriculumType,
    VSLGrowLinearCurriculum,
    VSLGrowP2Curriculum,
    VSLGrowthCurriculum,
    VSLNaturalCurriculum,
)
from .patch_data_loader import PatchDataLoader
from .predownload import predownload_data, predownload_eval_data
from .train_mixes import DATA_MIXES
from .types import LongDocStrategy, NumpyDatasetDType

__all__ = [
    "DATA_MIXES",
    "DataCollator",
    "DataLoaderBase",
    "DataLoaderConfig",
    "DataMix",
    "DataMixBase",
    "InstanceFilterConfig",
    "LongDocStrategy",
    "NumpyDataLoaderBase",
    "NumpyDataLoaderConfig",
    "NumpyDatasetBase",
    "NumpyDatasetConfig",
    "NumpyDatasetDType",
    "NumpyFSLDataLoader",
    "NumpyFSLDataset",
    "NumpyFSLDatasetBase",
    "NumpyFSLDatasetConfig",
    "NumpyInterleavedFSLDatasetConfig",
    "NumpyPackedFSLDataset",
    "NumpyPackedFSLDatasetConfig",
    "NumpyPaddedFSLDataset",
    "NumpyPaddedFSLDatasetConfig",
    "NumpyVSLDataLoader",
    "NumpyVSLDataset",
    "NumpyVSLDatasetConfig",
    "PaddingDirection",
    "PatchDataLoader",
    "TextDataLoaderBase",
    "TokenizerConfig",
    "TokenizerName",
    "VSLCurriculum",
    "VSLCurriculumConfig",
    "VSLCurriculumType",
    "VSLGrowLinearCurriculum",
    "VSLGrowP2Curriculum",
    "VSLGrowthCurriculum",
    "VSLNaturalCurriculum",
    "composable",
    "predownload_data",
    "predownload_eval_data",
]
