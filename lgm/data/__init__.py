"""Provides various datasets, dataloaders, and transforms.

At the time of writing, we only have `ImageDataModule` for... images. We may add support for audio
datasets in the future.
"""
from .code import CodeDataModule
from .image import ImageDataModule
from .transforms import (AdaptiveCenterCrop, Binarize, Identity, Logit, Normalize, ToGrayscale,
                         Transpose, UniformDequantize)
from .utils import dataset_mean_std
