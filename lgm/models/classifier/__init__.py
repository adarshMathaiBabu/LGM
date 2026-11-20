"""Module for classifier models.

You should be familiar with these. The main reason we include them in this repository is so that we
can train feature extractors for evaluation measures such as FID. Besides, it can also be
instructive to see how we can use the same framework for both discriminative and generative models.
"""
from .model import CNNClassifier
from .training import ClassifierTrainingModule
