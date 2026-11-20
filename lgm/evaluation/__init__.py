"""This module provides metrics for evaluating generative models.

We provide inception score, FID and improved precision/recall.

REFERENCES
Inception Score: https://proceedings.neurips.cc/paper_files/paper/2016/file/8a3363abe792db2d8761d6403605aeb7-Paper.pdf
FID: https://papers.nips.cc/paper/2017/hash/8a1d694707eb0fefe65871369074926d-Abstract.html
Original Precision & Recall: https://arxiv.org/abs/1806.00035
Improved version (implemented here):
https://research.nvidia.com/sites/default/files/pubs/2019-12_Improved-Precision-and/kynkaanniemi2019metric_paper.pdf
"""
from .core import fid_with_features, inception_score_with_features, precision_recall_with_features
from .features import homemade_features, official_features
from .wrappers import FeatureEvaluation, fid_reconstructions
