"""Core computations for the various evaluation metrics.

All of these work on previously extracted features. Best used through the wrapper in the `wrappers`
module.
"""
import math

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from lgm.ops import squared_distances
from lgm.types import (DistanceMatrixFloat, SquareMatrixFloat, TabularBatchFloat, ScalarFloat,
                       VectorFloat)


def fid_with_features(real_features: TabularBatchFloat,
                      generated_features: TabularBatchFloat,
                      float64: bool = True,
                      symmetry_hack: bool = True,
                      eps: float = 0.) -> ScalarFloat:
    """Core FID computation.
    
    Adapted to torch from the original numpy:
    https://github.com/bioinf-jku/TTUR/blob/master/fid.py

    Parameters:
        real_features: `(N x D)` tensor of features for real data.
        generated_features: `(M x D)` (`M` may be != `N`) features for generated data.
        float64: If True, computations are done at 64-bit precision. Since numerics can be
            challenging, this is probably best to keep on.
        symmetry_hack: If `True`, try extra hard to make theoretically symmetric matrices actually
            symmetric. Best to keep this on.
        eps: Optional stability constant; eigenvalues are clamped above this value. Must be `>= 0`.
            Note that this will technically change the feature statistics, and can thus influence
            metrics beyond just "fixing numerics" the way that `symmetry_hack` does.
    
    Returns:
        Scalar FID score.
    """
    if float64:
        real_features = real_features.double()
        generated_features = generated_features.double()
    mu1 = real_features.mean(axis=0)
    mu2 = generated_features.mean(axis=0)
    mean_diff = mu1 - mu2

    sigma1 = torch.cov(real_features.T)
    sigma2 = torch.cov(generated_features.T)
    if symmetry_hack:
        sigma1 = (sigma1 + sigma1.T) / 2
        sigma2 = (sigma2 + sigma2.T) / 2

    sigma1_sqrt = matrix_sqrt_psd(sigma1, eps)
    middle = sigma1_sqrt @ sigma2 @ sigma1_sqrt
    if symmetry_hack:
        middle = (middle + middle.T) / 2
    covmean = matrix_sqrt_psd(middle, eps)

    return (mean_diff @ mean_diff 
            + torch.trace(sigma1)
            + torch.trace(sigma2)
            - 2 * torch.trace(covmean))


def matrix_sqrt_psd(matrix: SquareMatrixFloat,
                    eps: float = 0.) -> SquareMatrixFloat:
    """Computes matrix square-root... apparently.
    
    I got this from ChatGPT okay? Sorry.

    Parameters:
        matrix: Square matrix input.
        eps: Optional stability constant; eigenvalues are clamped above this value. Must be `>= 0`.

    Raises:
        ValueError: If eps is < 0.
    """
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    eigenvalues, eigenvectors = torch.linalg.eigh(matrix)
    eigenvalues = eigenvalues.clamp(min=eps)
    return (eigenvectors * eigenvalues.sqrt().unsqueeze(0)) @ eigenvectors.T


def inception_score_with_features(classifier_head: nn.Module,
                                  generated_features: TabularBatchFloat,
                                  batch_size: int,
                                  float64: bool = True,
                                  use_tqdm: bool = False) -> ScalarFloat:
    """Computes the Inception Score, but from pre-computed features.

    Parameters:
        classifier_head: Shallow classifier network based on pre-computed features. Should be
            whatever you left off the feature extractor for FID/precision-recall. For example, if
            you did `model[:-k]` for the extractor, the head should be `model[-k:]`. Often just a
            single `Linear` layer.
        generated_features: `(N x D)` tensor of features for generated data.
        batch_size: Batch size for what we put into `classifier_head`.
        float64: If `True`, computations are done at 64-bit precision. 
        use_tqdm: Show progressbar or not.

    Returns:
        Scalar inception score.
    """
    device = next(classifier_head.parameters()).device
    n_batches = int(np.ceil(len(generated_features) / batch_size))
    log_probabilities = []
    with torch.inference_mode():
        for batch_ind in tqdm(range(n_batches),
                              desc="Computing generated classifications",
                              disable=not use_tqdm):
            start_ind = batch_ind * batch_size
            batch = generated_features[start_ind:start_ind + batch_size]
            gen_output_batch = torch.log_softmax(classifier_head(batch.to(device)),
                                                 dim=1)
            log_probabilities.append(gen_output_batch)
    return inception_base(torch.concatenate(log_probabilities), float64=float64)


def inception_base(log_probabilities: TabularBatchFloat,
                   float64: bool = False) -> ScalarFloat:
    """Core logic for the Inception Score.
    
    Parameters:
        log_probabilities: Should be a tensor of log-probs returned from a classifier for a set of
            generated data.
        float64: If `True`, computations are done at 64-bit precision. 

    Returns:
        Scalar inception score.
    """
    if float64:
        log_probabilities = log_probabilities.double()
    probabilities = torch.exp(log_probabilities)
    # funny trick
    log_mean_probs = (torch.logsumexp(log_probabilities, dim=0, keepdim=True)
                      - math.log(log_probabilities.shape[0]))
    klds = (probabilities * (log_probabilities - log_mean_probs)).sum(dim=1)
    return torch.exp(klds.mean())


def precision_recall_with_features(real_features: TabularBatchFloat,
                                   generated_features: TabularBatchFloat,
                                   batch_size: int,
                                   k: int,
                                   float64: bool = True,
                                   use_tqdm: bool = False) -> dict[str, VectorFloat]:
    """Computes precision, recall and their harmonic mean (F-Score) for generative models.

    This method is based on approximate manifolds estimated via k-nearest neighbors. Since `k` is
    somewhat arbitrary, we compute results for all values up to the specified `k`. You then have two
    options, basically:
    - Choose one `k` and compare all models with respect to this `k`, always.
    - Compare the entire curves in some way, or average over the different values.

    The original paper proposes simply using `k=3`.

    Parameters:
        real_features: `(N x D)` array of real data features.
        generated_features: `(M x D)` array of generated data features.
        batch_size: Distance matrices are computed for this batch size. Since the matrix will be
            this squared, it shouldn't be too crazy large.
        k: Metrics are computed for all `k` up to and including this value.
        float64: If `True`, computations are done at 64-bit precision. 
        use_tqdm: If `True`, print progress bars for the different steps.

    Returns:
        Dict mapping metric name to 1D tensor containing metric values for the different `k`.
    """
    if float64:
        real_features = real_features.double()
        generated_features = generated_features.double()
    precision = manifold_compare(real_features, generated_features, batch_size, k, use_tqdm)
    recall = manifold_compare(generated_features, real_features, batch_size, k, use_tqdm)
    fscore = 2*precision*recall / (precision + recall)
    return {"precisions": precision, "recalls": recall, "fscores": fscore}


def manifold_compare(truth_features: TabularBatchFloat,
                     compare_features: TabularBatchFloat,
                     batch_size: int,
                     k: int,
                     use_tqdm: bool = False) -> VectorFloat:
    """Estimates overlap between two distributions.
    
    The "real" manifold is first estimated. Then, for each sample in the distribution we want to
    compare to the target one, we check the istances to all samples in the real distribution, and
    for each real one, compare that to how close the compared sample is to other samples in the real
    distribution. If the distance between compared and real sample is lower than the k-th smallest
    distance between the real sample and other real ones, we count a match. At the end, we return
    the proportion of matches. This has two special cases:
    - Target real data, compare generated: Computes precision.
    - Target generated data, compare real: Computes recall.

    Parameters:
        truth_features: Features for "reference" manifold that should be compared to.
        compare_features: Features that you want to compare to the reference manifold.
        Remaining: See `precision_recall_with_features()`.

    Returns:
        Vector of manifold overlap proportions for the different `k`.
    """
    truth_manifold = manifold_estimate(truth_features, batch_size, k, use_tqdm)

    def summary_fn(distances: DistanceMatrixFloat) -> TabularBatchFloat:
        full_comparison = distances[:, :, torch.newaxis] <= truth_manifold
        in_manifold = torch.any(full_comparison, dim=1).to(torch.float32)
        return in_manifold

    in_manifold = batched_distances_summary(compare_features, truth_features,
                                            batch_size, summary_fn, k,
                                            "Comparing manifold" if use_tqdm else "")
    in_count = in_manifold.sum(dim=0)
    return in_count / compare_features.shape[0]


def manifold_estimate(features: TabularBatchFloat,
                      batch_size: int,
                      k: int,
                      use_tqdm: bool = False) -> TabularBatchFloat:
    """Estimates manifold of a distribution represented by features via k-nearest neighbors.
    
    This computes the distance between each feature vector and all other feature vectors, and
    records the `k` smallest distances for each. This estimates the manifold by showing how close
    samples are to each other.

    Parameters:
        features: `(N x D)` feature matrix to compare "with itself".
        Remaining: See `precision_recall_with_features`.

    Returns:
        `(N x K)` matrix containing for each data point the distances to the `k` closest points.
    """
    def summary_fn(distances: DistanceMatrixFloat) -> TabularBatchFloat:
        # k+1 and index from 1 to exclude distance from point to itself
        return torch.topk(distances, k + 1, largest=False).values[:, 1:]
    
    return batched_distances_summary(features, features,
                                     batch_size, summary_fn, k,
                                     "Approximating manifold" if use_tqdm else "")


def batched_distances_summary(row_features: TabularBatchFloat,
                              column_features: TabularBatchFloat,
                              batch_size: int,
                              summary_fn,
                              k: int,
                              tqdm_description: str) -> TabularBatchFloat:
    """Compute distances between all points in two sets of features and summarizes them in some way.

    This is needed for both manifold functions above, so we wrote a unified function. This makes the
    code harder to understand than a more explicit implementation, but significantly reduces code
    duplication.

    Parameters:
        row_features: `(N x D)` features to compute distances from.
        column_features: `(M x D)` features to compute distances to.
        summary_fn: Function taking an `(N x M)` distance matrix and returning an `(M x K)`
            "summary". What this is depends on the use case. For `manifold_estimate`, this simply
            extracts the `k` smallest distances from each row. For `manifold_compare`, this checks
            whether each distance is smaller than the k-smallest distance of the column manifold.
        Remaining: See `precision_recall_with_features`.

    Returns:
        `(N x K)` matrix that is the "summarized" version of the `(N x M)` distance matrix.
    """
    n_row_batches = int(np.ceil(len(row_features) / batch_size))
    n_col_batches = int(np.ceil(len(column_features) / batch_size))
    summarized = torch.zeros(row_features.shape[0], k)

    for row_batch_ind in tqdm(range(n_row_batches), desc=tqdm_description,
                              disable=not tqdm_description):
        row_start_ind = row_batch_ind * batch_size
        row_batch = row_features[row_start_ind:row_start_ind + batch_size]
        row_distances = torch.zeros(row_batch.shape[0], column_features.shape[0])
        
        for col_batch_ind in range(n_col_batches):
            col_start_ind = col_batch_ind * batch_size
            col_batch = column_features[col_start_ind:col_start_ind + batch_size]
            batch_dists = squared_distances(row_batch, col_batch)
            row_distances[:, col_start_ind:col_start_ind + batch_size] = batch_dists
        summarized[row_start_ind:row_start_ind + batch_size] = summary_fn(row_distances)
    return summarized
