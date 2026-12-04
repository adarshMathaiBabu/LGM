"""Your one-stop-shop for the various evaluation metrics like FID or Precision/Recall."""
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from tqdm.auto import tqdm

from lgm.types import DataBatchFloat, DataTransform, LabelBatch, TabularBatchFloat
from .core import fid_with_features, inception_score_with_features, precision_recall_with_features


class FeatureEvaluation:
    """Bundle FID, Inception Score, and Precision/Recall in an efficient way.

    If you want to compute multiple metrics, it is much more efficient to only generate one set of
    samples, extract real and generated features, and re-use them for all metrics. In fact, real
    features only need to be computed a single time, rather than for each evaluation run. That's
    what this object does. It can be configured to compute various combinations of the three metrics
    depending on which arguments are provided."""
    def __init__(self,
                 feature_extractor: nn.Module,
                 dataloader: torch.utils.data.DataLoader[tuple[DataBatchFloat, LabelBatch]] | None,
                 batch_size: int | None = None,
                 p_r_f_k: int | None = 3,
                 classifier_head: nn.Module | None = None,
                 clip_output: tuple[float, float] | None = (0., 1.),
                 use_tqdm: bool = False):
        """Configure the evaluator.
        
        Parameters:
            feature_extractor: A module acting as the feature extractor to compute all metrics on.
                Usually a classifier minus the "classification head", e.g. computing everything up
                to and including global average pooling and flattening. You MUST make sure the model
                is on the correct device (GPU)!
            dataloader: Should provide the real data to compare to. Must be provided to compute FID
                or Precision/Recall -- can be skipped if only Inception Score is desired. It is also
                possible to later assign the attribute via the `inject_dataloader` method. This is
                useful in callbacks, where the dataloader is not avaialble at initialization time.
            batch_size: Used in various places: How many samples to generate at once, for the
                `classifier_head` for Inception Score, and for the batched distance matrix
                computation for Precision/Recall. If not provided, use the dataloader batch size.
            p_r_f_k: `k` for the top-k distance used in Precision/Recall. Will only report the value
                for this `k`, not any smaller ones. If not given, Precision/Recall is not computed.
            classifier_head: See `core.inception_score_with_features`. If this argument is not
                given, Inception Score will not be computed.
            clip_output: If given, clip generated data to this range (after `inversion_fn` has been
                applied).
            use_tqdm: If `True`, display progress bars.
        """
        self.feature_extractor = feature_extractor.eval()
        self.dataloader = dataloader
        self.batch_size = batch_size
        if dataloader is not None:
            if batch_size is None:
                self.batch_size = dataloader.batch_size
        self.clip_output = clip_output

        self.p_r_f_k = p_r_f_k
        self.classifier_head = classifier_head.eval() if classifier_head is not None else None
        self.use_tqdm = use_tqdm
        self.real_features = None

    def inject_dataloader(self,
                          dataloader: torch.utils.data.DataLoader[tuple[DataBatchFloat,
                                                                        LabelBatch]]):
        """Set the dataloader attribute after the fact.
        
        This is mainly intended for use in callbacks, where the dataloader is not available at
        initalization. This also sets the `batch_size `attribute if it is `None`.

        Parameters:
            dataloader: The `DataLoader`! Who would have thought.
        """
        self.dataloader = dataloader
        if self.batch_size is None:
            self.batch_size = dataloader.batch_size

    def get_real_features(self,
                          inversion_fn: DataTransform | None = None) -> TabularBatchFloat:
        """Compute and store features on real data.

        The first time this is called, features are computed and stored. Subsequent class will
        simply return the stored matrix. If you require re-computation of features for whatever
        reason, you can set `self.real_features` to `None`.

        Parameters:
            inversion_fn: See `get_generated_features()` method.

        Returns:
            `(N x D)` matrix of features.
        """
        if self.real_features is not None:
            return self.real_features

        features = []
        device = next(self.feature_extractor.parameters()).device
        with torch.inference_mode():
            # manual progressbar required due to multiprocessing in dataloaders
            with tqdm(total=len(self.dataloader),
                      desc="Computing real features",
                      disable=not self.use_tqdm) as progressbar:
                for batch, _ in self.dataloader:
                    batch = batch.to(device, non_blocking=True)
                    if inversion_fn is not None:
                        batch = inversion_fn(batch)
                    real_feature_batch = self.feature_extractor(batch)
                    features.append(real_feature_batch)
                    progressbar.update(1)
        self.real_features = torch.concatenate(features)
        return self.real_features

    def get_generated_features(self,
                               generate_fn: Callable[[int], DataBatchFloat],
                               n_samples: int | None = None,
                               inversion_fn: DataTransform | None = None) -> TabularBatchFloat:
        """Generate a bunch of samples and extract features.
        
        Parameters:
            generate_fn: Function that accepts an `n_samples` argument and generates as many data
                points. Usually a model's `generate()` function, or a thin wrapper around it, for
                example setting keyword arguments to specific values.
            n_samples: How many samples to generate in total. If not given, generate as many as
                there are real data points in the dataloader's dataset. Note that the number is
                rounded up in case it is not divisible by the dataloader batch size, so there may be
                slightly more generated samples than given, or than there is real data.
            inversion_fn: If the generator was trained on rescaled/normalized data, this must be
                inverted, as the classifiers generally expected "standard" scaling for data, e.g.
                `[0, 1]` for images. This function should do that. Can usually be the `invert()`
                function of a `normalizer` object.

        Returns:
            `(N x D)` matrix of features. Does NOT return the actual generations.
        """
        if n_samples is None:
            n_samples = len(self.dataloader.dataset)
        batches_to_gen = int(np.ceil(n_samples / self.batch_size))
        generated_features = []
        device = next(self.feature_extractor.parameters()).device
        with torch.inference_mode():
            for _ in tqdm(range(batches_to_gen),
                          desc="Generating & computing features",
                          disable=not self.use_tqdm):
                generated = generate_fn(self.batch_size)
                if inversion_fn is not None:
                    generated = inversion_fn(generated)
                if self.clip_output is not None:
                    generated = torch.clip(generated, self.clip_output[0], self.clip_output[1])
                gen_feature_batch = self.feature_extractor(generated.to(device))
                generated_features.append(gen_feature_batch)
        return torch.concatenate(generated_features)

    def evaluate(self,
                 generate_fn: Callable[[int], DataBatchFloat],
                 n_samples: int | None = None,
                 inversion_fn: DataTransform | None = None) -> dict[str, float]:
        """Compute all desired metrics.

        Parameters:
            See: `get_generated_features()` method.
        
        Returns:
            Dictionary mapping metric names to scalar values.
        """
        # TODO skip real features if no dataloader
        real_features = self.get_real_features(inversion_fn)
        generated_features = self.get_generated_features(generate_fn,
                                                         n_samples,
                                                         inversion_fn)

        try:
            fid_score = fid_with_features(real_features, generated_features).item()
        except torch.linalg.LinAlgError:
            fid_score = float("nan")
        metrics = {"fid": fid_score}

        if self.p_r_f_k is not None:
            p_r_f = precision_recall_with_features(real_features,
                                                   generated_features,
                                                   batch_size=self.batch_size,
                                                   k=self.p_r_f_k,
                                                   use_tqdm=self.use_tqdm)
            metrics["precision"] = p_r_f["precisions"][self.p_r_f_k - 1].item()
            metrics["recall"] = p_r_f["recalls"][self.p_r_f_k - 1].item()
            metrics["fscore"] = p_r_f["fscores"][self.p_r_f_k - 1].item()

        if self.classifier_head is not None:
            inception_score = inception_score_with_features(self.classifier_head,
                                                            generated_features,
                                                            batch_size=self.batch_size,
                                                            use_tqdm=self.use_tqdm)
            metrics["inception_score"] = inception_score.item()
        return metrics


def fid_reconstructions(feature_extractor: nn.Module,
                        reconstructor: nn.Module,
                        dataloader: torch.utils.data.DataLoader[tuple[DataBatchFloat, LabelBatch]],
                        return_features: bool = False,
                        use_tqdm: bool = False) -> float | tuple[float, np.ndarray, np.ndarray]:
    """Compute FID, but for reconstructions rather than pure generations.
    
    This provides a unified measure to compare, for example, VAEs with auxiliary GAN losses and ones
    that don't have it. The former will usually have worse reconstruction losses, even if their
    outputs may subjectively look better. But NOTE that this does *not* compare *pairs* of inputs
    and reconstructions, only the overall distributions.

    TODO restructure this into metrics object

    Parameters:
        reconstructor: Model that takes a batch of data and returns reconstructions.
        Remaining: Like fid().

    Returns:
        See fid().
    """
    feature_extractor.eval()
    reconstructor.eval()
    real_features = []
    reconstructed_features = []
    device = next(feature_extractor.parameters()).device
    with torch.inference_mode():
        # manual progressbar required due to multiprocessing in dataloaders
        with tqdm(total=len(dataloader), desc="Computing real & reconstructed features",
                  disable=not use_tqdm) as progressbar:
            for batch, _ in dataloader:
                batch = batch.to(device, non_blocking=True)
                real_feature_batch = feature_extractor(batch)
                real_features.append(real_feature_batch.cpu().numpy())

                reconstructed = reconstructor(batch)
                reconstructed_feature_batch = feature_extractor(reconstructed)
                reconstructed_features.append(reconstructed_feature_batch.cpu().numpy())
                progressbar.update(1)
    real_features = np.concatenate(real_features)
    reconstructed_features = np.concatenate(reconstructed_features)
    fid_score = fid_with_features(real_features, reconstructed_features)
    if return_features:
        return fid_score, real_features, reconstructed_features
    else:
        return fid_score
