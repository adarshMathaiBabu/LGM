"""Custom callbacks to augment the training process.

As a rough guide:
- FitInfo, HyperParamLogger, EMAModel can always be added. The latter isn't tested thoroughly,
  especially with regards to buffers, and it may cause noticeable overhead.
- BestCheckpoint can usually be added, but for some model types, there isn't really a good metric to
  use. Examples for this are RBMs or GANs. Probably better to leave this out for those models.
- Any generative model may use `GenerationLogging` and `GenerativeMetrics`, but recommended not to
  use this every epoch.
- Autoencoders of any type should add `ReconstructionLogging`. Note that VAEs are both generative
  and autoencoders, so the last point also applies.
- Classifiers (for evaluation) can add `ClassificationLogging`. You should probably use our
  provided checkpoints rather than training your own, so you can probably ignore this one.
"""
from .evaluation import GenerativeMetrics
from .image import ClassificationLogging, GenerationLogging, ReconstructionLogging
from .logging import FitInfo, HyperParamLogger
from .saving import BestCheckpoint, EMAModel
