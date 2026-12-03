"""Functionalities to prepare models for feature-based evaluations such as FID."""
from pathlib import Path

from torch import nn
from torchvision.models import Inception_V3_Weights, inception_v3
from torchvision.transforms.v2 import Normalize

from lgm.models.classifier import ClassifierTrainingModule


def homemade_features(checkpoint_path: str | Path,
                      compile: bool = True) -> tuple[nn.Module, nn.Module]:
    """Returns our own pretrained model for generative model metrics such as FID.

    The "official" metrics require the `InceptionV3` model trained on Imagenet, but this does not
    make sense for datasets like MNIST. For that reason, we may use our own models instead.  
    To get the feature extractor, we choose the quick but dirty route of replacing the final
    classifier layer by an identity function. The layer is extracted beforehand and returned
    separately to get the classifier head.

    Parameters:
        checkpoint_path: Path to stored checkpoint of pretrained `CNNClassifier` model for the
            correct dataset. You will most likely want to use the checkpoints we uploaded for you;
            different checkpoints lead to metrics not being comparable at all!
        compile: If `True`, feature extractor and classifier are compiled.

    Returns:
        Tuple with the feature extractor and the classifier head.
    """
    lightning_module = ClassifierTrainingModule.load_from_checkpoint(checkpoint_path)
    for param in lightning_module.parameters():
        param.requires_grad = False

    extractor = lightning_module.model
    classifier = extractor.head[-1]
    extractor.head[-1] = nn.Identity()

    if compile:
        extractor.compile()
        classifier.compile()
    return extractor.eval(), classifier.eval()


def official_features(compile: bool = True) -> tuple[nn.Module, nn.Module]:
    """Get feature network for "official" evaluation with metrics such as FID.
    
    Useful to get values that are somewhat comparable to literature, as well as being necessary for
    datasets where we don't have (and can't train) a classifier, such as Flickr faces or STL10.
    
    NOTE that, while this follows the official "protocol", the values you get may still not be
    comparable to literature due to small discrepancies in model weights, order of operations, etc.
    However, as long as you stick to a consistent protocol within this class, results are at least
    internally comparable.

    Parameters:
        compile: If `True`, feature extractor and classifier are compiled.
    
    Returns:
        Tuple with the feature extractor and the classifier head.
    """
    extractor = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
    for param in extractor.parameters():
        param.requires_grad = False

    classifier = extractor.fc
    extractor.fc = nn.Identity()

    upsample = 299    
    normalizer = Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    upsample_net = nn.Sequential(nn.Upsample(size=upsample, mode="bilinear"),
                                 normalizer,
                                 extractor)
    if compile:
        classifier.compile()
        upsample_net.compile()
    return upsample_net.eval(), classifier.eval()
