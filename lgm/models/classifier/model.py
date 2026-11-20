"""This implements a CNN-based classifier.

Other architectures would certainly be possible, but you should get away with CNNs for pretty much
anything we care about in this class.
"""
from typing import override

from lgm.layers import EncoderConfig, EncoderNet


class CNNClassifier(EncoderNet):
    """Does what it says on the tin."""
    @override
    def __init__(self,
                 config: EncoderConfig):
        """Configure the module.
        
        Parameters:
            config: `EncoderConfig` for the network. Note that `n_outputs` must be correctly chosen
                for the dataset this model will be trained on!
        """
        super().__init__(config)
