"""Dataset implementation specifically for LARP models."""
from pathlib import Path
from typing import Literal, override

import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities import rank_zero_info
from torch.utils.data import DataLoader, StackDataset
from torchvision.transforms.v2 import Transform
from torchvision.transforms.v2.functional import horizontal_flip

from lgm.types import ImageBatchIndex, LabelBatch
from .image import ImageDataModule


class CodeDataModule(LightningDataModule):
    """Data module that pre-encodes data to VQVAE code indices.
    
    It is recommended to use this with the LARP model, rather than using `encode_on_the_fly`. While
    this causes a significant startup delay, training will then be much faster, as the data batches
    are not re-encoded each epoch. An even more efficient approach would be to cache results for
    later re-use, but we haven't implemented that yet.
    """
    @override
    def __init__(self,
                 dataset: str,
                 encoder_path: Path | str,
                 encoder_device: str,
                 batch_size: int,
                 num_workers: int = 0,
                 persistent_workers: bool = True,
                 root: str = "data",
                 resize: int | None = None,
                 normalize: Literal["center", "mean_std_global",
                                    "mean_std_channel", "mean_std_dim"] | float | None = None,
                 augment_transforms: list[Transform] | None = None,
                 additional_transforms: list[Transform] | None = None):
        super().__init__()
        self.save_hyperparameters()
        self.image_data = ImageDataModule(dataset=dataset,
                                          batch_size=batch_size,
                                          num_workers=num_workers,
                                          root=root,
                                          resize=resize,
                                          normalize=normalize,
                                          augment_transforms=augment_transforms,
                                          additional_transforms=additional_transforms,
                                          no_flip=True)
        self.normalizer = None
        self.dataset = dataset
        self.batch_size = batch_size

        self.num_workers = num_workers
        self.persistent_workers = persistent_workers

        self.encoder_path = encoder_path
        self.encoder_device = encoder_device

    @override
    def prepare_data(self):
        # import in here to avoid circular import :(
        from lgm.models.vqgan import VQGANTrainingModule

        self.image_data.prepare_data()
        self.image_data.setup()
        self.normalizer = self.image_data.normalizer  # needed for proper plotting

        encoder = VQGANTrainingModule.load_from_checkpoint(self.encoder_path).model.vqvae
        encoder = encoder.to(self.encoder_device).eval()

        rank_zero_info("Encoding test data...")
        self.test_encoded = []
        self.test_labels = []
        with torch.inference_mode():
            for test_batch, test_label_batch in self.image_data.test_dataloader():
                self.test_encoded.append(
                    encoder.enquantize(test_batch.to(self.encoder_device)).to("cpu"))
                self.test_labels.append(test_label_batch)
        self.test_encoded = torch.cat(self.test_encoded, dim=0)
        self.test_labels = torch.cat(self.test_labels, dim=0)

        rank_zero_info("Encoding train data...")
        self.train_encoded = []
        self.train_labels = []
        with torch.inference_mode():
            for train_batch, train_label_batch in self.image_data.train_dataloader():
                self.train_encoded.append(
                    encoder.enquantize(train_batch.to(self.encoder_device)).to("cpu"))
                self.train_labels.append(train_label_batch)
        self.train_encoded = torch.cat(self.train_encoded, dim=0)
        self.train_labels = torch.cat(self.train_labels, dim=0)

        if self.image_data.do_flip:
            rank_zero_info("Encoding flipped train data...")
            train_encoded_flipped = []
            train_labels_flipped = []
            with torch.inference_mode():
                for train_batch, train_label_batch in self.image_data.train_dataloader():
                    batch_flipped = horizontal_flip(train_batch)
                    train_encoded_flipped.append(
                        encoder.enquantize(batch_flipped.to(self.encoder_device)).to("cpu"))
                    train_labels_flipped.append(train_label_batch)
            train_encoded_flipped = torch.cat(train_encoded_flipped, dim=0)
            train_labels_flipped = torch.cat(train_labels_flipped, dim=0)

            self.train_encoded = torch.cat((self.train_encoded, train_encoded_flipped), dim=0)
            self.train_labels = torch.cat((self.train_labels, train_labels_flipped), dim=0)

    @override
    def setup(self,
              stage: str | None = None):
        self.train_data = StackDataset(self.train_encoded, self.train_labels)
        self.test_data = StackDataset(self.test_encoded, self.test_labels)

    @override
    def train_dataloader(self) -> DataLoader[tuple[ImageBatchIndex, LabelBatch]]:
        return DataLoader(self.train_data,
                          batch_size=self.batch_size,
                          pin_memory=True,
                          num_workers=self.num_workers,
                          persistent_workers=self.persistent_workers,
                          shuffle=True,
                          drop_last=True)

    @override
    def val_dataloader(self) -> DataLoader[tuple[ImageBatchIndex, LabelBatch]]:
        return DataLoader(self.test_data,
                          batch_size=self.batch_size,
                          pin_memory=True,
                          num_workers=self.num_workers,
                          persistent_workers=self.persistent_workers)
    
    @override
    def test_dataloader(self) -> DataLoader[tuple[ImageBatchIndex, LabelBatch]]:
        return self.val_dataloader()
    
    @override
    def predict_dataloader(self) -> DataLoader[tuple[ImageBatchIndex, LabelBatch]]:
        return self.val_dataloader()
