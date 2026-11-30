#!/bin/bash

# Train the FashionMNIST VQVAE first, then the same model with a PatchGAN.
# The second run starts only if the first one succeeds.
set -e

DRIVE_ROOT="/content/drive/MyDrive/LGM/lightning_logs/vqgan/fashion"
LOGGER_ARGS=()

# Drive must already be mounted. This only chooses where checkpoints are written.
if [ -d /content/drive/MyDrive ]; then
    mkdir -p "$DRIVE_ROOT"
    LOGGER_ARGS=(--trainer.logger.init_args.save_dir "$DRIVE_ROOT")
    echo "Checkpoints will be written to ${DRIVE_ROOT}"
else
    echo "Google Drive is not mounted. Checkpoints stay in lightning_logs/."
fi

CONFIGS=(
    "config/vqgan/fashion.yaml"
    "config/vqgan/fashionwithGAN.yaml"
)

for CONFIG in "${CONFIGS[@]}"
do
    echo "Running ${CONFIG}..."
    python3 train.py fit --config "$CONFIG" "${LOGGER_ARGS[@]}"
done
