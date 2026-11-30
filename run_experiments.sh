#!/bin/bash

# Train the FashionMNIST VQVAE first, then the same model with a PatchGAN.
# The second run starts only if the first one succeeds.
set -e

DRIVE_ROOT="/content/drive/MyDrive/LGM/lightning_logs/vqgan/fashion"
LOGGER_ARGS=()

# Colab-only. On the course server this import fails and checkpoints stay local.
if python3 -c "import google.colab" >/dev/null 2>&1; then
    python3 - <<'PY'
from google.colab import drive
drive.mount("/content/drive")
PY
    mkdir -p "$DRIVE_ROOT"
    LOGGER_ARGS=(--trainer.logger.init_args.save_dir "$DRIVE_ROOT")
    echo "Checkpoints will be written to ${DRIVE_ROOT}"
else
    echo "Google Drive is not available. Checkpoints stay in lightning_logs/."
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
