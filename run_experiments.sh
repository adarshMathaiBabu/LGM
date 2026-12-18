#!/usr/bin/env bash
# Train NICE (raw and logit) and Glow. Run this on Colab after mounting Drive
# and cloning https://github.com/adarshMathaiBabu/LGM
#
#   from google.colab import drive
#   drive.mount("/content/drive")
#   !git clone https://github.com/adarshMathaiBabu/LGM.git
#   %cd LGM
#   !bash run_experiments.sh
#
# Default checkpoints (best.ckpt and last.ckpt) and TensorBoard logs are written
# to /content/drive/MyDrive/LGM/lightning_logs

set -euo pipefail

cd "$(dirname "$0")"

DRIVE_ROOT="/content/drive/MyDrive/LGM"

if [[ ! -d "/content/drive/MyDrive" ]]; then
    echo "Google Drive is not mounted."
    echo "In a Colab cell, run: from google.colab import drive; drive.mount('/content/drive')"
    exit 1
fi

mkdir -p \
    "${DRIVE_ROOT}/lightning_logs/nice/mnist" \
    "${DRIVE_ROOT}/lightning_logs/glow/fashion"

PYTHON="${PYTHON:-python3}"

configs=(
    "config/flow/nice_mnist_raw.yaml"
    "config/flow/nice_mnist_logit.yaml"
    "config/flow/glow_fashion.yaml"
)

for config in "${configs[@]}"; do
    echo
    echo "========== Starting ${config} =========="
    echo
    "${PYTHON}" train.py fit --config "${config}"
done

echo
echo "All three runs finished."
echo "Checkpoints are in ${DRIVE_ROOT}/lightning_logs"
