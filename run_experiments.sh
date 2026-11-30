#!/bin/bash

# Train the FashionMNIST VQVAE first, then the same model with a PatchGAN.
# The second run starts only if the first one succeeds.
set -e

CONFIGS=(
    "config/vqgan/fashion.yaml"
    "config/vqgan/fashionwithGAN.yaml"
)

for CONFIG in "${CONFIGS[@]}"
do
    echo "Running ${CONFIG}..."
    python3 train.py fit --config "$CONFIG"
done
