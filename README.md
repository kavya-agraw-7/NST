# Neural Style Transfer (NST)

Neural Style Transfer using deep learning to blend content of one image with artistic style of another.

## Project Overview

This project implements Neural Style Transfer using VGG network architecture. It takes a content image and a style image, and generates a new image that preserves the content structure while applying the artistic style.

## Key Files

- `train.py` - Main training script for style transfer
- `models.py` - VGG model architecture
- `vgg_normalised.py` - Normalized VGG implementation
- `experiment/` - Contains experiment configurations and trained weights

## Note

The pre-trained model file `vgg_normalised.pth` (548 MB) is not included in this repository due to GitHub size limits
