"""
SnapSort Model Loader
Author: Ali Bidhendi

Notes:
- We use a pretrained model from torchvision for MVP.
- For demo purposes, we map ImageNet predictions into our 5 recycling classes
  using a simple keyword-based mapping.
- Later upgrade: train a real classifier on a recycling dataset.
"""

from torchvision.models import resnet18, ResNet18_Weights


def load_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.eval()
    categories = weights.meta["categories"]
    preprocess = weights.transforms()
    return model, preprocess, categories
