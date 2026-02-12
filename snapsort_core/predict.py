"""
SnapSort Prediction
Author: Ali Bidhendi

MVP approach:
- Use ImageNet pretrained model predictions
- Map predicted label into one of 5 bins:
  plastic, paper, metal, glass, trash
"""

from typing import Tuple
import torch
from PIL import Image

MAP = {
    "plastic": ["plastic", "packet", "bag", "container", "jug"],
    "paper": ["paper", "newspaper", "book", "envelope", "carton", "notebook"],
    "metal": ["can", "tin", "aluminum", "steel", "knife", "fork", "spoon"],
    "glass": ["glass", "jar", "goblet", "wine", "beer", "bottle"],
}

def map_label_to_class(label: str) -> str:
    l = label.lower()
    for cls, keys in MAP.items():
        for k in keys:
            if k in l:
                return cls
    return "trash"

@torch.inference_mode()
def predict_image(pil_img: Image.Image, model, preprocess, categories) -> Tuple[str, float, str]:
    x = preprocess(pil_img).unsqueeze(0)
    logits = model(x)
    probs = torch.softmax(logits, dim=1)[0]
    conf, idx = torch.max(probs, dim=0)

    imagenet_label = categories[int(idx)]
    mapped_bin = map_label_to_class(imagenet_label)
    return mapped_bin, float(conf), imagenet_label
