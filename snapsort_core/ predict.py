"""
SnapSort Prediction
Author: Ali Bidhendi

Returns:
- mapped_class: plastic / paper / metal / glass / trash
- confidence: 0..1
- imagenet_label: what the pretrained model predicted
"""

from typing import Tuple
import torch
from PIL import Image

MAP = {
    "plastic": ["plastic", "packet", "bag", "container", "jug", "bottle"],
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

    raw_label = categories[int(idx)]
    mapped = map_label_to_class(raw_label)
    return mapped, float(conf), raw_label
