"""
Webcam helpers
Author: Ali Bidhendi
"""

import av
from PIL import Image

def frame_to_pil(frame: av.VideoFrame) -> Image.Image:
    img = frame.to_ndarray(format="bgr24")
    img = img[:, :, ::-1]  # BGR -> RGB
    return Image.fromarray(img)
