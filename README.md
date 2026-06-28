# SnapSort Camera Recycling Classifier

<!-- portfolio-card -->
<p align="center">
  <img src="docs/assets/project-card.svg" alt="snapsort-camera-recycling-classifier project card" width="100%" />
</p>
<!-- /portfolio-card -->

SnapSort is a Streamlit camera app that uses a pretrained PyTorch image model to classify common objects into recycling-style bins.

It is built as a practical computer vision MVP: take a photo, run the model, map the top ImageNet label into a simple waste category, and show the result with confidence.

## What it does

SnapSort demonstrates a lightweight image-classification workflow:

- Opens a browser camera input through Streamlit.
- Captures a still image from the camera.
- Runs the image through a pretrained `resnet18` model from `torchvision`.
- Reads the top ImageNet prediction.
- Maps that prediction into one of five bin categories:
  - plastic
  - paper
  - metal
  - glass
  - trash
- Shows the mapped bin, confidence score, and raw model label.
- Keeps a small in-session history of saved predictions.

## Why this project exists

This project is a portfolio-friendly computer vision prototype. It shows how to connect a simple browser UI, a pretrained model, image preprocessing, inference, and result presentation without needing a custom training pipeline first.

The current version is intentionally an MVP. It does not claim to be a production recycling classifier. It uses ImageNet labels and keyword mapping as a practical first step before training or fine-tuning a dedicated recycling model.

## Features

- Camera snapshot input through Streamlit
- Local image inference with PyTorch
- Pretrained `resnet18` model loading through `torchvision`
- Simple category mapping for plastic, paper, metal, glass, and trash
- Confidence score display
- Raw ImageNet label display
- In-session prediction history
- Small, readable Python project structure

## Tech stack

- Python
- Streamlit
- PyTorch
- torchvision
- Pillow
- NumPy
- OpenCV dependency available for future camera/video upgrades

## Project structure

```text
README.md
requirements.txt
snapsort_core/
  __init__.py
  model.py
  predict.py
  webcam.py
ui/
  streamlit_app.py
```

## Install

Clone the repository:

```bash
git clone https://github.com/LazyPanda902/snapsort-camera-recycling-classifier.git
cd snapsort-camera-recycling-classifier
```

Create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run

Start the Streamlit app:

```bash
python -m streamlit run ui/streamlit_app.py
```

Then open the local Streamlit URL in your browser.

## Usage

1. Open the app.
2. Click the camera input.
3. Take a photo of an item.
4. SnapSort runs prediction.
5. Review the predicted recycling bin, confidence score, and raw ImageNet label.
6. Optionally save the result to the session history.

## Example output

```text
Predicted bin: plastic
Confidence: 0.614
Model top label (ImageNet): water bottle
```

Another possible result:

```text
Predicted bin: paper
Confidence: 0.482
Model top label (ImageNet): envelope
```

## How classification works

The model loader in `snapsort_core/model.py` loads a pretrained `resnet18` model:

```python
weights = ResNet18_Weights.DEFAULT
model = resnet18(weights=weights)
```

The prediction helper in `snapsort_core/predict.py` applies model preprocessing, runs inference, and maps the top ImageNet label to a simplified bin category.

Example mapping logic:

```python
MAP = {
    "plastic": ["plastic", "packet", "bag", "container", "jug"],
    "paper": ["paper", "newspaper", "book", "envelope", "carton", "notebook"],
    "metal": ["can", "tin", "aluminum", "steel", "knife", "fork", "spoon"],
    "glass": ["glass", "jar", "goblet", "wine", "beer", "bottle"],
}
```

If no keyword matches, the item falls back to `trash`.

## Current limitations

- The model is pretrained on ImageNet, not a recycling-specific dataset.
- The bin mapping is keyword-based.
- Confidence reflects ImageNet prediction confidence, not recycling-bin certainty.
- Lighting, background, item angle, and camera quality affect results.
- Similar objects may map incorrectly.

## Planned improvements

- Train or fine-tune on a recycling dataset.
- Add evaluation metrics and a confusion matrix.
- Add sample images and expected classifications.
- Add screenshot or GIF demo.
- Add CI checks.
- Add tests for the label-to-bin mapping.
- Improve camera/video mode.

## Privacy and security

SnapSort runs locally through Streamlit. Camera snapshots are processed in the local app session and are not intentionally uploaded to an external service by this project.

Do not use this project with private, sensitive, or identifying images unless you understand your local Streamlit environment and browser permissions.

## License

Add a license before using this project outside personal portfolio/demo work.
