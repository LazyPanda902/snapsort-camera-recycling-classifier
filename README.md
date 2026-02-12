SnapSort: Recycling Classifier
Author: Ali Bidhendi

What it does
- Upload an image of an item
- Predicts which bin it belongs to:
  plastic, paper, metal, glass, trash
- Shows confidence and model top label

Tech
- Python, PyTorch, torchvision, Streamlit

Run
pip install -r requirements.txt
streamlit run ui/streamlit_app.py

Next upgrades
- Add webcam mode (OpenCV)
- Train a real classifier on recycling dataset
- Add evaluation metrics and confusion matrix
