# Real-Time Facial Emotion Detector

A webcam application that detects faces and classifies the facial expression in real time. Final-year BSc IT project, University of Mumbai (2026).

## What it does
- Trains a CNN classifier on the FER2013 dataset (train.py)
- Runs the trained model on live webcam input (emotion_webcam.py)
- Shows the predicted emotion, a confidence score and a bounding box for each face
- Has an "unclassified" label, so a face is not forced into an emotion it is not showing
- Shows "No Face Detected" when no frontal face is found

## Test results
Tested with one photo per emotion (a small informal test, not a full evaluation):

| Emotion | Confidence |
|---|---|
| Happy | 94.7% |
| Surprise | 92.9% |
| Neutral | 73.9% |
| Sad | 70.0% |
| Fear | 49.0% |
| Angry | 46.8% |

## Limitations
- Fear and angry were the weakest classes
- A face turned to the side is not detected
- A face alone does not tell how a person feels. Evaluation on the full FER2013 test set is future work.

## Files
- train.py: trains the CNN on FER2013 and saves the model
- emotion_webcam.py: runs the saved model on live webcam input
- model.h5: trained model
- Project_Demo.docx: project report and demo

## How to run
1. Install the libraries: pip install opencv-python numpy tensorflow
2. (Optional) python train.py, to train the model again
3. python emotion_webcam.py, to start the webcam application. Press q to quit.

## Tech
Python, OpenCV, NumPy, CNN, FER2013

## Author
Reshma Shaikh. Interested in artificial intelligence, machine learning and omputer vision.
