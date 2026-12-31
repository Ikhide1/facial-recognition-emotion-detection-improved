# Facial Recognition and Emotion Detection System

## Overview and problem
A web app that detects faces in a photo, identifies consenting registered people, and estimates facial expressions. Manual identification is slow; this demonstrates how pretrained AI models can assist.

## Objectives
Detect one or more faces; recognise registered people; label others Unknown; estimate expressions (including happy, sad, angry, neutral).

## Technology
Python 3.12, DeepFace, TensorFlow, MTCNN, OpenCV, NumPy, Streamlit, pytest.

## Architecture and how the AI works
Upload -> MTCNN detects faces -> Facenet512 turns each face into 512 numbers (embedding) -> cosine distance to registered embeddings -> a separate expression CNN classifies the face crop.

The smallest distance wins if it is at most the threshold (0.30, DeepFace's default for this model and metric). Lower is stricter (fewer false matches, more Unknowns).

## Models and data
All models are pretrained; nothing is trained here. Weights download automatically on first run (internet required). Registered embeddings are stored locally in `data/registry.json`, which is biometric data and is excluded from Git. Photos are not saved.

## Install and run
    python -m venv .venv
    .venv\Scripts\activate          (macOS/Linux: source .venv/bin/activate)
    pip install -r requirements.txt
    streamlit run app.py

## Testing and results
`python -m pytest` runs 5 logic tests (matching, unknown, empty registry, bad file, no face); all passed.

A small end-to-end check used DeepFace's sample images, with one person registered from one photo:

| Image | Result (distance) |
|---|---|
| Same person, photo 2 | Matched (0.288) |
| Same person, photo 3 | Matched (0.240) |
| Different person | Unknown (1.049) |
| Two people, one registered | One matched (0.191), one Unknown (1.187) |

This is a functional check, not an accuracy measurement. Expression labels were not scored against ground truth.

## Limitations
Lighting, pose, blur, occlusion and small faces reduce reliability. Accuracy can differ across demographic groups. No liveness check, so a printed photo could be accepted. Expression estimates do not establish a person's emotional state. Not suitable for security use.

## Future improvements
Webcam input, liveness detection, evaluation on a larger consented test set, encrypted storage.

## Screenshots
Add images of your running app to `screenshots/`.
