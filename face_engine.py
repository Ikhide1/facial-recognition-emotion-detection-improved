"""AI logic: face detection, identity recognition and expression estimation."""
import json
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

MODEL = "Facenet512"      # pretrained network: face -> 512 numbers (embedding)
DETECTOR = "mtcnn"        # pretrained face detector
THRESHOLD = 0.30          # maximum cosine distance accepted as a match
REGISTRY = Path(__file__).parent / "data" / "registry.json"


def read_image(data: bytes):
    """Turn uploaded file bytes into an OpenCV (BGR) image."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("That file is not a readable image.")
    return image


def detect_and_embed(image):
    """STEP 1: find every face and compute its embedding."""
    try:
        return DeepFace.represent(image, model_name=MODEL,
                                  detector_backend=DETECTOR,
                                  enforce_detection=True, align=True)
    except ValueError as error:
        if "could not be detected" in str(error).lower():
            return []
        raise


def cosine_distance(a, b):
    a, b = np.array(a), np.array(b)
    return float(1 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def identify(embedding, registry, threshold=THRESHOLD):
    """STEP 2: compare with registered people. Smallest distance wins."""
    best_name, best = "Unknown", None
    for name, samples in registry.items():
        for sample in samples:
            distance = cosine_distance(embedding, sample)
            if best is None or distance < best:
                best_name, best = name, distance
    if best is None or best > threshold:
        return "Unknown", best
    return best_name, best


def estimate_expression(image, area):
    """STEP 3: estimate the facial expression of one cropped face."""
    x, y = max(area["x"], 0), max(area["y"], 0)
    crop = image[y:y + area["h"], x:x + area["w"]]
    result = DeepFace.analyze(crop, actions=["emotion"], detector_backend="skip",
                              enforce_detection=False, silent=True)[0]
    label = result["dominant_emotion"]
    return label, float(result["emotion"][label])


def load_registry():
    return json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}


def save_registry(registry):
    REGISTRY.parent.mkdir(exist_ok=True)
    REGISTRY.write_text(json.dumps(registry))


def register(name, image):
    """Store one person's embedding. The photo itself is not saved."""
    name = name.strip()
    if not name or name.lower() == "unknown":
        raise ValueError("Enter a real name.")
    faces = detect_and_embed(image)
    if len(faces) != 1:
        raise ValueError(f"Use a photo with exactly one face (found {len(faces)}).")
    registry = load_registry()
    registry.setdefault(name, []).append(faces[0]["embedding"])
    save_registry(registry)


def analyse(image, threshold=THRESHOLD):
    """Run all three steps and draw the results on a copy of the image."""
    registry, output, results = load_registry(), image.copy(), []
    scale = max(image.shape[1] / 900, 0.6)
    for number, face in enumerate(detect_and_embed(image), start=1):
        area = face["facial_area"]
        name, distance = identify(face["embedding"], registry, threshold)
        expression, score = estimate_expression(image, area)
        x, y, w, h = area["x"], area["y"], area["w"], area["h"]
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(output, f"{number}. {name}", (x, max(y - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale * 0.7, (0, 200, 0), 2)
        results.append({
            "Face": number, "Identity": name,
            "Distance": None if distance is None else round(distance, 3),
            "Estimated expression": expression,
            "Model score (%)": round(score, 1),
        })
    return output, results
