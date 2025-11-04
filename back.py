# app.py
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import io, os
from PIL import Image
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input,
    decode_predictions,
    MobileNetV2,
)
from deepface import DeepFace
import cv2

app = Flask(__name__, static_folder='.')
CORS(app)

# Load MobileNet once
print("Loading MobileNetV2...")
MODEL = MobileNetV2(weights='imagenet')
INPUT_SIZE = (224, 224)

# Prepare OpenCV Haar cascade for fast face detection
haar_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(haar_xml)
print("Haar cascade loaded:", haar_xml)

print("Backend ready.")


def read_imagefile(file_stream) -> Image.Image:
    image = Image.open(io.BytesIO(file_stream.read()))
    if image.mode != "RGB":
        image = image.convert("RGB")
    return image


def prepare_image_for_mobilenet(pil_image: Image.Image) -> np.ndarray:
    img = pil_image.resize(INPUT_SIZE)
    arr = np.asarray(img).astype(np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr


def fast_has_face(pil_image: Image.Image, min_size=(60, 60)) -> bool:
    """Quick face detector using OpenCV Haar cascade on a resized grayscale image."""
    # Convert PIL Image to OpenCV grayscale
    img = np.array(pil_image)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    # Resize to speed up detection if image is large
    h, w = gray.shape[:2]
    scale = 1.0
    max_dim = max(h, w)
    if max_dim > 800:
        scale = 800.0 / max_dim
        gray = cv2.resize(gray, (int(w * scale), int(h * scale)))
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=min_size)
    return len(faces) > 0


@app.route("/", methods=["GET"])
def index():
    try:
        return send_from_directory(".", "index.html")
    except Exception:
        return (
            "<h3>index.html not found in this directory.</h3>"
            "<p>Place index.html next to app.py and refresh.</p>",
            404,
        )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image file provided in field 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    temp_path = None
    try:
        pil_image = read_imagefile(file)

        # Quick face check (fast)
        try:
            has_face = fast_has_face(pil_image)
        except Exception as e:
            # If something goes wrong with OpenCV, fallback to no-face
            print("fast_has_face error:", e)
            has_face = False

        if has_face:
            # Save temporarily for DeepFace (DeepFace expects a path or array)
            temp_path = "temp_face.jpg"
            pil_image.save(temp_path)

            # Use DeepFace only when a face is detected (reduces overhead)
            try:
                # analyze only emotion to speed up
                result = DeepFace.analyze(img_path=temp_path, actions=['emotion'], enforce_detection=True, detector_backend='opencv')
                # DeepFace returns list/dict depending on version — normalize
                if isinstance(result, list):
                    result = result[0]
                emotion = result.get('dominant_emotion')
                # DeepFace returns emotion percentages in result['emotion']
                emo_dict = result.get('emotion', {})
                confidence = emo_dict.get(emotion, 0) / 100.0 if emotion in emo_dict else 0.0
                print(f"Face mode => {emotion} ({confidence:.2f})")
                return jsonify({"label": emotion, "confidence": float(confidence), "mode": "face"})
            except Exception as e:
                print("DeepFace analysis failed:", str(e))
                # Fall through to object detection (MobileNet) if DeepFace fails.

        # Object detection path (MobileNet)
        batch = prepare_image_for_mobilenet(pil_image)
        preds = MODEL.predict(batch)
        decoded = decode_predictions(preds, top=1)[0][0]
        class_id, class_name, score = decoded
        print(f"Object mode => {class_name} ({score:.2f})")
        return jsonify({"label": class_name, "confidence": float(score), "mode": "object"})

    except Exception as e:
        print("Unhandled predict error:", e)
        return jsonify({"error": "Failed to process image.", "details": str(e)}), 500
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
