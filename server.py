import os
import cv2
import numpy as np
import pandas as pd
import joblib
import base64
import time

from pathlib import Path
from flask import Flask, render_template, request, jsonify

import image_processing as dip


# ==================================================
# APPLICATION CONFIGURATION
# ==================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "Models"
SAMPLE_DIR = BASE_DIR / "samples"


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

model = joblib.load(
    MODEL_DIR / "svm_tuned.pkl"
)

feature_columns = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)


# ==================================================
# IMAGE ENCODING AND DECODING
# ==================================================

def encode_image(image):

    success, buffer = cv2.imencode(".png", image)

    if not success:
        raise ValueError("Image encoding failed")

    encoded = base64.b64encode(buffer).decode("utf-8")

    return "data:image/png;base64," + encoded


def decode_image(file):

    file_bytes = np.frombuffer(
        file.read(), dtype=np.uint8
    )

    image = cv2.imdecode(
        file_bytes, cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError("Invalid or unreadable image")

    return image


def get_uploaded_image():

    if "image" not in request.files:
        raise ValueError("No image uploaded")

    original = decode_image(request.files["image"])

    image = dip.preprocess_image(original)

    if np.ptp(image) == 0:
        raise ValueError("Image contains no intensity variation")

    return original, image


# ==================================================
# HOME PAGE
# ==================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==================================================
# IMAGE ACQUISITION
# ==================================================

@app.route("/api/upload", methods=["POST"])
def upload_image():

    try:

        original, image = get_uploaded_image()

        channels = (
            1 if original.ndim == 2
            else original.shape[2]
        )

        return jsonify({
            "success": True,
            "original": encode_image(original),
            "processed": encode_image(image),
            "metadata": {
                "Filename": request.files["image"].filename,
                "Width": original.shape[1],
                "Height": original.shape[0],
                "Channels": channels,
                "Processed Width": 64,
                "Processed Height": 64,
                "Minimum Intensity": int(image.min()),
                "Maximum Intensity": int(image.max())
            },
            "histogram": dip.get_histogram(image)
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ==================================================
# IMAGE PROCESSING API
# ==================================================

@app.route("/api/process", methods=["POST"])
def process_image():

    try:

        _, image = get_uploaded_image()

        operation = request.form.get(
            "operation", "original"
        )

        kernel_size = int(
            request.form.get("kernel_size", 3)
        )

        radius = int(
            request.form.get("radius", 10)
        )

        quality = int(
            request.form.get("quality", 50)
        )

        low = int(
            request.form.get("low", 50)
        )

        high = int(
            request.form.get("high", 150)
        )

        # Validate adjustable parameters

        if kernel_size not in [3, 5, 7, 9]:
            raise ValueError("Invalid kernel size")

        if not 1 <= radius <= 32:
            raise ValueError("Invalid frequency radius")

        if not 1 <= quality <= 100:
            raise ValueError("Invalid JPEG quality")

        if not 0 <= low < high <= 255:
            raise ValueError("Invalid Canny thresholds")

        metrics = {}

        start = time.perf_counter()

        # Preprocessing

        if operation == "original":

            processed = image.copy()

        # Enhancement

        elif operation == "equalization":

            processed = dip.histogram_equalization(image)

        elif operation == "gaussian":

            processed = dip.gaussian_filter(
                image, kernel_size
            )

        elif operation == "median":

            processed = dip.median_filter(
                image, kernel_size
            )

        elif operation == "sharpening":

            processed = dip.sharpen_image(image)

        # Frequency analysis

        elif operation == "fft":

            processed = dip.fft_spectrum(
                dip.median_filter(image)
            )

        elif operation == "lpf":

            processed = dip.frequency_filter(
                dip.median_filter(image),
                radius, "low"
            )

        elif operation == "hpf":

            processed = dip.frequency_filter(
                dip.median_filter(image),
                radius, "high"
            )

        # Compression

        elif operation == "compression":

            processed, metrics = dip.jpeg_compression(
                image, quality
            )

        # Segmentation

        elif operation == "otsu":

            processed, threshold = dip.otsu_thresholding(
                dip.median_filter(image)
            )

            metrics["Otsu Threshold"] = threshold

        elif operation == "canny":

            processed = dip.canny_edge_detection(
                dip.median_filter(image), low, high
            )

        elif operation == "sobel":

            processed = dip.sobel_edge_detection(
                dip.median_filter(image)
            )

        # Morphological operations

        elif operation in [
            "erosion", "dilation", "opening", "closing"
        ]:

            binary, _ = dip.otsu_thresholding(
                dip.median_filter(image)
            )

            processed = dip.morphological_operation(
                binary, operation, kernel_size
            )

        # Region analysis

        elif operation == "regions":

            binary, _ = dip.otsu_thresholding(
                dip.median_filter(image)
            )

            closed = dip.morphological_operation(
                binary, "closing"
            )

            processed, count = dip.connected_components(
                closed
            )

            metrics["Foreground Regions"] = count

        else:

            raise ValueError("Unknown processing operation")

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        # Image quality evaluation

        if operation in [
            "original", "equalization", "gaussian",
            "median", "sharpening", "lpf"
        ]:

            metrics.update(
                dip.evaluate_image(image, processed)
            )

        metrics["Processing Time (ms)"] = round(
            elapsed, 4
        )

        histogram_image = processed

        if processed.ndim == 3:

            histogram_image = cv2.cvtColor(
                processed, cv2.COLOR_BGR2GRAY
            )

        return jsonify({
            "success": True,
            "original": encode_image(image),
            "processed": encode_image(processed),
            "original_histogram": dip.get_histogram(image),
            "processed_histogram": dip.get_histogram(
                histogram_image
            ),
            "metrics": metrics
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ==================================================
# FEATURE EXTRACTION API
# ==================================================

@app.route("/api/features", methods=["POST"])
def extract_features():

    try:

        _, image = get_uploaded_image()

        start = time.perf_counter()

        features = dip.extract_features(image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        return jsonify({
            "success": True,
            "features": {
                key: round(float(value), 6)
                for key, value in features.items()
            },
            "feature_count": len(features),
            "processing_time": round(elapsed, 4)
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ==================================================
# AI RECOGNITION API
# ==================================================

@app.route("/api/predict", methods=["POST"])
def predict():

    try:

        _, image = get_uploaded_image()

        start = time.perf_counter()

        features = dip.extract_features(image)

        feature_df = pd.DataFrame(
            [features],
            columns=feature_columns
        )

        feature_time = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        prediction = model.predict(feature_df)[0]

        prediction_time = (
            time.perf_counter() - start
        ) * 1000

        return jsonify({
            "success": True,
            "prediction": str(prediction),
            "classifier": "Tuned RBF SVM",
            "feature_count": len(features),
            "feature_time": round(feature_time, 4),
            "prediction_time": round(prediction_time, 4),
            "features": {
                key: round(float(value), 6)
                for key, value in features.items()
            },
            "warning": (
                "Recognition is restricted to the "
                "100 known taillight classes."
            )
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        }), 400


# ==================================================
# MODEL PERFORMANCE EVALUATION
# ==================================================

@app.route("/api/evaluation")
def evaluation():

    return jsonify({
        "dataset_images": 10000,
        "classes": 100,
        "training_images": 8000,
        "testing_images": 2000,
        "models": [
            {
                "name": "Baseline SVM",
                "features": 18,
                "accuracy": 69.00,
                "precision": 70.7607,
                "recall": 69.00,
                "f1_score": 68.2403,
                "fit_time": 1.9241
            },
            {
                "name": "Feature-selected SVM",
                "features": 12,
                "accuracy": 67.65,
                "precision": 69.7574,
                "recall": 67.65,
                "f1_score": 66.8537,
                "fit_time": 1.5477
            },
            {
                "name": "Tuned SVM",
                "features": 18,
                "accuracy": 86.30,
                "precision": 86.6073,
                "recall": 86.30,
                "f1_score": 86.1227,
                "fit_time": 1.5899
            }
        ],
        "best_model": "Tuned SVM",
        "accuracy_improvement": 17.30,
        "best_parameters": {
            "C": 100,
            "gamma": "scale",
            "kernel": "rbf"
        },
        "limitations": [
            "Grayscale silhouette dataset",
            "Recognition limited to 100 known classes",
            "Possible augmentation-related data leakage",
            "Independent real-world accuracy not established"
        ]
    })


# ==================================================
# DATASET SAMPLE EXPLORER
# ==================================================

@app.route("/api/samples")
def get_samples():

    samples = []

    for path in sorted(SAMPLE_DIR.rglob("*")):

        if path.is_file() and path.suffix.lower() in [
            ".jpg", ".jpeg", ".png"
        ]:

            image = cv2.imread(
                str(path), cv2.IMREAD_GRAYSCALE
            )

            if image is not None:

                samples.append({
                    "name": path.stem,
                    "image": encode_image(image)
                })

    return jsonify(samples)


# ==================================================
# RUN APPLICATION
# ==================================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )