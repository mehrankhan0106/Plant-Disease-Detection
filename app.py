import json
import os
from io import BytesIO

import numpy as np
import tensorflow as tf
from PIL import Image, UnidentifiedImageError
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename


# --------------------------------------------------
# 1. APPLICATION SETTINGS
# --------------------------------------------------

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "plant_disease_multiclass.keras")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "multiclass_class_names.json")

IMAGE_SIZE = (224, 224)
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}


# --------------------------------------------------
# 2. DISEASE INFORMATION
# --------------------------------------------------

DISEASE_INFO = {
    "bacterial_spot": {
        "name": "Tomato Bacterial Spot",
        "status": "Disease detected",
        "cause": (
            "Bacterial spot is caused by several species of "
            "Xanthomonas bacteria. It can spread through infected "
            "seedlings, contaminated tools, rain splash and overhead "
            "irrigation. Warm, wet conditions can favour its spread."
        ),
        "symptoms": [
            "Small dark, water-soaked spots on leaves.",
            "Spots may become brown or black and develop yellow margins.",
            "Severe infections may cause leaf yellowing and leaf drop.",
            "Dark spots may also appear on stems and fruit."
        ],
        "treatment": [
            "Remove severely affected leaves when the plant is dry.",
            "Dispose of infected plant material away from healthy plants.",
            "Avoid handling wet plants and disinfect garden tools.",
            "Ask a local agricultural adviser about locally approved "
            "bacterial disease management products, if needed."
        ],
        "prevention": [
            "Use healthy seedlings and disease-free seeds.",
            "Avoid overhead watering and unnecessary leaf wetness.",
            "Provide adequate spacing and airflow.",
            "Clean tools and remove infected plant debris.",
            "Rotate away from tomatoes and other susceptible crops "
            "where practical."
        ],
        "healthy_care": []
    },

    "early_blight": {
        "name": "Tomato Early Blight",
        "status": "Disease detected",
        "cause": (
            "Early blight is commonly caused by the fungus "
            "Alternaria solani. It can survive on infected crop debris "
            "and spread through spores carried by wind and splashing "
            "water. Warm, humid weather can encourage infection."
        ),
        "symptoms": [
            "Brown spots, often beginning on older leaves.",
            "Spots may show concentric rings resembling a target.",
            "Yellowing around affected areas.",
            "Severe infection may cause leaves to dry and fall."
        ],
        "treatment": [
            "Remove badly affected leaves without unnecessarily "
            "wounding the plant.",
            "Dispose of infected plant material appropriately.",
            "Water at the base of the plant rather than over the leaves.",
            "If the disease continues to spread, seek local advice "
            "about a suitable, approved fungicide and follow its label."
        ],
        "prevention": [
            "Keep tomato plants adequately spaced.",
            "Water near the soil to reduce leaf wetness.",
            "Remove volunteer tomato plants and infected crop debris.",
            "Use mulch to reduce soil splashing onto lower leaves.",
            "Rotate crops with non-host crops where practical."
        ],
        "healthy_care": []
    },

    "late_blight": {
        "name": "Tomato Late Blight",
        "status": "Disease detected",
        "cause": (
            "Late blight is caused by Phytophthora infestans, "
            "a fungus-like organism. Cool to mild, wet conditions "
            "and prolonged leaf wetness can favour rapid disease "
            "development. It can spread quickly in suitable weather."
        ),
        "symptoms": [
            "Irregular, water-soaked patches on leaves.",
            "Brown or black areas that may enlarge rapidly.",
            "Whitish growth may appear near lesion edges in humid weather.",
            "Dark lesions may develop on stems and fruit."
        ],
        "treatment": [
            "Isolate affected plants from healthy plants where possible.",
            "Remove severely infected plants if advised by local "
            "agricultural guidance.",
            "Avoid moving infected plant material around the garden.",
            "Seek prompt local agricultural advice because late blight "
            "can spread rapidly.",
            "Use only locally approved products according to their labels."
        ],
        "prevention": [
            "Inspect plants frequently during cool, wet weather.",
            "Avoid overhead watering and prolonged leaf wetness.",
            "Provide good spacing and airflow.",
            "Remove infected plant debris and volunteer host plants.",
            "Follow local disease alerts and use healthy planting material."
        ],
        "healthy_care": []
    },

    "healthy": {
        "name": "Healthy Tomato Leaf",
        "status": "No supported disease detected",
        "cause": (
            "The model classified the uploaded leaf as healthy among "
            "the categories it was trained to recognize. This does "
            "not guarantee that the entire plant is disease-free."
        ),
        "symptoms": [
            "Leaves are generally green and reasonably uniform.",
            "No clear disease symptoms were identified by the model.",
            "Continue checking for unusual spots, yellowing or wilting."
        ],
        "treatment": [
            "No disease-specific treatment is indicated by this prediction.",
            "Water according to the plant's needs.",
            "Provide suitable sunlight, nutrition and drainage.",
            "Inspect the plant regularly for changes."
        ],
        "prevention": [
            "Use clean tools and healthy seedlings.",
            "Water near the soil and avoid prolonged leaf wetness.",
            "Maintain suitable plant spacing and airflow.",
            "Remove dead plant debris and inspect plants regularly.",
            "Avoid excessive fertilizer applications."
        ],
        "healthy_care": [
            "Maintain consistent soil moisture without waterlogging.",
            "Provide adequate sunlight and appropriate support.",
            "Follow local guidance for soil nutrition.",
            "Monitor new growth and the undersides of leaves."
        ]
    }
}


# --------------------------------------------------
# 3. LOAD THE MODEL AND CLASS NAMES
# --------------------------------------------------

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Place plant_disease_model.keras in the project folder."
    )

if not os.path.isfile(CLASS_NAMES_PATH):
    raise FileNotFoundError(
        f"Class names file not found: {CLASS_NAMES_PATH}\n"
        "Place class_names.json in the project folder."
    )

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
    raw_class_names = json.load(file)


def load_class_names(data):
    """
    Support either a JSON list or a dictionary.
    Dictionary keys that are numeric are sorted numerically.
    """
    if isinstance(data, list):
        return [str(item) for item in data]

    if isinstance(data, dict):
        try:
            keys = sorted(data.keys(), key=lambda key: int(key))
            return [str(data[key]) for key in keys]
        except (ValueError, TypeError):
            return [str(value) for value in data.values()]

    raise ValueError(
        "class_names.json must contain a JSON list or dictionary."
    )


CLASS_NAMES = load_class_names(raw_class_names)


# --------------------------------------------------
# 4. MATCH MODEL LABELS TO DISEASE INFORMATION
# --------------------------------------------------

def normalize_label(label):
    label = str(label).lower()
    label = label.replace("tomato___", "")
    label = label.replace("tomato__", "")
    label = label.replace("tomato_", "")
    label = label.replace(" ", "_")
    label = label.replace("-", "_")
    return label


def get_disease_info(label):
    normalized = normalize_label(label)

    if "bacterial" in normalized and "spot" in normalized:
        return DISEASE_INFO["bacterial_spot"]

    if "early" in normalized and "blight" in normalized:
        return DISEASE_INFO["early_blight"]

    if "late" in normalized and "blight" in normalized:
        return DISEASE_INFO["late_blight"]

    if "healthy" in normalized:
        return DISEASE_INFO["healthy"]

    return {
        "name": str(label).replace("_", " ").replace("-", " ").title(),
        "status": "Unrecognized model category",
        "cause": "No disease-specific information is available for this category.",
        "symptoms": ["Consult a plant health professional if symptoms are present."],
        "treatment": ["Do not apply disease-specific treatments based only on this result."],
        "prevention": [
            "Use good plant hygiene and monitor the plant.",
            "Seek local agricultural advice if symptoms persist."
        ],
        "healthy_care": []
    }


# --------------------------------------------------
# 5. IMAGE PREPROCESSING
# --------------------------------------------------

def prepare_image(image):
    image = image.convert("RGB")
    image = image.resize(IMAGE_SIZE)

    image_array = np.asarray(image, dtype=np.float32)

    return np.expand_dims(image_array, axis=0)


# --------------------------------------------------
# 6. WEBSITE HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# 7. DISEASE PREDICTION API
# --------------------------------------------------

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({
            "error": "Please select a leaf image first."
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:
        return jsonify({
            "error": "No image file was selected."
        }), 400

    safe_filename = secure_filename(uploaded_file.filename)
    extension = safe_filename.rsplit(".", 1)[-1].lower() if "." in safe_filename else ""

    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({
            "error": "Please upload a JPG, JPEG, PNG or WEBP image."
        }), 400

    try:
        image_bytes = uploaded_file.read()

        if not image_bytes:
            return jsonify({"error": "The uploaded file is empty."}), 400

        image = Image.open(BytesIO(image_bytes))
        image.load()

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    try:
        input_array = prepare_image(image)
        predictions = model.predict(input_array, verbose=0)
        scores = np.asarray(predictions[0]).reshape(-1)

        if len(scores) != len(CLASS_NAMES):
            app.logger.error(
                "Model returned %s scores but class_names.json has %s labels.",
                len(scores),
                len(CLASS_NAMES)
            )
            return jsonify({
                "error": (
                    "The model output does not match class_names.json. "
                    "Please check the class order and model configuration."
                )
            }), 500

        # This assumes the model outputs one probability/score per class.
        predicted_index = int(np.argmax(scores))
        predicted_label = CLASS_NAMES[predicted_index]
        confidence = float(scores[predicted_index])

        # Convert a probability-like value to a percentage.
        confidence_percent = round(confidence * 100, 2)

        disease = get_disease_info(predicted_label)

        return jsonify({
            "success": True,
            "predicted_class": predicted_label,
            "disease_name": disease["name"],
            "status": disease["status"],
            "confidence": confidence_percent,
            "cause": disease["cause"],
            "symptoms": disease["symptoms"],
            "treatment": disease["treatment"],
            "prevention": disease["prevention"],
            "healthy_care": disease["healthy_care"],
            "disclaimer": (
                "This is an AI prediction, not a confirmed diagnosis. "
                "Confidence is not a guarantee of correctness. "
                "Check symptoms and seek local agricultural advice "
                "before making important treatment decisions."
            )
        })

    except Exception:
        app.logger.exception("Prediction failed.")
        return jsonify({
            "error": (
                "The image could not be analyzed. Check the model "
                "and preprocessing configuration, then try again."
            )
        }), 500

# --------------------------------------------------
# 8. RUN THE APPLICATION
# --------------------------------------------------

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)