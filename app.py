from flask import Flask, render_template, request, send_from_directory, redirect
import tensorflow as tf
import numpy as np
from PIL import Image
import os
import cv2
import sqlite3
from datetime import datetime
from tensorflow.keras.applications.mobilenet_v3 import preprocess_input

# ======================
# CONFIG
# ======================

IMG_SIZE = 224
MODEL_PATH = "FINAL_MobileNetV3_MCDO_Model.keras"
app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ======================
# SERVE IMAGES
# ======================

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# ======================
# DATABASE INIT
# ======================

def init_db():

    conn = sqlite3.connect("history.db")
    c = conn.cursor()

    c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image TEXT,
            prediction TEXT,
            confidence REAL,
            uncertainty REAL,
            date TEXT
        )
    """)

    conn.commit()
    conn.close()

init_db()



# ======================
# LOAD MODEL
# ======================

from keras.saving import register_keras_serializable

@register_keras_serializable()
class MCDropout(tf.keras.layers.Dropout):
    def __init__(self, rate, **kwargs):
        super().__init__(rate, **kwargs)

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)

model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects={
        "MCDropout": MCDropout
    },
    compile=False
)

has_dropout = any(
    isinstance(layer, tf.keras.layers.Dropout)
    for layer in model.layers
)

print("[INFO] Model loaded successfully")
print("[INFO] Dropout detected:", has_dropout)

with open("labels.txt", "r") as f:
    class_names = [line.strip() for line in f.readlines()]

print("[INFO] Classes:", class_names)
# ======================
# PREPROCESS IMAGE
# ======================

def preprocess_image(image_path):

    image = Image.open(image_path).convert("RGB")
    image = image.resize((IMG_SIZE, IMG_SIZE))

    image = np.array(image, dtype=np.float32)

    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    return image

# ======================
# MONTE CARLO PREDICTION
# ======================

def monte_carlo_prediction(image, n_samples=20):

    if has_dropout:

        predictions = []

        for _ in range(n_samples):

            pred = model.predict(image, verbose=0)

            predictions.append(pred)

        predictions = np.array(predictions)

        mean_prediction = np.mean(predictions, axis=0)

        uncertainty = np.std(predictions, axis=0)

    else:

        mean_prediction = model.predict(image, verbose=0)

        uncertainty = np.zeros_like(mean_prediction)

    predicted_class = np.argmax(mean_prediction[0])

    confidence = float(mean_prediction[0][predicted_class])

    uncertainty_score = float(
        uncertainty[0][predicted_class]
    )

    return (
        class_names[predicted_class],
        confidence,
        uncertainty_score
    )

# ======================
# LEAF CHECK
# ======================

def is_leaf_image(image_path):

    img = cv2.imread(image_path)

    if img is None:
        return False

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    lower_green = (25, 40, 40)
    upper_green = (90, 255, 255)

    mask = cv2.inRange(hsv, lower_green, upper_green)

    green_ratio = mask.mean() / 255

    return green_ratio > 0.15

# ======================
# HOME
# ======================

@app.route("/", methods=["GET", "POST"])
def home():

    if request.method == "POST":

        if "file" not in request.files:
            return "Aucun fichier envoyé"

        file = request.files["file"]

        if file.filename == "":
            return "Aucun fichier choisi"

        # filename unique
        filename = (
            datetime.now().strftime("%Y%m%d%H%M%S_")
            + file.filename
        )

        filepath = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        file.save(filepath)

        # preprocess
        image = preprocess_image(filepath)

        # prediction
        prediction, confidence, uncertainty = monte_carlo_prediction(image)

        # validation
        if confidence < 0.80:
            prediction = "Image invalide ou inconnue"

        elif not is_leaf_image(filepath):
            prediction = "Pas une feuille de tomate"

        # SAVE DATABASE
        conn = sqlite3.connect("history.db")
        c = conn.cursor()

        c.execute("""
            INSERT INTO predictions
            (image, prediction, confidence, uncertainty, date)

            VALUES (?, ?, ?, ?, ?)
        """, (

            filename,

            prediction,

            round(confidence * 100, 2),

            round(uncertainty * 100, 2),

            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))

        conn.commit()
        conn.close()

        return render_template(
            "index.html",
            prediction=prediction,
            confidence=round(confidence * 100, 2),
            uncertainty=round(uncertainty * 100, 2)
        )

    return render_template("index.html")

# ======================
# HISTORY
# ======================

@app.route("/history")
def history():

    conn = sqlite3.connect("history.db")
    c = conn.cursor()

    c.execute("""
        SELECT * FROM predictions
        ORDER BY id DESC
    """)

    data = c.fetchall()

    conn.close()

    return render_template(
        "history.html",
        data=data
    )

# ======================
# CLEAR HISTORY
# ======================

@app.route("/clear_history")
def clear_history():

    conn = sqlite3.connect("history.db")
    c = conn.cursor()

    c.execute("DELETE FROM predictions")

    conn.commit()
    conn.close()

    return redirect("/history")

# ======================
# RUN
# ======================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)