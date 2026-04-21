from flask import Flask, render_template, request, jsonify
import numpy as np
import cv2
import tensorflow as tf
import time

app = Flask(__name__)

model = tf.keras.models.load_model("leukemia_model.h5")
IMG_SIZE = 128

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        start = time.time()

        file = request.files['image']
        filename = file.filename   # 📌 Image Path / Name

        img = cv2.imdecode(
            np.frombuffer(file.read(), np.uint8),
            cv2.IMREAD_COLOR
        )

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)[0][0]

        # 📊 Probability values
        prob_leukemia = float(prediction)
        prob_normal = float(1 - prediction)

        # 📌 Class label
        if prediction > 0.5:
            result = "🩸 Leukemia Detected"
            confidence = prob_leukemia
        else:
            result = "✅ Normal Cell"
            confidence = prob_normal

        end = time.time()

        # 📌 Console Log (Model Prediction Log)
        print("----- Prediction Log -----")
        print("Image:", filename)
        print("Raw Prediction:", prediction)
        print("Normal Probability:", prob_normal)
        print("Leukemia Probability:", prob_leukemia)
        print("Result:", result)
        print("Time:", round(end-start,3), "sec")

        return jsonify({
            "result": result,
            "confidence": round(confidence * 100, 2),
            "prob_normal": round(prob_normal * 100, 2),
            "prob_leukemia": round(prob_leukemia * 100, 2),
            "image": filename,
            "time": round(end-start, 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)