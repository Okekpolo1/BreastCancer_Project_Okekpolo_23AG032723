from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model/breast_cancer_model.pkl")
scaler = joblib.load("model/scaler.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        features = [
            float(request.form["radius_mean"]),
            float(request.form["texture_mean"]),
            float(request.form["perimeter_mean"]),
            float(request.form["area_mean"]),
            float(request.form["concavity_mean"])
        ]

        features_scaled = scaler.transform([features])
        result = model.predict(features_scaled)

        prediction = "Malignant" if result[0] == 1 else "Benign"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
