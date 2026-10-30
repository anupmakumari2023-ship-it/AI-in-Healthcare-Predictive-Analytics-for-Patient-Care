"""
Flask Application for AI in Healthcare: Predictive Analytics for Patient Care.
Provides clinical decision support, symptom analysis, disease prediction, and therapeutic guidance.
"""

import os
import csv
import pickle
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "healthcare_predictive_analytics_secret_2026")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "svc.pkl")

# File paths
SYMPTOMS_PATH = os.path.join(DATA_DIR, "symptoms.csv")
DESCRIPTION_PATH = os.path.join(DATA_DIR, "description.csv")
PRECAUTIONS_PATH = os.path.join(DATA_DIR, "precautions.csv")
DIETS_PATH = os.path.join(DATA_DIR, "diets.csv")
WORKOUTS_PATH = os.path.join(DATA_DIR, "workouts.csv")

# Load model
model = None
symptom_columns = []
descriptions_map = {}
precautions_map = {}
diets_map = {}
workouts_map = {}


def load_knowledge_bases():
    global model, symptom_columns, descriptions_map, precautions_map, diets_map, workouts_map

    # Ensure model exists
    if not os.path.exists(MODEL_PATH):
        from train_model import train
        train()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    # Read symptoms schema
    with open(SYMPTOMS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        symptom_columns = [col.strip() for col in header[:-1]]

    # Descriptions
    with open(DESCRIPTION_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        descriptions_map = {row["disease"].strip(): row["description"].strip() for row in reader}

    # Precautions
    with open(PRECAUTIONS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                precautions_map[row[0].strip()] = [p.strip() for p in row[1:] if p.strip()]

    # Diets
    with open(DIETS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                diets_map[row[0].strip()] = [d.strip() for d in row[1:] if d.strip()]

    # Workouts
    with open(WORKOUTS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                workouts_map[row[0].strip()] = [w.strip() for w in row[1:] if w.strip()]


load_knowledge_bases()


def predict_disease(selected_symptoms):
    """
    Encodes selected symptoms into a binary one-hot vector matching feature column order,
    and returns top disease with confidence likelihood.
    """
    vector = [1 if col in selected_symptoms else 0 for col in symptom_columns]
    
    # Compute prediction
    predicted_disease = model.predict([vector])[0]
    
    # Compute confidence if probabilities available
    confidence = 85.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([vector])[0]
        confidence = round(max(probs) * 100, 1)

    details = {
        "disease": predicted_disease,
        "confidence": confidence,
        "description": descriptions_map.get(predicted_disease, "Clinical description unavailable."),
        "precautions": precautions_map.get(predicted_disease, ["Consult a licensed physician."]),
        "diets": diets_map.get(predicted_disease, ["Maintain balanced nutrition and hydration."]),
        "workouts": workouts_map.get(predicted_disease, ["Rest and avoid physical strain."]),
        "matched_symptoms": [s.replace("_", " ").title() for s in selected_symptoms],
    }
    return details


@app.route("/", methods=["GET"])
def home():
    formatted_symptoms = [
        {"id": s, "label": s.replace("_", " ").title()} for s in symptom_columns
    ]
    return render_template(
        "index.html",
        symptoms=formatted_symptoms,
        result=None,
        error=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    formatted_symptoms = [
        {"id": s, "label": s.replace("_", " ").title()} for s in symptom_columns
    ]
    selected = request.form.getlist("symptoms")

    if not selected:
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            result=None,
            error="Please select at least one presenting symptom to perform predictive inference."
        )

    try:
        result = predict_disease(selected)
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            result=result,
            error=None
        )
    except Exception as e:
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            result=None,
            error=f"Prediction error occurred: {str(e)}"
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Programmatic JSON endpoint for external API testing."""
    data = request.get_json(silent=True) or {}
    selected = data.get("symptoms", [])
    if not selected:
        return jsonify({"error": "Empty symptom list provided.", "status": "failed"}), 400

    try:
        result = predict_disease(selected)
        return jsonify({"status": "success", "data": result})
    except Exception as e:
        return jsonify({"error": str(e), "status": "failed"}), 500


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/developer")
def developer():
    return render_template("developer.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"[*] Starting AI Healthcare Decision Support System on port {port}...")
    app.run(host="0.0.0.0", port=port, debug=False)
