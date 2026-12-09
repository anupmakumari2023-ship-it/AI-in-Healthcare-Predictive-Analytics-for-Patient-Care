"""
Flask Application for AI in Healthcare: Predictive Analytics for Patient Care.
Provides clinical decision support, symptom analysis, disease prediction, and therapeutic guidance.
"""

import csv
import os
import pickle
import secrets
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(16)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "svc.pkl")

SYMPTOMS_PATH = os.path.join(DATA_DIR, "symptoms.csv")
DESCRIPTION_PATH = os.path.join(DATA_DIR, "description.csv")
PRECAUTIONS_PATH = os.path.join(DATA_DIR, "precautions.csv")
DIETS_PATH = os.path.join(DATA_DIR, "diets.csv")
WORKOUTS_PATH = os.path.join(DATA_DIR, "workouts.csv")

model = None
symptom_columns = []
descriptions_map = {}
precautions_map = {}
diets_map = {}
workouts_map = {}


def load_knowledge_bases():
    global model, symptom_columns, descriptions_map, precautions_map, diets_map, workouts_map

    if not os.path.exists(MODEL_PATH):
        from train_model import train
        train()

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(SYMPTOMS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        symptom_columns = [col.strip() for col in header[:-1]]

    with open(DESCRIPTION_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        descriptions_map = {row["disease"].strip(): row["description"].strip() for row in reader}

    with open(PRECAUTIONS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                precautions_map[row[0].strip()] = [p.strip() for p in row[1:] if p.strip()]

    with open(DIETS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                diets_map[row[0].strip()] = [d.strip() for d in row[1:] if d.strip()]

    with open(WORKOUTS_PATH, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            if row:
                workouts_map[row[0].strip()] = [w.strip() for w in row[1:] if w.strip()]


load_knowledge_bases()


def validate_symptoms(selected):
    """Validate incoming symptom list against known feature schema."""
    if not isinstance(selected, list):
        return [], ["'symptoms' must be a JSON array of symptom identifiers."]
    cleaned = [str(s).strip() for s in selected if isinstance(s, str) and s.strip()]
    if not cleaned:
        return [], ["Please provide at least one symptom identifier."]
    known_set = set(symptom_columns)
    unknown = [s for s in cleaned if s not in known_set]
    if unknown:
        return [], [f"Unrecognized symptom key(s): {', '.join(unknown)}."]
    # Preserve order while deduplicating
    unique_valid = list(dict.fromkeys(cleaned))
    return unique_valid, []


def predict_disease(selected_symptoms):
    """
    Encode selected symptoms into a binary one-hot vector matching feature column order,
    and return top disease, calibrated probability, and top-3 differential rankings.
    """
    valid_symptoms, errors = validate_symptoms(selected_symptoms)
    if errors:
        raise ValueError(" ".join(errors))

    vector = [1 if col in valid_symptoms else 0 for col in symptom_columns]
    predicted_disease = model.predict([vector])[0]

    top_predictions = []
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probs = list(model.predict_proba([vector])[0])
        classes = list(getattr(model, "classes", []))
        if not classes and getattr(model, "sklearn_model", None) is not None:
            classes = list(model.sklearn_model.classes_)
        if classes and len(classes) == len(probs):
            ranked = sorted(zip(classes, probs), key=lambda x: x[1], reverse=True)
            predicted_disease = ranked[0][0]
            confidence = round(float(ranked[0][1]) * 100, 1)
            top_predictions = [
                {"disease": cls, "probability": round(float(p) * 100, 1)}
                for cls, p in ranked[:3]
            ]
        else:
            confidence = round(float(max(probs)) * 100, 1)

    return {
        "disease": predicted_disease,
        "confidence": confidence,
        "top_predictions": top_predictions,
        "description": descriptions_map.get(predicted_disease, "Clinical description unavailable."),
        "precautions": precautions_map.get(predicted_disease, ["Consult a licensed physician."]),
        "diets": diets_map.get(predicted_disease, ["Maintain balanced nutrition and hydration."]),
        "workouts": workouts_map.get(predicted_disease, ["Rest and avoid physical strain."]),
        "matched_symptoms": [s.replace("_", " ").title() for s in valid_symptoms],
    }


@app.route("/", methods=["GET"])
def home():
    formatted_symptoms = [{"id": s, "label": s.replace("_", " ").title()} for s in symptom_columns]
    return render_template(
        "index.html",
        symptoms=formatted_symptoms,
        selected_symptoms=[],
        result=None,
        error=None,
    )


@app.route("/predict", methods=["POST"])
def predict():
    formatted_symptoms = [{"id": s, "label": s.replace("_", " ").title()} for s in symptom_columns]
    selected = request.form.getlist("symptoms")

    valid_symptoms, errors = validate_symptoms(selected)
    if errors:
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            selected_symptoms=selected,
            result=None,
            error="Please select at least one presenting symptom to perform predictive inference.",
        ), 400

    try:
        result = predict_disease(valid_symptoms)
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            selected_symptoms=valid_symptoms,
            result=result,
            error=None,
        )
    except Exception as e:
        return render_template(
            "index.html",
            symptoms=formatted_symptoms,
            selected_symptoms=valid_symptoms,
            result=None,
            error=f"Prediction error occurred: {str(e)}",
        ), 500


@app.route("/api/health", methods=["GET"])
def api_health():
    return jsonify({
        "status": "healthy",
        "model_loaded": model is not None,
        "symptom_count": len(symptom_columns),
        "condition_count": len(descriptions_map),
    })


@app.route("/api/symptoms", methods=["GET"])
def api_symptoms():
    return jsonify({
        "status": "success",
        "count": len(symptom_columns),
        "symptoms": symptom_columns,
    })


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Programmatic JSON endpoint for symptom-based prediction."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict) or "symptoms" not in data:
        return jsonify({"error": "JSON body with a 'symptoms' list is required.", "status": "failed"}), 400

    valid_symptoms, errors = validate_symptoms(data.get("symptoms"))
    if errors:
        return jsonify({
            "error": " ".join(errors),
            "valid_symptoms": symptom_columns,
            "status": "failed",
        }), 400

    try:
        result = predict_disease(valid_symptoms)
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
