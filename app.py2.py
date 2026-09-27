from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

app = Flask(__name__)

DATA_DIR = "data"
MODEL_PATH = "models/svc.pkl"
SYMPTOMS_PATH = os.path.join(DATA_DIR, "symptoms.csv")
DESCRIPTION_PATH = os.path.join(DATA_DIR, "description.csv")
PRECAUTIONS_PATH = os.path.join(DATA_DIR, "precautions.csv")
DIETS_PATH = os.path.join(DATA_DIR, "diets.csv")
WORKOUT_PATH = os.path.join(DATA_DIR, "workouts.csv")

# Load model and data
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

symptoms_df = pd.read_csv(SYMPTOMS_PATH)
description_df = pd.read_csv(DESCRIPTION_PATH)
precautions_df = pd.read_csv(PRECAUTIONS_PATH)
diets_df = pd.read_csv(DIETS_PATH)
workout_df = pd.read_csv(WORKOUT_PATH)

symptom_columns = [c for c in symptoms_df.columns if c != "disease"]


def get_prediction(selected_symptoms):
    """Convert selected symptoms into a 0/1 vector and predict a disease."""
    vector = [1 if symptom in selected_symptoms else 0 for symptom in symptom_columns]
    prediction = model.predict([vector])[0]
    return prediction


def get_details(disease):
    """Retrieve information related to the predicted disease."""
    description = description_df.loc[
        description_df["disease"] == disease, "description"
    ].tolist()

    precautions = precautions_df.loc[
        precautions_df["disease"] == disease
    ].drop(columns=["disease"], errors="ignore").values.flatten().tolist()
    precautions = [x for x in precautions if pd.notna(x) and str(x).strip()]

    diets = diets_df.loc[
        diets_df["disease"] == disease
    ].drop(columns=["disease"], errors="ignore").values.flatten().tolist()
    diets = [x for x in diets if pd.notna(x) and str(x).strip()]

    workouts = workout_df.loc[
        workout_df["disease"] == disease
    ].drop(columns=["disease"], errors="ignore").values.flatten().tolist()
    workouts = [x for x in workouts if pd.notna(x) and str(x).strip()]

    return {
        "description": description[0] if description else "No description available.",
        "precautions": precautions,
        "diets": diets,
        "workouts": workouts,
    }


@app.route("/")
def home():
    return render_template(
        "index.html",
        symptoms=symptom_columns,
        result=None,
        error=None
    )


@app.route("/predict", methods=["POST"])
def predict():
    selected_symptoms = request.form.getlist("symptoms")

    if not selected_symptoms:
        return render_template(
            "index.html",
            symptoms=symptom_columns,
            result=None,
            error="Please select at least one symptom."
        )

    try:
        disease = get_prediction(selected_symptoms)
        details = get_details(disease)

        result = {
            "disease": disease,
            **details
        }

        return render_template(
            "index.html",
            symptoms=symptom_columns,
            result=result,
            error=None
        )
    except Exception as e:
        return render_template(
            "index.html",
            symptoms=symptom_columns,
            result=None,
            error=f"Prediction error: {e}"
        )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/developer")
def developer():
    return render_template("developer.html")


if __name__ == "__main__":
    app.run(debug=True)
