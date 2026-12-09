# 🏥 AI in Healthcare — Predictive Analytics for Patient Care

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask_3.x-black?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn_SVC-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Tests: Passing](https://img.shields.io/badge/Tests-6%2F6_Passing-success)](#-testing--validation)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> An educational clinical decision-support and predictive analytics web application built with **Python, Flask, and Scikit-Learn (`SVC`)**. It encodes patient-reported symptoms into a 20-dimensional binary vector, predicts top-3 differential diagnostic probabilities, and pairs predictions with relational precautions, dietary guidance, and recovery advisories.

---

> [!IMPORTANT]
> **Educational & Non-Clinical Disclaimer:**  
> This project is strictly an **academic portfolio and clinical informatics demonstration**. It is **not a clinically validated diagnostic tool** and **does not constitute medical advice, diagnosis, or treatment**. The training dataset (`data/symptoms.csv`) contains 27 synthetic prototype symptom profiles across 9 primary-care conditions. Always consult a qualified physician for medical decisions.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Problem Statement & Objectives](#-problem-statement--objectives)
- [Dataset Overview](#-dataset-overview)
- [System Architecture & ML Workflow](#-system-architecture--ml-workflow)
- [Genuine Model Evaluation Results](#-genuine-model-evaluation-results)
- [Application Screenshots](#-application-screenshots)
- [Folder Structure](#-folder-structure)
- [Installation & Quick Start](#-installation--quick-start)
- [API Documentation](#-api-documentation)
- [Testing & Validation](#-testing--validation)
- [Known Limitations & Future Scope](#-known-limitations--future-scope)
- [Author & Contact](#-author--contact)

---

## 🌟 Project Overview

**AI in Healthcare** demonstrates an end-to-end supervised ML pipeline—from deterministic binary feature encoding and reproducible training (`train_model.py`) to cross-validated evaluation (`evaluate_model.py`), REST API inference (`app.py`), and an interactive clinical dashboard (`templates/index.html`).

---

## 🎯 Problem Statement & Objectives

- **Problem Statement:** Rule-tree symptom checkers break down when overlapping symptoms appear across respiratory, metabolic, and cardiovascular conditions. Structured ML classification with calibrated confidence probabilities and top-3 differential rankings provides clearer decision support.
- **Objectives:**
  1. Maintain a deterministic 20-feature binary symptom schema shared identically between training and inference.
  2. Train and evaluate a multiclass Support Vector Classifier (`SVC(kernel="linear", probability=True)`) with a lightweight calibrated multinomial fallback (`model_engine.py`) so the app runs cleanly in both full ML and minimal Python environments.
  3. Enforce strict input validation (`validate_symptoms`) on both web form and REST API endpoints.
  4. Map predicted conditions to four structured clinical knowledge bases (`description.csv`, `precautions.csv`, `diets.csv`, `workouts.csv`).

---

## 📊 Dataset Overview

- **Source File:** `data/symptoms.csv` (**27 clinical symptom profiles × 20 binary symptom features**, **9 balanced disease classes** with 3 profiles per class).
- **Target Classes:** `Asthma`, `Bronchitis`, `Cold`, `Diabetes`, `Flu`, `Gastroenteritis`, `Hypertension`, `Migraine`, `Pneumonia`.
- **Relational Knowledge Bases (`data/`):**
  - `description.csv`: Condition overview for each of the 9 classes.
  - `precautions.csv`: 4 preventive steps per condition.
  - `diets.csv`: 4 dietary recommendations per condition.
  - `workouts.csv`: 4 physical recovery/rest advisories per condition.

---

## 🏗️ System Architecture & ML Workflow

```mermaid
flowchart TD
    UI["Web UI / JSON Client<br/>(Selected Symptom Keys)"] --> Val["Schema Validation<br/>(validate_symptoms)"]
    Val --> Enc["20-Dim Binary Vectorizer<br/>x ∈ {0, 1}²⁰"]
    Enc --> Model["ClinicalDiseasePredictor<br/>(Scikit-Learn SVC / Calibrated Fallback)"]
    Model --> Rank["Top-1 Match + Top-3 Differential Probabilities"]
    Rank --> KB["Relational CSV Lookup<br/>(description, precautions, diets, workouts)"]
    KB --> Out["Web Dashboard Card / JSON API Response"]
```

### Preprocessing & Prediction Pipeline (`model_engine.py` & `app.py`)
1. **Validation:** Rejects non-list payloads, empty symptom sets, and unknown symptom identifiers with HTTP `400`.
2. **Vectorization:** Maps valid symptoms onto the canonical 20-column header order from `data/symptoms.csv`.
3. **Classification:** Uses `SVC(kernel="linear", probability=True)` when `scikit-learn` is installed, or the built-in calibrated multinomial cosine-likelihood engine (`predict_proba` via softmax normalization) otherwise.
4. **Post-Processing:** Ranks all 9 classes by predicted probability to surface the primary match alongside the **Top-3 Differential Probabilities**.

---

## 🧪 Genuine Model Evaluation Results

Run `python3 evaluate_model.py` to reproduce **Stratified 3-Fold Cross-Validation** across all 27 profiles (`reports/evaluation_metrics.json`):

| Evaluation Metric | Verified 3-Fold CV Result | Notes |
|---|---:|---|
| **Protocol** | Stratified 3-Fold CV | 9 classes × 3 profiles each (`27` out-of-fold predictions) |
| **Accuracy** | **85.19%** (`23 / 27`) | Evaluated using `ClinicalDiseasePredictor` fallback engine |
| **Macro Precision** | **79.63%** | Unweighted mean across all 9 disease classes |
| **Macro Recall** | **85.19%** | Unweighted mean across all 9 disease classes |
| **Macro F1-Score** | **81.48%** | Harmonic mean per class |
| **Macro ROC-AUC (OvR)** | **0.9969** | One-vs-Rest trapezoidal ROC-AUC across probability rankings |

*(Note: Because the academic dataset has 27 curated profiles, these metrics measure generalization across the 3-fold splits of those profiles rather than real-world hospital populations.)*

![Model Evaluation Confusion Matrix](assets/model_evaluation.png)

---

## 🖥️ Application Screenshots

![HealthPredict AI Web Interface](assets/app_screenshot.png)
*Live Flask UI prediction output for Flu symptoms showing preserved symptom checkboxes, confidence bar, Top-3 Differential Probabilities, precautions, diet, and workout guidance.*

---

## 📂 Folder Structure

```text
AI-in-Healthcare-Predictive-Analytics-for-Patient-Care/
├── assets/
│   ├── app_screenshot.png       # Flask UI screenshot
│   └── model_evaluation.png     # 3-Fold CV confusion matrix & metrics visual
├── data/
│   ├── symptoms.csv             # 27 rows x 20 binary symptom features (9 classes)
│   ├── description.csv          # Clinical condition summaries
│   ├── precautions.csv          # 4 precaution steps per class
│   ├── diets.csv                # 4 dietary recommendations per class
│   └── workouts.csv             # 4 recovery advisories per class
├── models/
│   └── svc.pkl                  # Serialized ClinicalDiseasePredictor
├── reports/
│   └── evaluation_metrics.json  # Reproducible 3-Fold CV evaluation JSON
├── templates/
│   ├── index.html               # Symptom selector + Top-3 differential card
│   ├── about.html               # Architecture & methodology page
│   └── developer.html           # Developer profile page
├── app.py                       # Flask server, input validation & REST endpoints
├── evaluate_model.py            # Stratified 3-Fold CV evaluation runner
├── model_engine.py              # SVC + calibrated likelihood predictor class
├── train_model.py               # Reproducible model training script
├── test_app.py                  # Automated unit & integration tests (6 tests)
├── requirements.txt
└── README.md
```

---

## 🛠️ Installation & Quick Start

```bash
git clone https://github.com/anupmakumari2023-ship-it/AI-in-Healthcare-Predictive-Analytics-for-Patient-Care.git
cd AI-in-Healthcare-Predictive-Analytics-for-Patient-Care

python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Train, Evaluate & Run
```bash
python3 train_model.py     # Retrain models/svc.pkl from data/symptoms.csv
python3 evaluate_model.py  # Reproduce 3-Fold CV metrics -> reports/evaluation_metrics.json
python3 app.py             # Start Flask app at http://localhost:5000
```

---

## 📡 API Documentation

- `GET /api/health` — Returns model load status, symptom count (`20`), and condition count (`9`).
- `GET /api/symptoms` — Returns canonical list of 20 valid symptom keys.
- `POST /api/predict` — Validates symptom array and returns primary match, `top_predictions` (top 3), and clinical guidance:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["fever", "cough", "sore_throat", "runny_nose", "body_ache", "chills"]}'
```

---

## 🧪 Testing & Validation

```bash
python3 test_app.py
```
Verifies all 6 automated tests (`Ran 6 tests in 0.040s — OK`): symptom schema loading, Flu prediction + top-3 probabilities, HTTP 200 across all UI/API routes, HTTP 400 validation on empty/invalid/unknown symptom inputs, and 3-Fold CV evaluation execution.

---

## ⚠️ Known Limitations & Future Scope

- **Small Synthetic Dataset:** 27 binary profiles limit real-world clinical coverage; expanding to larger de-identified datasets (e.g., MIMIC-IV / clinical symptom ontologies) is planned.
- **Binary Inputs Only:** Symptoms are currently modeled as `0/1` without duration or severity weighting.
- **Future Scope:** Severity-weighted feature encoding, HL7/FHIR integration, and SHAP/feature-importance explanations per prediction.

---

## 👩‍💻 Author & Contact

**Anupma Kumari**  
*B.Tech in Computer Science and Business Systems, Vellore Institute of Technology (VIT)*  
- **GitHub:** [@anupmakumari2023-ship-it](https://github.com/anupmakumari2023-ship-it)
- **Email:** [kanupma93@gmail.com](mailto:kanupma93@gmail.com)
- **Academic Email:** [anupma.kumari2023@vitstudent.ac.in](mailto:anupma.kumari2023@vitstudent.ac.in)
