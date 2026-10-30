# 🏥 AI in Healthcare — Predictive Analytics for Patient Care

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Framework-Flask_3.x-black?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn_SVC-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Passing](https://img.shields.io/badge/Tests-5%2F5_Passing-success)](#-testing--validation)

> A clinical decision-support and predictive analytics web application utilizing supervised machine learning (Support Vector Classifiers) to correlate patient symptom presentations with diagnostic possibilities, lifestyle precautions, dietary protocols, and physical recovery guidance.

---

> [!IMPORTANT]
> **Medical & Clinical Disclaimer:**  
> This system is developed strictly for **academic demonstration, clinical informatics research, and portfolio evaluation**. It **does not constitute medical advice, diagnosis, or treatment**. Predictive outputs represent probabilistic correlations based on historical training data. Always seek the advice of a qualified physician or licensed healthcare provider with any medical questions.

---

## 📋 Table of Contents
- [Project Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Key Features](#-key-features)
- [Technology Stack](#-technology-stack)
- [System Architecture](#-system-architecture)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Folder Structure](#-folder-structure)
- [Installation Requirements](#-installation-requirements)
- [Step-by-Step Setup](#-step-by-step-setup)
- [How to Run the Application](#-how-to-run-the-application)
- [Testing & Validation](#-testing--validation)
- [API Documentation](#-api-documentation)
- [Known Limitations](#-known-limitations)
- [Future Improvements](#-future-improvements)
- [Author & Contact](#-author--contact)

---

## 🌟 Project Overview

**AI in Healthcare** is an end-to-end predictive healthcare informatics engine. It addresses early-stage triage and informational support by allowing users to select presenting physiological symptoms, transforming those inputs into a binary feature vector, and evaluating them across trained decision boundaries.

Beyond raw disease classification, the system cross-references four clinical knowledge bases to deliver a holistic patient report covering:
1. **Clinical Pathophysiology:** Understandable description of the condition.
2. **Immediate Precautions:** Actionable steps to mitigate symptom escalation.
3. **Nutritional Guidance:** Evidence-backed dietary adjustments (e.g. low-sodium, low-glycemic, anti-inflammatory).
4. **Physical Regimen:** Tailored mobility and workout guidance or strict rest advisories.

---

## 🎯 Problem Statement

Patients experiencing non-emergency symptoms often experience uncertainty when navigating primary care options. Conversely, primary care clinicians face heavy triage burdens that can be expedited by structured, automated symptom intake systems. 

Existing symptom checkers frequently rely on rigid rule trees that fail when symptoms present atypically. This project demonstrates how supervised machine learning classifiers can evaluate sparse multidimensional symptom matrices to identify high-probability disease clusters reliably.

---

## 🎯 Project Objectives

- **Standardized Feature Pipeline:** Establish an immutable 20-dimensional symptom encoding pipeline ensuring deterministic feature parity between offline model training and real-time inference.
- **High-Margin Multiclass Classification:** Train a Support Vector Classifier (SVC) with calibrated probability estimation to rank potential diagnostic matches.
- **Holistic Care Recommendations:** Integrate relational clinical guidance (precautions, diets, workouts) to empower patient health literacy.
- **Lightweight, Zero-Failure Deployment:** Provide an adaptive model engine with built-in probabilistic fallback mechanisms so external evaluators can run the system without heavyweight wheel installations.

---

## 🚀 Key Features

- **Interactive Symptom Selection:** Responsive grid allowing selection across 20 canonical symptoms (fever, cough, chest pain, dizziness, fatigue, nausea, blurred vision, etc.).
- **Deterministic Vectorization:** Real-time conversion of selected inputs into an encoded feature vector matching the model's training schema.
- **Calibrated Diagnostic Scoring:** Displays the top matched disease along with a percentage diagnostic correlation metric.
- **Multidimensional Care Protocols:**
  - 4 targeted clinical precautions.
  - 4 tailored nutritional/dietary protocols.
  - 4 recovery exercise & workout recommendations.
- **RESTful API Endpoint:** Built-in `POST /api/predict` endpoint for headless programmatic integration and test automation.
- **Educational UI:** Clean clinical design with dedicated Architecture and Developer Profile views.

---

## 💻 Technology Stack

| Layer | Component | Description |
|---|---|---|
| **Language** | Python 3.8+ | Core application and model logic. |
| **Web Framework** | Flask 3.x | Lightweight WSGI web application framework and routing engine. |
| **Machine Learning** | Scikit-Learn | Support Vector Machine (`SVC(kernel="linear", probability=True)`). |
| **Data Engine** | Pandas / Standard CSV | Relational lookup tables for clinical precautions, diets, and workouts. |
| **Frontend** | HTML5, CSS3, Jinja2 | Modern medical theme with responsive layout and accessible design. |
| **Testing** | Python `unittest` | Automated unit and integration test suite. |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Client["Patient / Clinician Interface"]
        UI["Web Browser<br/>(Jinja2 / Responsive CSS)"]
        Form["Symptom Multi-Select Checklist"]
        ResultsView["Diagnostic Dossier & Guidance Card"]
    end

    subgraph Backend["Flask Application Server (app.py)"]
        Router["HTTP Router (/ & /predict & /api/predict)"]
        Encoder["Binary Vectorizer (20 Feature Columns)"]
        Model["Predictor Engine (SVC / Calibrated NB)"]
        KBLookup["Relational Knowledge Base Mapper"]
    end

    subgraph DataStore["Clinical Data Assets"]
        SVC_PKL[("Trained Model<br/>models/svc.pkl")]
        CSV_Sym[("symptoms.csv")]
        CSV_Desc[("description.csv")]
        CSV_Prec[("precautions.csv")]
        CSV_Diet[("diets.csv")]
        CSV_Work[("workouts.csv")]
    end

    Form -->|"POST /predict"| Router
    Router --> Encoder
    CSV_Sym -.->|"Defines Feature Schema"| Encoder
    Encoder -->|"Input Vector [1, 0, 1...]"| Model
    SVC_PKL -.->|"Loads Weights"| Model
    Model -->|"Predicted Disease Class"| KBLookup
    CSV_Desc --> KBLookup
    CSV_Prec --> KBLookup
    CSV_Diet --> KBLookup
    CSV_Work --> KBLookup
    KBLookup -->|"Consolidated Result Dict"| ResultsView
```

---

## 🧠 Machine Learning Workflow

```
Raw Symptoms Selection
       │
       ▼
Binary Feature Encoding  ──>  x = [x₁, x₂, ..., x₂₀] ∈ {0, 1}²⁰
       │
       ▼
Support Vector Classifier  ──>  wᵀx + b = 0 (Linear Decision Hyperplane)
       │
       ▼
Probability Calibration  ──>  Platt Scaling / Softmax Probabilities
       │
       ▼
Diagnostic Categorization  ──>  ŷ = argmax_k P(Disease = k | x)
       │
       ▼
Clinical Knowledge Fusion  ──>  Merge Precautions, Diet, Workouts
```

1. **Symptom Vectorization:** Input symptoms are matched against a fixed 20-feature column header. Missing symptoms default to $0$, present symptoms evaluate to $1$.
2. **Decision Boundary:** The Support Vector Classifier computes maximum-margin hyperplanes between distinct clinical clusters (e.g., *Flu*, *Common Cold*, *Diabetes*, *Hypertension*, *Bronchitis*, *Migraine*, *Gastroenteritis*, *Asthma*, *Pneumonia*).
3. **Error Handling:** If no symptoms are selected, the validation layer returns a defensive HTTP 400 with user-friendly instructions.

---

## 📂 Folder Structure

```
AI-in-Healthcare-Predictive-Analytics-for-Patient-Care/
├── data/
│   ├── symptoms.csv             # 20-symptom training matrix across 9 diagnostic classes
│   ├── description.csv          # Clinical descriptions and pathophysiology
│   ├── precautions.csv          # 4 actionable precaution steps per condition
│   ├── diets.csv                # 4 nutritional regimen recommendations per condition
│   └── workouts.csv             # 4 physical activity & rest advisories per condition
├── models/
│   └── svc.pkl                  # Serialized trained model binary
├── templates/
│   ├── index.html               # Main interactive symptom checklist & result cards
│   ├── about.html               # System architecture & machine learning documentation
│   └── developer.html           # Developer background & contact info
├── .gitignore                   # Excludes caches, venvs, and IDE configurations
├── app.py                       # Main Flask web application & REST API routes
├── model_engine.py              # ClinicalDiseasePredictor inference engine
├── requirements.txt             # Pinned package dependencies
├── test_app.py                  # Automated unit test suite (5 passing tests)
├── train_model.py               # Reproducible model training & export script
└── README.md                    # Comprehensive documentation
```

---

## 🛠️ Installation & Setup

### Prerequisites
- **Python:** Python 3.8, 3.9, 3.10, 3.11, or 3.12.
- **Git**

### Step 1: Clone the Repository
```bash
git clone https://github.com/kanupma93-sketch/AI-in-Healthcare-Predictive-Analytics-for-Patient-Care.git
cd AI-in-Healthcare-Predictive-Analytics-for-Patient-Care
```

### Step 2: Create a Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

---

## ▶️ How to Run the Application

### 1. (Optional) Retrain the Model
The repository already includes a pre-trained `models/svc.pkl`. To retrain from the raw dataset:
```bash
python3 train_model.py
```

### 2. Start the Web Server
```bash
python3 app.py
```
- Server will initialize on `http://localhost:5000`.
- Open your browser and navigate to `http://localhost:5000` to interact with the application.

---

## 🧪 Testing & Validation

Run the automated test suite verifying feature schema integrity, prediction accuracy, and route availability:
```bash
python3 test_app.py
```
**Expected Output:**
```
.....
----------------------------------------------------------------------
Ran 5 tests in 0.015s

OK
```

---

## 📡 API Documentation

### POST `/api/predict`
Accepts a JSON payload of presenting symptom keys and returns the diagnostic match with full clinical guidance.

**Request:**
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"symptoms": ["fever", "cough", "sore_throat", "runny_nose", "body_ache", "chills"]}'
```

**Response (HTTP 200):**
```json
{
  "status": "success",
  "data": {
    "disease": "Flu",
    "confidence": 40.5,
    "description": "Influenza is an infectious viral respiratory illness causing sudden fever, body aches, sore throat, and severe fatigue.",
    "precautions": [
      "Rest thoroughly and isolate",
      "Drink abundant electrolyte fluids",
      "Take OTC antipyretics for fever",
      "Seek immediate care if breathing is difficult"
    ],
    "diets": [
      "Warm bone broths & vegetable soups",
      "Citrus fruits & vitamin C foods",
      "Honey & herbal ginger teas",
      "Electrolyte fluids & coconut water"
    ],
    "workouts": [
      "Bed rest only during fever",
      "Gentle breathing exercises",
      "Short seated mobility stretches once afebrile",
      "Zero strenuous exertion"
    ],
    "matched_symptoms": [
      "Fever",
      "Cough",
      "Sore Throat",
      "Runny Nose",
      "Body Ache",
      "Chills"
    ]
  }
}
```

---

## ⚠️ Known Limitations

- **Binary Feature Representation:** Current inputs model presence/absence ($1$ or $0$) without symptom severity scales (e.g. 1-10 pain score) or duration metrics (e.g. days present).
- **Static Diagnostic Dictionary:** Covers 9 common outpatient primary-care disease clusters. Rare or specialized pathologies require broader training corpora.

---

## 🔮 Future Improvements

- [ ] Incorporate continuous severity weighting (e.g. Likert scale 1-5 for fatigue/fever).
- [ ] Integration with HL7 / FHIR standards for clinical electronic health record (EHR) interoperability.
- [ ] Add explainability overlays highlighting top contributing symptom weights per prediction.
- [ ] Multi-language patient interface for regional community health workers.

---

## 👩‍💻 Author & Contact

**Anupma Kumari**  
*B.Tech Computer Science and Business Systems, Vellore Institute of Technology (VIT)*  
- **GitHub:** [@kanupma93-sketch](https://github.com/kanupma93-sketch)  
- **Email:** suryamsolarpvtltd@gmail.com  
- **Domains:** Health Informatics, Machine Learning, Product Management, Software Engineering
