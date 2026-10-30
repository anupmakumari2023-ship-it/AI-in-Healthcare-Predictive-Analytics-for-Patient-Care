"""
Automated Unit and Smoke Tests for AI in Healthcare Web Application.
"""

import unittest
from app import app, predict_disease, symptom_columns


class HealthcareAppTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_symptoms_loaded(self):
        """Verify symptom feature list is populated."""
        self.assertGreater(len(symptom_columns), 10)
        self.assertIn("fever", symptom_columns)
        self.assertIn("cough", symptom_columns)

    def test_prediction_logic(self):
        """Verify disease prediction on known flu symptoms."""
        result = predict_disease(["fever", "cough", "sore_throat", "runny_nose", "body_ache", "chills"])
        self.assertIn("disease", result)
        self.assertEqual(result["disease"], "Flu")
        self.assertGreaterEqual(result["confidence"], 30.0)
        self.assertIsInstance(result["precautions"], list)
        self.assertGreater(len(result["precautions"]), 0)

    def test_home_route(self):
        """Verify GET / returns 200 with symptoms form."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Select Presenting Symptoms", response.data)

    def test_predict_post_route(self):
        """Verify POST /predict returns valid disease diagnostics."""
        response = self.client.post("/predict", data={"symptoms": ["fever", "cough", "fatigue"]})
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Top Diagnostic Match", response.data)

    def test_api_predict_json(self):
        """Verify POST /api/predict returns valid JSON response."""
        response = self.client.post(
            "/api/predict",
            json={"symptoms": ["fever", "cough", "fatigue"]}
        )
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertEqual(data["status"], "success")
        self.assertIn("disease", data["data"])


if __name__ == "__main__":
    unittest.main()
