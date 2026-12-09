"""
Automated Unit & Integration Tests for AI in Healthcare Web Application.
"""

import unittest
from app import app, predict_disease, symptom_columns
from evaluate_model import evaluate_stratified_kfold


class HealthcareAppTestCase(unittest.TestCase):
    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_symptoms_loaded(self):
        self.assertEqual(len(symptom_columns), 20)
        self.assertIn("fever", symptom_columns)
        self.assertIn("cough", symptom_columns)

    def test_prediction_logic_and_top3(self):
        result = predict_disease(["fever", "cough", "sore_throat", "runny_nose", "body_ache", "chills"])
        self.assertEqual(result["disease"], "Flu")
        self.assertGreaterEqual(result["confidence"], 30.0)
        self.assertEqual(len(result["top_predictions"]), 3)
        self.assertIsInstance(result["precautions"], list)
        self.assertGreater(len(result["precautions"]), 0)

    def test_routes_status_200(self):
        for route in ("/", "/about", "/developer", "/api/health", "/api/symptoms"):
            res = self.client.get(route)
            self.assertEqual(res.status_code, 200, f"Route {route} failed")

    def test_predict_post_route_and_empty_form(self):
        res = self.client.post("/predict", data={"symptoms": ["fever", "cough", "fatigue"]})
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Top Diagnostic Match", res.data)
        self.assertIn(b"Top-3 Differential Probabilities", res.data)

        empty_res = self.client.post("/predict", data={})
        self.assertEqual(empty_res.status_code, 400)

    def test_api_predict_json_validation(self):
        ok_res = self.client.post("/api/predict", json={"symptoms": ["fever", "cough", "fatigue"]})
        self.assertEqual(ok_res.status_code, 200)
        payload = ok_res.get_json()
        self.assertEqual(payload["status"], "success")
        self.assertIn("top_predictions", payload["data"])

        for bad_body in ({}, {"symptoms": []}, {"symptoms": ["unknown_symptom_xyz"]}, {"symptoms": "fever"}):
            bad_res = self.client.post("/api/predict", json=bad_body)
            self.assertEqual(bad_res.status_code, 400)

    def test_stratified_cv_evaluation(self):
        metrics = evaluate_stratified_kfold(n_splits=3)
        self.assertEqual(metrics["dataset_rows"], 27)
        self.assertEqual(metrics["num_classes"], 9)
        self.assertGreaterEqual(metrics["accuracy"], 0.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
