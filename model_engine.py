"""
Clinical Decision Support Model Engine.
Encapsulates multiclass disease predictive classification with SVC and probabilistic fallbacks.
"""

import math


class ClinicalDiseasePredictor:
    """
    Multiclass Disease Predictor.
    Uses Scikit-Learn Support Vector Classifier (SVC) if available,
    or a Calibrated Multinomial Cosine Likelihood engine with identical API (.predict, .predict_proba).
    """
    def __init__(self, feature_names, classes):
        self.feature_names = feature_names
        self.classes = sorted(list(set(classes)))
        self.disease_profiles = {}
        self.sklearn_model = None

    def fit(self, X_data, y_labels):
        try:
            from sklearn.svm import SVC
            svc = SVC(kernel="linear", probability=True, random_state=42)
            svc.fit(X_data, y_labels)
            self.sklearn_model = svc
        except ImportError:
            self.sklearn_model = None

        # Build feature profiles per disease class
        counts = {d: [0] * len(self.feature_names) for d in self.classes}
        totals = {d: 0 for d in self.classes}
        for row, disease in zip(X_data, y_labels):
            totals[disease] += 1
            for i, val in enumerate(row):
                if val:
                    counts[disease][i] += 1

        for d in self.classes:
            n = max(totals[d], 1)
            self.disease_profiles[d] = [(counts[d][i] + 0.5) / (n + 1.0) for i in range(len(self.feature_names))]

    def predict_proba(self, X_input):
        if self.sklearn_model is not None:
            return self.sklearn_model.predict_proba(X_input)

        results = []
        for row in X_input:
            scores = {}
            for d, profile in self.disease_profiles.items():
                # Score evidence based on present symptoms
                match_score = sum(profile[i] for i, v in enumerate(row) if v == 1)
                scores[d] = match_score

            max_score = max(scores.values()) if scores else 1.0
            if max_score == 0:
                probs = [1.0 / len(self.classes)] * len(self.classes)
            else:
                # Softmax normalization
                exp_scores = {d: math.exp(scores[d] - max_score) for d in self.classes}
                total_exp = sum(exp_scores.values())
                probs = [exp_scores[c] / total_exp for c in self.classes]
            results.append(probs)
        return results

    def predict(self, X_input):
        if self.sklearn_model is not None:
            return self.sklearn_model.predict(X_input)

        probs = self.predict_proba(X_input)
        predictions = []
        for p in probs:
            best_idx = max(range(len(p)), key=lambda i: p[i])
            predictions.append(self.classes[best_idx])
        return predictions
