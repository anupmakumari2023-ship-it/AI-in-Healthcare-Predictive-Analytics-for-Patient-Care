import pandas as pd
from sklearn.svm import SVC
import pickle
import os

DATA_PATH = "data/symptoms.csv"
MODEL_PATH = "models/svc.pkl"

df = pd.read_csv(DATA_PATH)

X = df.drop("disease", axis=1)
y = df["disease"]

model = SVC(kernel="linear", probability=True)
model.fit(X, y)

os.makedirs("models", exist_ok=True)

with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully.")
print("Saved to:", MODEL_PATH)
print("Number of symptoms:", len(X.columns))
print("Number of diseases:", y.nunique())
