import pandas as pd
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(BASE_DIR, "dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

data = pd.read_csv(DATASET_PATH)

if "label" not in data.columns:
    raise ValueError("dataset.csv must contain a 'label' column.")

if data["label"].nunique() < 2:
    raise ValueError("Training data must contain at least two crop labels.")

X = data.drop("label", axis=1)
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
)
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)

with open(MODEL_PATH, "wb") as model_file:
    pickle.dump(model, model_file)

print(f"Model trained and saved to: {MODEL_PATH}")
print(f"Detected classes: {list(model.classes_)}")
print(f"Test accuracy: {test_accuracy:.4f}")
