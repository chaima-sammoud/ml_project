"""
model_pipeline.py
=================
Fonctions modulaires pour le pipeline ML de prédiction du churn bancaire.
Chaque fonction correspond à une étape précise du pipeline.
echo "# CI/CD test automatique" 

"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────
# 1. PREPARE DATA
# ─────────────────────────────────────────────

def prepare_data(filepath: str, test_size: float = 0.2, random_state: int = 1):
    print("[1/4] Chargement des données ...")
    df = pd.read_csv(filepath)

    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    columns_to_drop = ["Surname", "Geography", "RowNumber", "CustomerId"]
    df = df.drop(columns=[c for c in columns_to_drop if c in df.columns], axis=1)

    x = df.drop(["Exited"], axis=1)
    y = df["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=random_state
    )

    print(f"    → {len(x_train)} échantillons d'entraînement | {len(x_test)} de test")
    print(f"    → Features : {list(x.columns)}")
    return x_train, x_test, y_train, y_test


# ─────────────────────────────────────────────
# 2. TRAIN MODEL
# ─────────────────────────────────────────────


def train_model(x_train, y_train, n_estimators: int = 100, random_state: int = 42):
    print("[2/4] Entraînement du modèle RandomForest ...")
    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    rf.fit(x_train, y_train)
    print(f"    → Modèle entraîné avec {n_estimators} arbres.")
    return rf


# ─────────────────────────────────────────────
# 3. EVALUATE MODEL
# ─────────────────────────────────────────────


def evaluate_model(
    model,
    x_test,
    y_test,
    save_plot: bool = True,
    plot_path: str = "confusion_matrix.png",
):
    print("[3/4] Évaluation du modèle ...")
    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)

    print(f"\n    Accuracy  : {accuracy * 100:.2f} %")
    print(f"\n    Rapport de classification :\n{report}")

    disp = ConfusionMatrixDisplay(confusion_matrix=matrix)
    disp.plot()
    if save_plot:
        plt.savefig(plot_path)
        print(f"    → Matrice de confusion sauvegardée : {plot_path}")
    plt.close()

    return {"accuracy": accuracy, "report": report}


# ─────────────────────────────────────────────
# 4. SAVE MODEL
# ─────────────────────────────────────────────


def save_model(model, path: str = "classifier.joblib"):
    print(f"[4/4] Sauvegarde du modèle → {path}")
    joblib.dump(model, path)
    print(f"    → Modèle sauvegardé avec succès.")


# ─────────────────────────────────────────────
# 5. LOAD MODEL
# ─────────────────────────────────────────────


def load_model(path: str = "classifier.joblib"):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    print(f"[*] Chargement du modèle depuis {path} ...")
    model = joblib.load(path)
    print("    → Modèle chargé avec succès.")
    return model


# ─────────────────────────────────────────────
# 6. PREDICT
# ─────────────────────────────────────────────


def predict(model, sample: list):
    sample_df = pd.DataFrame(
        [sample],
        columns=[
            "CreditScore",
            "Gender",
            "Age",
            "Tenure",
            "Balance",
            "NumOfProducts",
            "HasCrCard",
            "IsActiveMember",
            "EstimatedSalary",
        ],
    )
    result = model.predict(sample_df)[0]
    label = "Va partir (Churn)" if result == 1 else "Restera (No Churn)"
    print(f"[*] Prédiction : {label} (code={result})")
    return result
