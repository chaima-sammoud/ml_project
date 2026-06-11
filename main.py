"""
source venv/bin/activate

python main.py --step all

test

Utilisation :
python main.py --step all                         # Pipeline complet
python main.py --step prepare                     # Juste la préparation
python main.py --step train                       # Juste l'entraînement
python main.py --step evaluate                    # Juste l'évaluation
python main.py --step save                        # Juste la sauvegarde
python main.py --step load                        # Juste le chargement
python main.py --step predict --sample "850,0,43,2,125510.82,1,1,1,79084.10"
"""

import argparse
import sys
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict,
)

# ── Configuration par défaut
DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
PLOT_PATH = "confusion_matrix.png"


def run_pipeline(args):
    """Exécute l'étape demandée par l'utilisateur."""

    step = args.step.lower()

    # ── ALL : pipeline complet
    if step == "all":
        print("=" * 55)
        print("   PIPELINE COMPLET — Churn Prediction")
        print("=" * 55)
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(x_train, y_train)
        evaluate_model(model, x_test, y_test, plot_path=PLOT_PATH)
        save_model(model, MODEL_PATH)
        print("\n✅ Pipeline terminé avec succès !")

    # ── PREPARE
    elif step == "prepare":
        prepare_data(DATA_PATH)

    # ── TRAIN
    elif step == "train":
        print("→ Préparation des données pour l'entraînement ...")
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(x_train, y_train)
        save_model(model, MODEL_PATH)

    # ── EVALUATE
    elif step == "evaluate":
        print("→ Préparation des données pour l'évaluation ...")
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        model = load_model(MODEL_PATH)
        evaluate_model(model, x_test, y_test, plot_path=PLOT_PATH)

    # ── SAVE
    elif step == "save":
        print("→ Entraînement puis sauvegarde ...")
        x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)
        model = train_model(x_train, y_train)
        save_model(model, MODEL_PATH)

    # ── LOAD
    elif step == "load":
        model = load_model(MODEL_PATH)
        print(f"   Type du modèle chargé : {type(model)}")

    # ── PREDICT
    elif step == "predict":
        if not args.sample:
            print("❌ Erreur : --sample requis pour --step predict")
            print('   Exemple : --sample "850,0,43,2,125510.82,1,1,1,79084.10"')
            sys.exit(1)
        try:
            sample = [float(v) for v in args.sample.split(",")]
        except ValueError:
            print(
                "❌ Erreur : --sample doit contenir des nombres séparés par des virgules."
            )
            sys.exit(1)

        model = load_model(MODEL_PATH)
        predict(model, sample)

    else:
        print(f"❌ Étape inconnue : '{step}'")
        print(
            "   Étapes disponibles : all | prepare | train | evaluate | save | load | predict"
        )
        sys.exit(1)


# ── Point d'entrée CLI
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline ML — Prédiction du Churn Bancaire",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--step",
        type=str,
        default="all",
        help=(
            "Étape à exécuter :\n"
            "  all       → Pipeline complet\n"
            "  prepare   → Charger & prétraiter les données\n"
            "  train     → Entraîner & sauvegarder le modèle\n"
            "  evaluate  → Évaluer le modèle chargé\n"
            "  save      → Entraîner et sauvegarder\n"
            "  load      → Charger le modèle\n"
            "  predict   → Prédire (nécessite --sample)\n"
        ),
    )
parser.add_argument(
    "--sample",
    type=str,
    default=None,
    help=(
        "Valeurs pour la prédiction (séparées par virgules) :\n"
        "  CreditScore, Gender(0/1), Age, Tenure, Balance,\n"
        "  NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary\n"
        '  Exemple : "850,0,43,2,125510.82,1,1,1,79084.10"'
    ),
)

args = parser.parse_args()
run_pipeline(args)
