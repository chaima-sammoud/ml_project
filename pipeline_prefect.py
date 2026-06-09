"""python pipeline_prefect.py --flow all
python pipeline_prefect.py --flow train
python pipeline_prefect.py --flow evaluate
python pipeline_prefect.py --flow code
python pipeline_prefect.py --flow install

dddd
test
"""

import argparse
import subprocess
import sys
import os


from prefect import flow, task, get_run_logger
from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
PLOT_PATH = "confusion_matrix.png"
TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


@task(name="install-dependencies", log_prints=True)
def task_install_dependencies():
    logger = get_run_logger()
    logger.info("Installation des dépendances...")

    result = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError("Echec installation")

    logger.info("Dépendances installées avec succès")


@task(name="git-clone", log_prints=True)
def task_git_clone():
    logger = get_run_logger()
    logger.info("Récupération du projet depuis GitHub...")

    result = subprocess.run(
        ["git", "pull"],
        capture_output=True,
        text=True,
    )

    logger.info(result.stdout or "Repo déjà à jour")
    if result.returncode != 0:
        logger.warning(f"Erreur git pull : {result.stderr}")

    logger.info("Récupération terminée")


@task(name="format-code", log_prints=True)
def task_format_code():
    logger = get_run_logger()
    logger.info("Formatage du code avec Black...")
    files = [f for f in TARGET_FILES if os.path.exists(f)]
    result = subprocess.run(
        [sys.executable, "-m", "black"] + files,
        capture_output=True,
        text=True,
    )
    logger.info(result.stdout or result.stderr)
    logger.info("Formatage terminé")


@task(name="code-quality", log_prints=True)
def task_code_quality():
    logger = get_run_logger()
    logger.info("Qualité du code avec Flake8...")
    files = [f for f in TARGET_FILES if os.path.exists(f)]
    result = subprocess.run(
        [sys.executable, "-m", "flake8", "--max-line-length=100", "--ignore=E501,W503"]
        + files,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        logger.warning(f"Problèmes détectés :\n{result.stdout}")
    else:
        logger.info("Aucun problème détecté")


@task(name="code-security", log_prints=True)
def task_code_security():
    logger = get_run_logger()
    logger.info("Sécurité du code avec Bandit...")
    files = [f for f in TARGET_FILES if os.path.exists(f)]
    result = subprocess.run(
        [sys.executable, "-m", "bandit", "-ll", "-q"] + files,
        capture_output=True,
        text=True,
    )
    logger.info(result.stdout or "Aucun problème détecté")
    logger.info("Analyse sécurité terminée")


@task(name="unit-tests", log_prints=True)
def task_unit_tests():
    logger = get_run_logger()
    logger.info("Tests unitaires avec Pytest...")
    test_file = "test_model_pipeline.py"

    if not os.path.exists(test_file):
        logger.info(f"Création de {test_file}...")
        with open(test_file, "w", encoding="utf-8") as f:
            f.write("""import pytest
import numpy as np
import pandas as pd
from model_pipeline import prepare_data, train_model, save_model, load_model

@pytest.fixture
def csv_file(tmp_path):
    np.random.seed(42)
    n = 100
    data = {
        "RowNumber": range(n), "CustomerId": range(n),
        "Surname": ["X"]*n,
        "CreditScore": np.random.randint(300, 900, n),
        "Geography": np.random.choice(["France", "Germany"], n),
        "Gender": np.random.choice(["Male", "Female"], n),
        "Age": np.random.randint(18, 70, n),
        "Tenure": np.random.randint(0, 10, n),
        "Balance": np.random.uniform(0, 200000, n),
        "NumOfProducts": np.random.randint(1, 4, n),
        "HasCrCard": np.random.randint(0, 2, n),
        "IsActiveMember": np.random.randint(0, 2, n),
        "EstimatedSalary": np.random.uniform(10000, 200000, n),
        "Exited": np.random.randint(0, 2, n),
    }
    path = tmp_path / "test.csv"
    pd.DataFrame(data).to_csv(path, index=False)
    return str(path)

def test_prepare_data(csv_file):
    result = prepare_data(csv_file)
    assert len(result) == 4

def test_train_model(csv_file):
    x_train, _, y_train, _ = prepare_data(csv_file)
    model = train_model(x_train, y_train, n_estimators=5)
    assert hasattr(model, "predict")

def test_save_load_model(csv_file, tmp_path):
    x_train, x_test, y_train, _ = prepare_data(csv_file)
    model = train_model(x_train, y_train, n_estimators=5)
    path = str(tmp_path / "model.joblib")
    save_model(model, path)
    loaded = load_model(path)
    assert list(model.predict(x_test)) == list(loaded.predict(x_test))

def test_load_model_not_found():
    with pytest.raises(FileNotFoundError):
        load_model("inexistant.joblib")
""")

    result = subprocess.run(
        [sys.executable, "-m", "pytest", test_file, "-v", "--tb=short"],
        capture_output=True,
        text=True,
    )
    logger.info(result.stdout)
    if result.returncode != 0:
        raise RuntimeError("Des tests ont échoué")
    logger.info("Tous les tests sont passés")


@task(name="prepare-data", log_prints=True)
def task_prepare_data():
    logger = get_run_logger()
    logger.info("Préparation des données...")

    x_train, x_test, y_train, y_test = prepare_data(DATA_PATH)

    logger.info("Données prêtes")
    return x_train, x_test, y_train, y_test


@task(name="train-model", log_prints=True)
def task_train_model(x_train, y_train):
    logger = get_run_logger()
    logger.info("Entraînement du modèle...")

    model = train_model(x_train, y_train)

    logger.info("Modèle entraîné")
    return model


@task(name="save-model", log_prints=True)
def task_save_model(model):
    logger = get_run_logger()
    logger.info(f"Sauvegarde du modèle dans {MODEL_PATH}...")

    save_model(model, MODEL_PATH)

    logger.info("Modèle sauvegardé")


@task(name="load-model", log_prints=True)
def task_load_model():
    logger = get_run_logger()
    logger.info(f"Chargement du modèle depuis {MODEL_PATH}...")

    model = load_model(MODEL_PATH)

    logger.info("Modèle chargé")
    return model


@task(name="evaluate-model", log_prints=True)
def task_evaluate_model(model, x_test, y_test):
    logger = get_run_logger()
    logger.info("Evaluation du modèle...")

    metrics = evaluate_model(model, x_test, y_test, plot_path=PLOT_PATH)

    logger.info(f"Accuracy : {metrics['accuracy']*100:.2f}%")
    return metrics


@flow(name="train", log_prints=True)
def flow_train():
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_load_model()
    task_evaluate_model(model, x_test, y_test)


@flow(name="code", log_prints=True)
def flow_code():
    task_format_code()
    task_code_quality()
    task_code_security()
    task_unit_tests()


@flow(name="all", log_prints=True)
def flow_all():
    task_install_dependencies()
    task_git_clone()
    task_format_code()
    task_code_quality()
    task_code_security()
    task_unit_tests()
    x_train, x_test, y_train, y_test = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model)
    task_evaluate_model(model, x_test, y_test)


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "evaluate": flow_evaluate,
    "code": flow_code,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", type=str, default="all")
    args = parser.parse_args()

    flow_name = args.flow.lower()

    if flow_name not in FLOWS:
        print(f"Flow inconnu : {flow_name}")
        print(f"Flows disponibles : {list(FLOWS.keys())}")
    else:
        FLOWS[flow_name]()
