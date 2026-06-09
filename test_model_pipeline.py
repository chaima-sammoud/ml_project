import pytest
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
