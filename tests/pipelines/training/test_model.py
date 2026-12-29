import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


def test_invariance_price():
    loaded = joblib.load("data/06_model/model.pkl")
    model = loaded["model"] if isinstance(loaded, dict) else loaded
    X_test = pd.read_csv("data/05_model_input/X_test.csv")

    X_price = X_test[X_test["price"] > 1].copy()
    X_plus = X_price.copy()
    X_plus["price"] += 1
    X_minus = X_price.copy()
    X_minus["price"] -= 1

    abs_delta = np.abs(model.predict_proba(X_minus)[:, 1] - model.predict_proba(X_plus)[:, 1])
    # Vérifie que la majorité des prédictions varient de moins de 5% pour ±1€
    assert (abs_delta < 0.05).mean() > 0.80


def test_model_prototypes():
    loaded = joblib.load("data/06_model/model.pkl")
    model = loaded["model"] if isinstance(loaded, dict) else loaded
    X_test = pd.read_csv("data/05_model_input/X_test.csv")

    kmeans = KMeans(n_clusters=10, random_state=30, n_init="auto")
    kmeans.fit(X_test)
    X_prototypes = pd.DataFrame(kmeans.cluster_centers_, columns=X_test.columns)

    preds = model.predict(X_prototypes)
    assert len(preds) == 10
