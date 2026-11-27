"""The three candidate models: Naive Bayes, Random Forest and SVM, built from one seed.

Classes are unbalanced (about 3% lesions), so RF and SVM use class weights.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_models(seed: int) -> dict[str, Pipeline]:
    return {
        "naive_bayes": make_pipeline(GaussianNB()),
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            n_jobs=-1, random_state=seed)),
        "svm": make_pipeline(StandardScaler(), SVC(
            kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", random_state=seed)),
    }


def scores(model: Pipeline, X) -> np.ndarray:
    """A continuous score where higher means more likely a lesion."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
