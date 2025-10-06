# src/model.py
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

def build_model(preprocessor):
    """
    Builds a pipeline with preprocessing + logistic regression.
    """
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    return model
