# src/features.py
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def create_preprocessor(numeric_features, categorical_features):
    """
    ColumnTransformer with imputation + scaling (numeric)
    and imputation + one-hot encoding (categorical).
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),   # fill NaNs with median
        ("scaler", StandardScaler())
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),  # fill NaNs with most frequent
        ("ohe", OneHotEncoder(handle_unknown="ignore", dtype=int))
    ])

    preprocessor = ColumnTransformer([
        ("num", num_pipe, numeric_features),
        ("cat", cat_pipe, categorical_features),
    ], remainder="drop")

    return preprocessor
