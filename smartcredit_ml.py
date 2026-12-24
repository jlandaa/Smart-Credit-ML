"""Script de entrenamiento reproducible para Smart-Credit-ML (XGBoost + Pipeline Scikit-Learn)."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from credit_engine import FEATURE_COLUMNS


def entrenar_modelo(
    dataset_path: str | Path = "credit_risk_dataset.csv",
    model_output_path: str | Path = "smartcredit_model_landa.pkl",
) -> Pipeline:
    """Entrena el pipeline de riesgo crediticio y persiste el artefacto serializado."""
    ruta_csv = Path(dataset_path)
    if not ruta_csv.exists():
        raise FileNotFoundError(
            f"No se encontró el dataset '{ruta_csv}'. "
            "Descárgalo desde Kaggle (credit-risk-dataset) antes de entrenar."
        )

    df = pd.read_csv(ruta_csv)
    print("Dataset cargado con éxito.")

    # Eliminamos outliers extremos preservando NaN para que actúe el SimpleImputer
    edad_valida = df["person_age"] < 95
    antiguedad_valida = df["person_emp_length"].isna() | (df["person_emp_length"] < 60)
    df = df[edad_valida & antiguedad_valida]
    print(f"Dataset limpio: {len(df)} registros.")

    X = df[FEATURE_COLUMNS]
    y = df["loan_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=5,
                    scale_pos_weight=4,
                    random_state=42,
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    print("\n--- REPORTE DE CLASIFICACIÓN ---")
    print(classification_report(y_test, y_pred))
    print(f"ROC-AUC Score: {roc_auc:.4f}")

    joblib.dump(model, model_output_path)
    print(f"Modelo '{model_output_path}' guardado exitosamente.")
    return model


if __name__ == "__main__":
    entrenar_modelo()
