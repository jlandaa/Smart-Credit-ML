from datetime import UTC, datetime
from datetime import datetime
from pathlib import Path

import joblib
import pytest
import shap

from credit_engine import (
    FEATURE_COLUMNS,
    calcular_valor_esperado,
    construir_input_df,
    construir_registro_auditoria,
    detectar_alertas_ood,
    extraer_matriz_densa,
    formatear_df_vista,
    generar_reporte_narrativo,
    validar_perfil_crediticio,
)


def test_construir_input_df_esquema_y_ratio_endeudamiento() -> None:
    df = construir_input_df(
        age=30,
        income=50000,
        emp_length=5,
        loan_amount=10000,
        loan_int_rate=11.0,
        loan_intent="EDUCATION",
    )
    assert list(df.columns) == FEATURE_COLUMNS
    assert df["loan_percent_income"].iloc[0] == pytest.approx(0.2)

    df_cero = construir_input_df(30, 0, 5, 10000, 11.0, "PERSONAL")
    assert df_cero["loan_percent_income"].iloc[0] == 0.0


def test_formatear_df_vista_traduce_columnas_y_motivo() -> None:
    df = construir_input_df(35, 65000, 8, 12000, 9.5, "HOMEIMPROVEMENT")
    df_vista = formatear_df_vista(df)
    assert "Motivo del Préstamo" in df_vista.columns
    assert df_vista["Motivo del Préstamo"].iloc[0] == "Mejoras del Hogar"


@pytest.mark.parametrize(
    ("age", "income", "emp_length", "loan_amount"),
    [
        (17, 50000, 1, 5000),
        (20, 50000, 10, 5000),
        (30, 50000, -1, 5000),
        (30, 0, 5, 5000),
        (30, 50000, 5, 0),
    ],
)
def test_validar_perfil_crediticio_rechaza_datos_invalidos(
    age: int,
    income: float,
    emp_length: int,
    loan_amount: float,
) -> None:
    df = construir_input_df(age, income, emp_length, loan_amount, 10.0, "PERSONAL")
    with pytest.raises(ValueError):
        validar_perfil_crediticio(df)


def test_detectar_alertas_ood_normal_y_extremo() -> None:
    df_normal = construir_input_df(32, 55000, 6, 10000, 11.5, "PERSONAL")
    validar_perfil_crediticio(df_normal)
    assert detectar_alertas_ood(df_normal) == []

    df_extremo = construir_input_df(55, 250000, 25, 40000, 22.5, "VENTURE")
    alertas = detectar_alertas_ood(df_extremo)
    assert len(alertas) == 4
    assert "Ingreso excepcionalmente alto" in alertas
    assert "Tasa de interés extrema" in alertas


def test_calcular_valor_esperado() -> None:
    # Sin mora: ganancia = 10% de 10.000 = 1.000
    assert calcular_valor_esperado(10000.0, 10.0, 0.0) == pytest.approx(1000.0)
    # Con mora total: pérdida = -10.000
    assert calcular_valor_esperado(10000.0, 10.0, 1.0) == pytest.approx(-10000.0)
    # Escenario intermedio: 0.9 * 1000 - 0.1 * 10000 = -100
    assert calcular_valor_esperado(10000.0, 10.0, 0.1) == pytest.approx(-100.0)


def test_generar_reporte_narrativo_niveles_de_riesgo() -> None:
    df_bajo = construir_input_df(35, 80000, 7, 10000, 9.0, "EDUCATION")
    texto_bajo = generar_reporte_narrativo(df_bajo, probability=0.12, valor_esperado=500.0)
    assert "**Bajo**" in texto_bajo
    assert "alta estabilidad laboral" in texto_bajo

    df_alto = construir_input_df(25, 30000, 1, 15000, 18.5, "DEBTCONSOLIDATION")
    texto_alto = generar_reporte_narrativo(df_alto, probability=0.72, valor_esperado=-9000.0)
    assert "**Alto**" in texto_alto
    assert "alto nivel de endeudamiento" in texto_alto


def test_construir_registro_auditoria_esquema_bigquery() -> None:
    df = construir_input_df(40, 72000, 10, 15000, 12.0, "MEDICAL")
    fecha_fija = datetime(2026, 11, 24, 18, 30, 0, tzinfo=UTC)
    registro = construir_registro_auditoria(df, 0.18, "Aprobado", fecha_evaluacion=fecha_fija)

    assert registro["fecha_evaluacion"] == fecha_fija
    assert registro["edad"] == 40
    assert registro["motivo"] == "MEDICAL"
    assert registro["decision_final"] == "Aprobado"
    assert registro["probabilidad_default"] == pytest.approx(0.18)

    registro_default = construir_registro_auditoria(df, 0.18, "Aprobado")
    fecha_generada = registro_default["fecha_evaluacion"]
    assert isinstance(fecha_generada, datetime)
    assert fecha_generada.tzinfo == UTC


def test_modelo_pkl_inferencia_y_shap_smoke() -> None:
    ruta_modelo = Path("smartcredit_model_landa.pkl")
    assert ruta_modelo.exists(), "Falta el artefacto smartcredit_model_landa.pkl en la raíz."

    model = joblib.load(ruta_modelo)
    df_muestra = construir_input_df(30, 50000, 5, 10000, 11.0, "EDUCATION")

    pred = model.predict(df_muestra)
    proba = float(model.predict_proba(df_muestra)[0][1])

    assert int(pred[0]) in (0, 1)
    assert 0.0 <= proba <= 1.0

    preprocessor = model.named_steps["preprocessor"]
    xgb_model = model.named_steps["classifier"]
    input_processed = extraer_matriz_densa(preprocessor.transform(df_muestra))
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer(input_processed)

    assert shap_values.values.shape[0] == 1
    assert shap_values.values.shape[1] == len(preprocessor.get_feature_names_out())
