from datetime import datetime

import pandas as pd

FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "loan_intent",
]

TRADUCCION_MOTIVOS = {
    "Educación": "EDUCATION",
    "Gastos Médicos": "MEDICAL",
    "Emprendimiento (Venture)": "VENTURE",
    "Uso Personal": "PERSONAL",
    "Mejoras del Hogar": "HOMEIMPROVEMENT",
    "Consolidación de Deudas": "DEBTCONSOLIDATION",
}

TRADUCCION_INVERSA = {codigo: etiqueta for etiqueta, codigo in TRADUCCION_MOTIVOS.items()}

COLUMNAS_VISTA = [
    "Edad",
    "Ingreso Anual (USD)",
    "Antigüedad Laboral",
    "Monto del Préstamo",
    "Tasa de Interés (%)",
    "% del Ingreso",
    "Motivo del Préstamo",
]

UMBRALES_OOD = {
    "ingreso": 150000,
    "monto": 25000,
    "tasa": 20.0,
    "antiguedad": 20,
}


def construir_input_df(
    age: int,
    income: float,
    emp_length: int,
    loan_amount: float,
    loan_int_rate: float,
    loan_intent: str,
) -> pd.DataFrame:
    """Construye el DataFrame de entrada con el esquema exacto del entrenamiento."""
    percent_income = loan_amount / income if income > 0 else 0.0
    data = {
        "person_age": age,
        "person_income": income,
        "person_emp_length": emp_length,
        "loan_amnt": loan_amount,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": percent_income,
        "loan_intent": loan_intent,
    }
    return pd.DataFrame([data], columns=FEATURE_COLUMNS)


def formatear_df_vista(input_df: pd.DataFrame) -> pd.DataFrame:
    """Genera una copia legible en español para mostrar el perfil en la UI."""
    df_vista = input_df[FEATURE_COLUMNS].copy()
    df_vista.columns = COLUMNAS_VISTA
    df_vista["Motivo del Préstamo"] = (
        df_vista["Motivo del Préstamo"].map(TRADUCCION_INVERSA).fillna(df_vista["Motivo del Préstamo"])
    )
    return df_vista


def validar_perfil_crediticio(input_df: pd.DataFrame) -> None:
    """Valida reglas duras de consistencia lógica antes de invocar al modelo."""
    edad = int(input_df["person_age"].iloc[0])
    antiguedad = int(input_df["person_emp_length"].iloc[0])
    ingreso = float(input_df["person_income"].iloc[0])
    monto = float(input_df["loan_amnt"].iloc[0])

    if edad < 18:
        raise ValueError(f"La edad mínima para solicitar un crédito es 18 años (recibido: {edad}).")
    if antiguedad < 0:
        raise ValueError("La antigüedad laboral no puede ser negativa.")
    if antiguedad > (edad - 16):
        raise ValueError(
            f"Es imposible tener {antiguedad} años de antigüedad con {edad} años de edad. "
            "Verifica los datos."
        )
    if ingreso <= 0:
        raise ValueError("El ingreso anual debe ser mayor a 0.")
    if monto <= 0:
        raise ValueError("El monto del préstamo debe ser mayor a 0.")


def detectar_alertas_ood(input_df: pd.DataFrame) -> list[str]:
    """Detecta valores fuera del percentil 99 histórico (Data Drift / OOD)."""
    alertas: list[str] = []
    if float(input_df["person_income"].iloc[0]) > UMBRALES_OOD["ingreso"]:
        alertas.append("Ingreso excepcionalmente alto")
    if float(input_df["loan_amnt"].iloc[0]) > UMBRALES_OOD["monto"]:
        alertas.append("Monto de préstamo inusual")
    if float(input_df["loan_int_rate"].iloc[0]) > UMBRALES_OOD["tasa"]:
        alertas.append("Tasa de interés extrema")
    if float(input_df["person_emp_length"].iloc[0]) > UMBRALES_OOD["antiguedad"]:
        alertas.append("Antigüedad laboral atípica")
    return alertas


def calcular_valor_esperado(loan_amount: float, loan_int_rate: float, probability: float) -> float:
    """Calcula el retorno estadístico esperado: P(pago)*interés - P(mora)*capital."""
    ganancia_potencial = loan_amount * (loan_int_rate / 100.0)
    perdida_potencial = loan_amount
    return ((1.0 - probability) * ganancia_potencial) - (probability * perdida_potencial)


def generar_reporte_narrativo(
    input_df: pd.DataFrame,
    probability: float,
    valor_esperado: float,
) -> str:
    """Genera un resumen ejecutivo en lenguaje natural (NLG) del resultado crediticio."""
    riesgo_str = "Bajo" if probability < 0.2 else "Moderado" if probability < 0.5 else "Alto"

    if float(input_df["person_emp_length"].iloc[0]) >= 5:
        fortaleza = "su alta estabilidad laboral"
    elif float(input_df["person_income"].iloc[0]) > 60000:
        fortaleza = "su sólido nivel de ingresos"
    else:
        fortaleza = "el perfil general de los datos ingresados"

    if float(input_df["loan_percent_income"].iloc[0]) > 0.3:
        alerta = "su alto nivel de endeudamiento en relación a su salario"
    elif float(input_df["loan_int_rate"].iloc[0]) > 15:
        alerta = "la alta tasa de interés pactada para esta operación"
    else:
        alerta = "el riesgo estadístico base del segmento"

    return (
        f"El modelo indica un perfil de riesgo **{riesgo_str}** "
        f"(Probabilidad de mora: {probability:.1%}). "
        f"Su principal fortaleza para la evaluación crediticia es {fortaleza}. "
        f"Sin embargo, el factor de mayor precaución detectado es {alerta}, "
        f"lo que resulta en un impacto financiero esperado de **${valor_esperado:,.2f} USD**."
    )


def construir_registro_auditoria(
    input_df: pd.DataFrame,
    probability: float,
    decision_texto: str,
    fecha_evaluacion: datetime | None = None,
) -> dict[str, object]:
    """Armado estructurado del registro de auditoría para BigQuery y Looker."""
    return {
        "fecha_evaluacion": fecha_evaluacion or datetime.now(),
        "edad": int(input_df["person_age"].iloc[0]),
        "ingreso_anual": float(input_df["person_income"].iloc[0]),
        "antiguedad_laboral": int(input_df["person_emp_length"].iloc[0]),
        "monto_prestamo": float(input_df["loan_amnt"].iloc[0]),
        "tasa_interes": float(input_df["loan_int_rate"].iloc[0]),
        "motivo": str(input_df["loan_intent"].iloc[0]),
        "probabilidad_default": float(probability),
        "decision_final": decision_texto,
    }


def extraer_matriz_densa(matriz: object) -> object:
    """Convierte matrices dispersas (scipy.sparse) a arreglo denso para compatibilidad con SHAP."""
    if hasattr(matriz, "toarray"):
        return matriz.toarray()
    return matriz
