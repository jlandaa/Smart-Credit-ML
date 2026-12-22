import hmac
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import pandas_gbq
import shap
import streamlit as st
from google.cloud import bigquery
from google.oauth2 import service_account

from credit_engine import (
    TRADUCCION_MOTIVOS,
    calcular_valor_esperado,
    construir_input_df,
    construir_registro_auditoria,
    detectar_alertas_ood,
    extraer_matriz_densa,
    formatear_df_vista,
    generar_reporte_narrativo,
    validar_perfil_crediticio,
)

DATASET_ID = "riesgo_crediticio"
TABLE_ID = "historial_predicciones"
FULL_TABLE_ID = f"{DATASET_ID}.{TABLE_ID}"
DATASET_ID = "riesgo_crediticio"
TABLE_ID = "historial_predicciones"
FULL_TABLE_ID = f"{DATASET_ID}.{TABLE_ID}"
ADMIN_HISTORY_LIMIT = 1000
MAX_BQ_BYTES_BILLED = 100 * 1024 * 1024  # 100 MB (control FinOps)

# 1. Configuración de la página (siempre primer comando de Streamlit)
st.set_page_config(
    page_title="Smart-Credit-ML | Scoring de Riesgo",
    page_icon="🏦",
    layout="centered",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 0rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# 2. Carga segura de credenciales de BigQuery (permite modo simulación local sin secretos)
@st.cache_resource
def load_bq_config() -> tuple[service_account.Credentials | None, str | None]:
    try:
        raw_creds = st.secrets["gcp_service_account_json"]
        creds_dict = json.loads(raw_creds) if isinstance(raw_creds, str) else dict(raw_creds)
        credentials = service_account.Credentials.from_service_account_info(creds_dict)
        return credentials, str(creds_dict["project_id"])
    except Exception:
        return None, None


@st.cache_resource
def load_model():
    return joblib.load("smartcredit_model_landa.pkl")


@st.cache_resource
def load_shap_explainer(_xgb_model):
    return shap.TreeExplainer(_xgb_model)


creds, PROJECT_ID = load_bq_config()

try:
    model = load_model()
except Exception as exc:
    st.error(f"Error al cargar el modelo: {exc}")
    st.stop()

# 3. Interfaz de Usuario
st.title("🏦 Smart-Credit-ML")
st.subheader("Sistema Predictivo de Riesgo Crediticio")
st.markdown(
    "Esta aplicación utiliza un modelo **XGBoost** entrenado con datos históricos para evaluar la "
    "probabilidad de incumplimiento de pago (*Default*) de un solicitante."
)
st.divider()

# 4. Entradas de datos en la barra lateral
modo_prueba = st.sidebar.toggle(
    "Modo Simulación",
    value=True,
    help="Si está activo, no se guardarán datos en BigQuery",
)
st.sidebar.header("📊 Datos del Solicitante")


def get_user_inputs() -> pd.DataFrame:
    age = st.sidebar.slider("Edad", 18, 90, 30)
    income = st.sidebar.number_input(
        "Ingreso Anual (USD)",
        min_value=1000,
        max_value=5000000,
        value=50000,
        step=1000,
    )

    max_antiguedad = max(0, age - 16)
    valor_defecto_antiguedad = min(5, max_antiguedad)
    emp_length = st.sidebar.slider(
        "Antigüedad Laboral (años)",
        0,
        max_antiguedad,
        valor_defecto_antiguedad,
    )

    max_prestamo = max(500, int(income * 5))
    valor_defecto_prestamo = min(10000, max_prestamo)
    loan_amount = st.sidebar.number_input(
        "Monto del Préstamo (USD)",
        min_value=500,
        max_value=max_prestamo,
        value=valor_defecto_prestamo,
        step=500,
    )
    loan_int_rate = st.sidebar.slider("Tasa de Interés (%)", 1.0, 25.0, 11.0, step=0.1)

    motivo_espanol = st.sidebar.selectbox("Motivo del Préstamo", list(TRADUCCION_MOTIVOS.keys()))
    loan_intent = TRADUCCION_MOTIVOS[motivo_espanol]

    return construir_input_df(
        age=age,
        income=income,
        emp_length=emp_length,
        loan_amount=loan_amount,
        loan_int_rate=loan_int_rate,
        loan_intent=loan_intent,
    )


input_df = get_user_inputs()

# 5. Visualización del perfil en español
st.write("### Resumen del Perfil")
st.dataframe(formatear_df_vista(input_df), hide_index=True)

# 6. Predicción, MLOps, NLG, BigQuery y SHAP
if st.button("🚀 Evaluar Solicitud"):
    try:
        validar_perfil_crediticio(input_df)
    except ValueError as exc:
        st.error(f"⚠️ Error de validación: {exc}")
        st.stop()

    alertas_ood = detectar_alertas_ood(input_df)
    if alertas_ood:
        st.warning(
            "🛡️ **Alerta de MLOps (Data Drift):** Este perfil tiene características en el 1% "
            f"superior de nuestra base histórica ({', '.join(alertas_ood)}). El modelo está "
            "operando en terreno desconocido y la predicción podría tener un margen de error "
            "mayor. Se recomienda revisión manual."
        )

    prediction = model.predict(input_df)
    probability = float(model.predict_proba(input_df)[0][1])

    st.divider()
    col1, col2, col3 = st.columns(3)

    with col1:
        st.write("### Resultado:")
        if prediction[0] == 0:
            st.success("✅ CRÉDITO APROBADO")
            decision_texto = "Aprobado"
        else:
            st.error("⚠️ RIESGO DE DEFAULT")
            decision_texto = "Rechazado"

    with col2:
        st.write("### Probabilidad de Mora:")
        st.metric(label="Riesgo Estimado", value=f"{probability:.2%}")

    with col3:
        st.write("### Impacto Financiero:")
        valor_esperado = calcular_valor_esperado(
            loan_amount=float(input_df["loan_amnt"].iloc[0]),
            loan_int_rate=float(input_df["loan_int_rate"].iloc[0]),
            probability=probability,
        )
        if valor_esperado >= 0:
            st.metric(
                label="Retorno Esperado (USD)",
                value=f"${valor_esperado:,.2f}",
                delta="Rentable",
            )
        else:
            st.metric(
                label="Retorno Esperado (USD)",
                value=f"-${abs(valor_esperado):,.2f}",
                delta="-Pérdida",
            )

    st.progress(min(max(probability, 0.0), 1.0))

    if probability > 0.5:
        st.warning(
            "El modelo sugiere que el solicitante tiene un perfil de alto riesgo financiero."
        )
    else:
        st.info("El solicitante presenta un perfil compatible con las políticas de aprobación.")

    # Asistente narrativo (NLG)
    st.divider()
    st.write("### 🤖 Asistente Narrativo")
    reporte_texto = generar_reporte_narrativo(input_df, probability, valor_esperado)
    st.info(f"📝 **Resumen Ejecutivo:** {reporte_texto}")

    # Guardado en BigQuery
    nuevo_registro = construir_registro_auditoria(input_df, probability, decision_texto)
    if not modo_prueba:
        if creds is None or PROJECT_ID is None:
            st.sidebar.warning("BigQuery no está configurado en este entorno.")
        else:
            try:
                df_log = pd.DataFrame([nuevo_registro])
                pandas_gbq.to_gbq(
                    df_log,
                    destination_table=FULL_TABLE_ID,
                    project_id=PROJECT_ID,
                    credentials=creds,
                    if_exists="append",
                )
                st.toast("Registro almacenado en BigQuery para análisis en Looker.", icon="☁️")
            except Exception as exc:
                st.sidebar.error(f"Error al guardar en la nube: {exc}")
    else:
        st.info(
            "💡 Modo Simulación activo: El resultado se calculó, pero NO se guardó en la base "
            "de datos para no ensuciar las métricas de Looker."
        )

    # Explicabilidad del modelo (SHAP)
    st.divider()
    with st.expander("🔍 Análisis profundo: ¿Por qué se tomó esta decisión? (SHAP)"):
        st.write(
            "Este gráfico de cascada (Waterfall) desglosa matemáticamente cómo cada dato del "
            "solicitante empujó la decisión hacia la aprobación o el rechazo."
        )

        xgb_model = model.named_steps["classifier"]
        preprocessor = model.named_steps["preprocessor"]
        input_processed = extraer_matriz_densa(preprocessor.transform(input_df))

        feature_names = preprocessor.get_feature_names_out()
        clean_names = [name.split("__")[-1] for name in feature_names]

        explainer = load_shap_explainer(xgb_model)
        shap_values = explainer(input_processed)
        shap_values.feature_names = clean_names

        fig, _ = plt.subplots(figsize=(10, 5))
        shap.plots.waterfall(shap_values[0], max_display=7, show=False)
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "🔵 Valores azules: Disminuyen el riesgo de mora. | "
            "🔴 Valores rojos: Aumentan el riesgo de mora."
        )

# Pie de página profesional
st.sidebar.markdown("---")
st.sidebar.info("Desarrollado por Juan Manuel Landa\nIngeniero en Informática | JML Data & AI")

# Panel de administración
password_admin = st.sidebar.text_input("🔑 Contraseña Admin", type="password")
try:
    admin_secret = str(st.secrets.get("admin_pass", ""))
except Exception:
    admin_secret = ""

if admin_secret and hmac.compare_digest(password_admin, admin_secret):
    st.sidebar.divider()
    st.subheader("☁️ Historial en Google BigQuery")
    if creds is None or PROJECT_ID is None:
        st.warning("Credenciales de BigQuery no disponibles en este entorno.")
    else:
        try:
            query = (
                f"SELECT * FROM `{PROJECT_ID}.{FULL_TABLE_ID}` "
                f"ORDER BY fecha_evaluacion DESC LIMIT {ADMIN_HISTORY_LIMIT}"
            )
            bq_config = {"query": {"maximumBytesBilled": str(MAX_BQ_BYTES_BILLED)}}
            df_historial = pandas_gbq.read_gbq(
                query,
                project_id=PROJECT_ID,
                credentials=creds,
                configuration=bq_config,
            )

            st.write(f"**Registros:** {len(df_historial)} (límite: {ADMIN_HISTORY_LIMIT})")
            st.dataframe(df_historial)

            st.download_button(
                label="Descargar datos en CSV",
                data=df_historial.to_csv(index=False).encode("utf-8"),
                file_name="historial_riesgo_bq.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.warning(f"Aún no hay registros o conectando a BigQuery... Detalle: {exc}")

        st.divider()
        st.write("### ⚠️ Zona de Peligro")
        confirmar_borrado = st.checkbox(
            "Confirmo que deseo eliminar permanentemente el historial de BigQuery."
        )

        if st.button(
            "🗑️ Borrar todos los registros de prueba",
            disabled=not confirmar_borrado,
        ):
            try:
                client = bigquery.Client(credentials=creds, project=PROJECT_ID)
                client.delete_table(FULL_TABLE_ID, not_found_ok=True)
                st.success("✅ Registros eliminados de BigQuery exitosamente (Tabla reiniciada).")
                st.rerun()
            except Exception as exc:
                st.error(f"No se pudo vaciar la tabla: {exc}")
