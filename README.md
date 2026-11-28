# 🏦 Smart-Credit-ML: Predictive Credit Risk Scoring

[![CI Quality](https://github.com/jlandaa/Smart-Credit-ML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jlandaa/Smart-Credit-ML/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jml-smartcredit-ml.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-179331?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.ai/)
[![Google BigQuery](https://img.shields.io/badge/Google_BigQuery-669DF6?style=for-the-badge&logo=google-cloud&logoColor=white)](https://cloud.google.com/bigquery)
[![Looker Studio](https://img.shields.io/badge/Looker_Studio-4285F4?style=for-the-badge&logo=looker&logoColor=white)](https://lookerstudio.google.com/)

## 📌 Descripción del Proyecto

Smart-Credit-ML es una solución integral de Scoring de Riesgo Crediticio que transforma probabilidades estadísticas en decisiones de negocio claras. A diferencia de un modelo predictivo tradicional, esta plataforma automatiza el proceso de evaluación incorporando capas de explicabilidad algorítmica (XAI), monitoreo preventivo de datos (MLOps) y generación de lenguaje natural (NLG).

El sistema no solo predice la probabilidad de incumplimiento de pago (*Default*) basándose en el perfil financiero y demográfico del solicitante, sino que calcula el impacto financiero esperado en dólares y traduce la salida del modelo en un resumen ejecutivo legible.

Este proyecto demuestra un ciclo de vida de datos *End-to-End*: desde el entrenamiento y serialización del pipeline (`XGBoost`), pasando por la detección de *Data Drift*, el desacoplamiento de la lógica de negocio con pruebas automatizadas en CI y la persistencia en **Google BigQuery**, hasta el despliegue de una aplicación web interactiva conectada a **Looker Studio**.

## ✨ Características Destacadas

* **MLOps (Data Drift Detection):** Incorpora un sistema de monitoreo *Out-of-Distribution* (OOD). Si un solicitante presenta valores que superan el percentil 99 de la distribución histórica, la app dispara una alerta de riesgo por operar fuera del rango habitual del modelo.
* **Explainable AI (XAI) con SHAP:** Desglosa cada predicción mediante gráficos de cascada (*Waterfall plots*) con `TreeExplainer` cacheado, mostrando exactamente cuánto sumó o restó cada variable a la probabilidad final.
* **Asistente Narrativo (NLG Determinista):** Traduce los resultados técnicos a lenguaje de negocio mediante un resumen ejecutivo que identifica la principal fortaleza y precaución del solicitante.
* **Análisis de Valor Esperado:** Calcula el retorno estadístico esperado en USD cruzando la probabilidad de mora con la tasa de interés y el monto del préstamo.
* **Cloud Data Pipeline & Modo Simulación:** Persistencia automática de evaluaciones en **Google BigQuery** con degradación segura si no hay credenciales configuradas, más un **Modo Simulación** para realizar pruebas sin alterar las métricas de Looker Studio.
* **Arquitectura Desacoplada & CI/CD:** Lógica pura de validación, cálculo financiero y NLG aislada en `credit_engine.py`, validada automáticamente en **GitHub Actions** con `Ruff` y `Pytest` (incluyendo *smoke tests* de inferencia sobre el modelo `.pkl` y SHAP).

## 🛠️ Stack Tecnológico

* **Machine Learning & XAI:** Python 3.12+, XGBoost, Scikit-learn, **SHAP**.
* **Data Engineering:** **Google BigQuery** (`pandas-gbq`), Pandas, NumPy.
* **Visualización & BI:** **Looker Studio**, Matplotlib, Streamlit.
* **Calidad & CI/CD:** GitHub Actions, **Ruff** (linter & formatter), **Pytest**.
* **Despliegue:** Streamlit Community Cloud.

## 📊 Dashboard Gerencial

Las predicciones realizadas en modo productivo se centralizan en un tablero de control para el monitoreo de KPIs de riesgo:

👉 **[Ver Dashboard en Looker Studio](https://lookerstudio.google.com/reporting/c48718c7-f0a5-4672-82bf-bdd38e346c76/page/BenrF)**

## 🧠 Arquitectura del Sistema

El núcleo de la aplicación está estructurado como un **Pipeline *End-to-End*** con separación clara de responsabilidades:

1. **Capa de Validación y Monitoreo (`credit_engine.py`):** Reglas de negocio duras (`validar_perfil_crediticio`) y detección de anomalías estadísticas (*Data Drift / OOD*) antes de ejecutar la inferencia.
2. **Pipeline de Preprocesamiento (`smartcredit_ml.py`):** Construido con Scikit-learn para evitar *Data Leakage* en producción. Incluye imputación (`SimpleImputer`), escalado numérico (`StandardScaler`) y codificación categórica (`OneHotEncoder`).
3. **Motor Predictivo (`XGBoost`):** Clasificador optimizado con `scale_pos_weight` para priorizar la detección de riesgo en un dataset desbalanceado.
4. **Capa de Explicabilidad (XAI & NLG):**
   * **Auditoría Matemática:** Integración con **SHAP** (`TreeExplainer`) para medir el aporte individual de cada variable.
   * **Traducción a Negocio:** Motor determinista de **NLG** que redacta el resumen ejecutivo con el impacto financiero esperado.
5. **Capa de Interfaz y Persistencia (`app.py` + BigQuery):** Interfaz interactiva en Streamlit con conexión vía *Service Account* a **Google BigQuery**, alimentando el tablero en Looker Studio.

## 📂 Estructura del Repositorio

```text
📦 Smart-Credit-ML
 ┣ 📂 .github/workflows
 ┃ ┗ 📜 ci.yml                     # Pipeline de CI (Ruff check/format + Pytest)
 ┣ 📂 tests
 ┃ ┗ 📜 test_smartcredit.py        # Tests unitarios y smoke tests de inferencia + SHAP
 ┣ 📜 app.py                       # Interfaz Streamlit, caché de recursos y conexión BigQuery
 ┣ 📜 credit_engine.py             # Lógica de negocio desacoplada (validación, OOD, EV, NLG)
 ┣ 📜 smartcredit_ml.py            # Script reproducible de entrenamiento del pipeline XGBoost
 ┣ 📜 smartcredit_model_landa.pkl  # Artefacto del pipeline entrenado
 ┣ 📜 credit_risk_dataset.csv      # Dataset histórico de riesgo crediticio
 ┣ 📜 check_db.py                  # Utilidad parametrizada para inspección de base local
 ┣ 📜 pyproject.toml               # Configuración de Ruff y Pytest
 ┣ 📜 requirements.txt             # Dependencias del proyecto
 ┣ 📜 LICENSE                      # Licencia MIT
 ┗ 📜 README.md                    # Documentación técnica
```

## 🚀 Despliegue y Ejecución

### Opción A: Entorno de Producción (Cloud)

La aplicación está desplegada y accesible públicamente. Las evaluaciones fuera del *Modo Simulación* persisten automáticamente en Google BigQuery para su auditoría en Looker Studio.

👉 **[Acceder a la Aplicación Web (Streamlit)](https://jml-smartcredit-ml.streamlit.app/)**

### Opción B: Ejecución Local (Desarrollo)

1. **Clonar el repositorio e ingresar a la carpeta:**

```bash
git clone [https://github.com/jlandaa/Smart-Credit-ML](https://github.com/jlandaa/Smart-Credit-ML)
cd Smart-Credit-ML
```

2. **Instalar las dependencias:**

```bash
pip install -r requirements.txt
```

3. **Ejecutar la interfaz:**

```bash
streamlit run app.py
```

> **Nota:** Para habilitar la persistencia en Google BigQuery de forma local, configurá tus credenciales en `.streamlit/secrets.toml`. Si el archivo no está presente, la aplicación inicia igualmente sin errores y permite operar por completo en **Modo Simulación**.

## 🧪 Calidad de Código y Testing

El repositorio ejecuta validaciones automáticas en cada *push* y *pull request* a `main` mediante GitHub Actions (`ci.yml`). Para correr la misma suite en local:

```bash
ruff check .
ruff format --check .
pytest -v
```

---

👨‍💻 **Juan Manuel Landa** — *Computer Engineer | Data Analyst & BI Consultant*  
🔗 [LinkedIn](https://ar.linkedin.com/in/juan-manuel-landa/en) • 🌐 [Portfolio](https://juan-manuel-landa.netlify.app/) • ✉️ [Contacto](mailto:jmlanda93@gmail.com)
