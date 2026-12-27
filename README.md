# 🏦 Smart-Credit-ML: Predictive Credit Risk Scoring

[![CI Quality](https://github.com/jlandaa/Smart-Credit-ML/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jlandaa/Smart-Credit-ML/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jlandaa/Smart-Credit-ML?color=blue&label=Release)](https://github.com/jlandaa/Smart-Credit-ML/releases/latest)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://jml-smartcredit-ml.streamlit.app/)

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-179331?style=for-the-badge&logo=xgboost&logoColor=white)](https://xgboost.ai/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Google BigQuery](https://img.shields.io/badge/Google_BigQuery-669DF6?style=for-the-badge&logo=google-cloud&logoColor=white)](https://cloud.google.com/bigquery)
[![Looker Studio](https://img.shields.io/badge/Looker_Studio-4285F4?style=for-the-badge&logo=looker&logoColor=white)](https://lookerstudio.google.com/)
[![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![Ruff](https://img.shields.io/badge/Ruff-261230?style=for-the-badge&logo=ruff&logoColor=D7FF64)](https://docs.astral.sh/ruff/)

## 📌 Descripción del Proyecto

**Smart-Credit-ML** es una solución *End-to-End* de Scoring de Riesgo Crediticio que transforma probabilidades estadísticas en decisiones de negocio auditables. Además de predecir la probabilidad de incumplimiento (*Default*) con un pipeline **XGBoost**, calcula el retorno financiero esperado en USD, incorpora alertas *Out-of-Distribution* (OOD), explica cada decisión a nivel variable con **SHAP** y genera un resumen ejecutivo determinista (NLG).

Las evaluaciones productivas se persisten con timestamps UTC en **Google BigQuery** para alimentar un tablero gerencial en **Looker Studio**, manteniendo un **Modo Simulación** para pruebas sin alterar las métricas de negocio.

🔗 **[Acceder a la Aplicación Web (Streamlit)](https://jml-smartcredit-ml.streamlit.app/)** • 📊 **[Ver Dashboard en Looker Studio](https://lookerstudio.google.com/reporting/c48718c7-f0a5-4672-82bf-bdd38e346c76/page/BenrF)**

## 🧠 Arquitectura del Sistema

```mermaid
flowchart TB
    subgraph UI ["1. Interfaz y Validación (Streamlit)"]
        direction LR
        INPUT["Perfil Solicitante<br/>app.py"] --> VAL["Validación Dura<br/>credit_engine.py"] --> OOD["Alertas OOD (p99)<br/>Revisión manual"]
    end

    subgraph ML ["2. Inferencia y Explicabilidad (ML / XAI)"]
        direction LR
        PIPE["Pipeline .pkl<br/>Imputer + Scaler + OHE<br/>XGBoost (spw=4)"] --> OUT["Prob. Mora +<br/>Valor Esperado (USD)"]
        PIPE --> XAI["SHAP Waterfall +<br/>NLG Determinista"]
    end

    subgraph CLOUD ["3. Persistencia y BI (GCP)"]
        direction TB
        MODE(["¿Modo Simulación?"])
        MODE -.->|"Sí (Test)"| SKIP["Sin escritura<br/>en Cloud"]
        MODE -->|"No (Prod)"| BQ[("BigQuery<br/>Auditoría")] --> LOOKER(["Looker Studio"])
    end

    UI -->|"Perfil validado"| ML
    ML -->|"Score + Registro UTC"| CLOUD

    classDef uiStyle fill:#dbeafe,stroke:#1f6feb,stroke-width:2px,color:#111827
    classDef mlStyle fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#111827
    classDef xaiStyle fill:#ede9fe,stroke:#7c3aed,stroke-width:2px,color:#111827
    classDef gateStyle fill:#fef3c7,stroke:#d97706,stroke-width:2px,color:#111827
    classDef cloudStyle fill:#ffedd5,stroke:#ea580c,stroke-width:2px,color:#111827
    classDef skipStyle fill:#f1f5f9,stroke:#64748b,stroke-width:2px,color:#111827

    class INPUT,VAL,OOD uiStyle
    class PIPE,OUT mlStyle
    class XAI xaiStyle
    class MODE gateStyle
    class BQ,LOOKER cloudStyle
    class SKIP skipStyle

```

1. **Capa de Validación y Monitoreo (`credit_engine.py`):** Reglas de negocio duras (`validar_perfil_crediticio`) y alertas OOD por umbrales fijos del percentil 99 histórico (`detectar_alertas_ood`) antes de ejecutar la inferencia.
2. **Pipeline de Preprocesamiento (`smartcredit_ml.py`):** `ColumnTransformer` + `Pipeline` de Scikit-Learn con `SimpleImputer(strategy="median")`, `StandardScaler` y `OneHotEncoder(handle_unknown="ignore")`, preservando valores nulos en el filtro de outliers para que el imputador actúe de forma consistente.
3. **Motor Predictivo (`XGBoost`):** Clasificador entrenado con `scale_pos_weight=4` (**ROC-AUC: `0.9099`** y **77% de *recall* en *Default*** sobre validación *hold-out* 80/20 estratificada de 6.515 casos) y dependencias pineadas (`xgboost==3.2.0`, `scikit-learn==1.6.1`, `joblib==1.5.3`) para garantizar reproducibilidad en inferencia.
4. **Explicabilidad y Valor Esperado (XAI & NLG):** Gráficos de cascada con `shap.TreeExplainer` cacheado, cálculo de impacto financiero esperado en USD y motor determinista de lenguaje natural.
5. **Interfaz, Seguridad y Persistencia (`app.py` + BigQuery):** App en Streamlit con degradación segura sin credenciales locales, persistencia en **Google BigQuery** (timestamps UTC) hacia **Looker Studio**, y panel Admin protegido con `hmac.compare_digest`, límite de lectura (`LIMIT 1000`), tope FinOps de **100 MB** (`maximumBytesBilled`) y confirmación explícita antes de vaciar la tabla.

## 🎯 Decisiones Técnicas y Trade-offs

* **Pipeline anti-leakage serializado:** Encapsular todo el preprocesamiento dentro de `smartcredit_model_landa.pkl` elimina el desfasaje entrenamiento/inferencia (*training-serving skew*) y evita *data leakage* en la imputación y el escalado.
* **`scale_pos_weight=4` y Valor Esperado conservador:** Ponderar la clase minoritaria prioriza la detección de casos de mora (*recall*). Al consumir la probabilidad directa del modelo sin calibración posterior, el **Retorno Esperado en USD** funciona intencionalmente como una estimación conservadora ajustada por riesgo.
* **NLG determinista + SHAP cacheado frente a un LLM externo:** Generar el resumen ejecutivo mediante reglas explícitas junto con `TreeExplainer` cacheado (`@st.cache_resource`) asegura **latencia mínima, costo cero por consulta y auditabilidad 100% determinista**, sin riesgo de alucinaciones en reportes crediticios.
* **Monitoreo OOD preventivo y control FinOps:** Se implementaron umbrales fijos del percentil 99 histórico (`UMBRALES_OOD`) como primera barrera en tiempo real ante perfiles atípicos, combinados con `Modo Simulación` por defecto y tope de **100 MB** por consulta en el panel de BigQuery.

## ✨ Características Destacadas

* **Alertas OOD (Percentil 99 histórico):** Detecta ingresos, montos, tasas o antigüedades laborales atípicas y sugiere revisión manual cuando el perfil cae fuera de la distribución base.
* **Explainable AI (SHAP Waterfall):** Desglosa matemáticamente cuánto empujó cada variable hacia la aprobación o el rechazo.
* **Asistente Narrativo (NLG) + Valor Esperado:** Traduce el resultado a un resumen ejecutivo con fortaleza principal, factor de alerta y retorno esperado en USD.
* **Cloud Pipeline & Modo Simulación:** Persistencia en **Google BigQuery** con degradación segura si no existe `.streamlit/secrets.toml` y *toggle* de simulación para no contaminar Looker Studio.
* **Arquitectura Desacoplada & CI/CD:** Lógica pura en `credit_engine.py` cubierta por **12 casos automatizados en Pytest** y linting/formato en **Ruff** mediante GitHub Actions (`ci.yml`).

## 📂 Estructura del Repositorio

```text
📦 Smart-Credit-ML
 ┣ 📂 .github
 ┃ ┣ 📂 workflows
 ┃ ┃ ┗ 📜 ci.yml                   # Pipeline de CI (Ruff check/format + Pytest en Python 3.12)
 ┃ ┗ 📜 dependabot.yml             # Actualización mensual agrupada de GitHub Actions
 ┣ 📂 tests
 ┃ ┗ 📜 test_smartcredit.py        # 12 casos de prueba (unitarios + smoke test .pkl y SHAP)
 ┣ 📜 app.py                       # Interfaz Streamlit, caché, panel Admin FinOps y BigQuery
 ┣ 📜 credit_engine.py             # Lógica de negocio pura (validación, OOD, EV, NLG, auditoría UTC)
 ┣ 📜 smartcredit_ml.py            # Script reproducible de entrenamiento del pipeline XGBoost
 ┣ 📜 smartcredit_model_landa.pkl  # Artefacto del pipeline entrenado
 ┣ 📜 credit_risk_dataset.csv      # Dataset histórico de riesgo crediticio
 ┣ 📜 pyproject.toml               # Configuración de Ruff y Pytest
 ┣ 📜 requirements.txt             # Dependencias mínimas con versiones ML pineadas
 ┣ 📜 .gitignore                   # Exclusión de cachés, secretos y archivos locales
 ┣ 📜 LICENSE                      # Licencia MIT
 ┗ 📜 README.md                    # Documentación técnica
```

## 🚀 Despliegue y Ejecución

### Opción A: Entorno de Producción (Cloud)

La aplicación está desplegada en Streamlit Community Cloud. Las evaluaciones con **Modo Simulación desactivado** persisten automáticamente en Google BigQuery y se reflejan en Looker Studio.

👉 **[Acceder a la Aplicación Web (Streamlit)](https://jml-smartcredit-ml.streamlit.app/)**

### Opción B: Ejecución Local (Desarrollo)

1. **Clonar el repositorio e ingresar a la carpeta:**

```bash
git clone https://github.com/jlandaa/Smart-Credit-ML.git
cd Smart-Credit-ML
```

2. **Instalar las dependencias (Python 3.12):**

```bash
pip install -r requirements.txt
```

3. **Ejecutar la interfaz:**

```bash
streamlit run app.py
```

> **Nota:** Para habilitar la persistencia en Google BigQuery en local, configurá `.streamlit/secrets.toml`. Sin credenciales configuradas, la app inicia normalmente y permite operar por completo en **Modo Simulación**.

## 🧪 Calidad de Código y Testing

El workflow `.github/workflows/ci.yml` valida en cada *push* y *pull request* sobre `main` la calidad de código con **Ruff** y ejecuta **12 casos automatizados en Pytest** (8 funciones de prueba —incluidos 5 escenarios parametrizados de validación— más *smoke test* real de inferencia sobre `smartcredit_model_landa.pkl` y `SHAP`):

```bash
ruff check .
ruff format --check .
pytest -v
```

---

👨‍💻 **Juan Manuel Landa** — *Computer Engineer | Data & Analytics Engineer (BI & AI)*  
🔗 [LinkedIn](https://www.linkedin.com/in/juan-manuel-landa/) • 🌐 [Portfolio](https://juan-manuel-landa.netlify.app/) • ✉️ [Contacto](mailto:juanmanuel93@duck.com)
