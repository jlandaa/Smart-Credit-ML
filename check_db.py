import pandas as pd
from sqlalchemy import create_engine


def verificar_base_datos(db_url: str = "sqlite:///historial_evaluaciones.db") -> None:
    print("🔍 Iniciando validación de la base de datos...\n")
    engine = create_engine(db_url)

    try:
        df_historial = pd.read_sql_table("historial_predicciones", con=engine)

        print("✅ CONEXIÓN EXITOSA Y TABLA ENCONTRADA")
        print("-" * 40)
        print(f"Total de evaluaciones registradas: {len(df_historial)}")
        print("-" * 40)

        print("\n📊 ÚLTIMOS 3 REGISTROS GUARDADOS:")
        print(df_historial.tail(3).to_string(index=False))

        print("\n🛠️ ESTRUCTURA DE COLUMNAS (Ideal para mapear en LookML):")
        for col, dtype in df_historial.dtypes.items():
            print(f"- {col}: {dtype}")

    except ValueError:
        print("⚠️ AVISO: La tabla 'historial_predicciones' no existe.")
        print("👉 Realiza una evaluación exitosa en Streamlit y vuelve a ejecutar este script.")
    except Exception as exc:
        print(f"❌ Ocurrió un error inesperado: {exc}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    verificar_base_datos()
