"""Compara el histórico con el que entrenamos contra el lote de producción."""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parents[2]
REFERENCIA = ROOT / "data" / "raw" / "customer_churn_historical.csv"
ACTUAL = ROOT / "data" / "raw" / "customer_churn_current.csv"
SALIDA = ROOT / "monitoring"

# customerID queda afuera a propósito: es un identificador y siempre da drift,
# porque los identificadores nuevos nunca son los viejos. Churn tampoco entra:
# el lote de producción todavía no tiene etiquetas.
FUERA = ["customerID", "Churn"]


def cargar_datasets():
    referencia = pd.read_csv(REFERENCIA).drop(columns=FUERA, errors="ignore")
    actual = pd.read_csv(ACTUAL).drop(columns=FUERA, errors="ignore")
    comunes = [c for c in referencia.columns if c in actual.columns]
    return referencia[comunes], actual[comunes]


def main():
    referencia, actual = cargar_datasets()
    print(f"Referencia: {referencia.shape[0]} filas | Actual: {actual.shape[0]} filas")

    reporte = Report([DataDriftPreset()], include_tests=True)
    resultado = reporte.run(reference_data=referencia, current_data=actual)

    SALIDA.mkdir(parents=True, exist_ok=True)
    resultado.save_html(str(SALIDA / "data_drift.html"))

    como_json = resultado.json
    if callable(como_json):
        como_json = como_json()
    (SALIDA / "data_drift.json").write_text(como_json, encoding="utf-8")

    print("Reporte guardado en:", SALIDA / "data_drift.html")


if __name__ == "__main__":
    main()