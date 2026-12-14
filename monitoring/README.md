# Análisis de data drift

Comparación entre el dataset histórico con el que se entrenó el modelo (7.043
registros, referencia) y el lote que simula un período posterior de producción
(2.500 registros). Generado con `python -m src.monitoring.drift`; el reporte
completo está en `data_drift.html`.

## Método

Evidently compara la distribución de cada variable entre ambos conjuntos. Con más
de mil filas usa distancia de Wasserstein normalizada para las numéricas y distancia
de Jensen-Shannon para las categóricas, con umbral 0,1 por columna. El dataset se
marca con drift cuando más de la mitad de las columnas lo tienen.

`customerID` queda fuera del análisis: es un identificador, siempre da drift por
construcción y no significa nada. `Churn` tampoco entra, porque el lote de
producción no trae etiquetas.

## Resultado

**Drift detectado en 11 de 19 columnas (57,9%).**

Las tres variables numéricas se movieron:

| Variable | Histórico | Producción | Distancia |
|---|---|---|---|
| `MonthlyCharges` | 68,2 | 80,3 | 0,486 |
| `tenure` | 35,2 meses | 26,2 meses | 0,477 |
| `TotalCharges` | 2.312 | 2.044 | 0,170 |

Y ocho categóricas, todas por el mismo motivo de fondo:

| Variable | Cambio principal |
|---|---|
| `InternetService` | Fibra óptica 44,9% → 58,6%; sin internet 22,0% → 11,4% |
| `Contract` | Mes a mes 54,1% → 66,5%; dos años 24,4% → 13,5% |
| `TechSupport` | Sin soporte 47,0% → 59,9% |
| `OnlineSecurity` | Sin seguridad 45,5% → 59,9% |
| `StreamingTV`, `StreamingMovies`, `DeviceProtection`, `OnlineBackup` | Arrastran la caída de "No internet service" |

No tienen drift las variables demográficas y de telefonía: `gender` (0,004),
`SeniorCitizen`, `PhoneService`, `MultipleLines`, `Partner` y `Dependents`. La
población no cambió de perfil demográfico.

## Interpretación

El patrón es uno solo, no ocho cambios independientes: la categoría "No internet
service" cae del 22,0% al 11,4% simultáneamente en seis columnas, porque esas
columnas describen servicios que solo existen si el cliente tiene internet. Más
clientes con internet, y sobre todo con fibra.

Eso no parece ruido estadístico ni un error de carga. Parece un cambio comercial:
la cartera se corrió hacia clientes nuevos, con fibra y contrato mensual, que pagan
más por mes y llevan menos tiempo en la empresa.

Lo relevante para el modelo es dónde queda esa cartera. El perfil "mes a mes +
fibra + sin soporte técnico" fugaba al **60,8%** en el histórico, contra una tasa
base del 26,4%. Ese perfil pasó de ser el **14,5%** de la cartera al **25,4%**.

## Impacto esperado sobre el modelo

El esquema no cambió: mismas columnas, mismas categorías, ningún valor nuevo. El
modelo sigue pudiendo predecir sobre estos datos sin fallar.

El riesgo no es que el servicio se rompa, es que **el punto de operación deje de
ser el que calibramos**. Las bandas de riesgo se fijaron sobre el conjunto de test,
donde la banda alta concentraba el 27% de la cartera. Con la población corrida hacia
el perfil de mayor riesgo, esa banda va a capturar una proporción bastante mayor, y
el supuesto de capacidad del equipo de retención —que era el criterio para elegir
los cortes— deja de valer.

No podemos medir degradación de performance: el lote de producción no trae la
variable objetivo, así que no hay con qué comparar las predicciones.

## Acción propuesta

Detectar drift no implica reentrenar. Lo que corresponde, en orden:

1. **Medir antes que actuar.** Cuando lleguen las etiquetas de este período,
   calcular recall y precision reales sobre él. Hasta entonces, cualquier conclusión
   sobre la calidad del modelo es una suposición.
2. **Revisar los cortes de riesgo antes que el modelo.** Si el problema es el volumen
   de alertas, se recalibran los umbrales, que es un cambio de configuración y no un
   reentrenamiento.
3. **Preguntarle al negocio.** Un cambio así de coherente suele tener una causa
   conocida: una campaña de fibra, una promoción de contratos mensuales. Si fue
   intencional y vino para quedarse, el histórico subrepresenta al segmento que
   ahora domina, y ahí sí conviene reentrenar incluyendo datos nuevos.
4. **Monitorear el drift de predicciones**, pasando el lote por la API y comparando
   la distribución de probabilidades contra la del test.

## Limitaciones

El lote es sintético y corresponde a un único período: no hay serie temporal que
permita distinguir una tendencia de una estacionalidad. Tampoco hay etiquetas, que
es la limitación más importante de este análisis.