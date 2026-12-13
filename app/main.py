import uuid

from fastapi import FastAPI, HTTPException, Response, status

from app.schemas import ClienteRequest, HealthResponse, PrediccionResponse
from src.inference.predictor import MODEL_VERSION, cargar_modelo, predecir

app = FastAPI(
    title="Customer Churn API",
    description="Servicio de inferencia para predicción de abandono de clientes.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health(response: Response):
    try:
        cargar_modelo()
        modelo_cargado = True
    except FileNotFoundError:
        modelo_cargado = False
        # 503 y no 200: el proceso responde, pero sin modelo no puede predecir.
        # Con 200 el healthcheck de Docker marcaría sano un servicio incapaz
        # de servir su única función.
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="ok" if modelo_cargado else "unavailable",
        model_loaded=modelo_cargado,
        model_version=MODEL_VERSION,
    )


@app.post("/predict", response_model=PrediccionResponse)
def predict(cliente: ClienteRequest):
    try:
        resultado = predecir(cliente.model_dump())
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    return PrediccionResponse(**resultado, request_id=str(uuid.uuid4()))