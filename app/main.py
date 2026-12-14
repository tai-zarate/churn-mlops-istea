import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status

from app.logging_setup import configurar_logging
from app.schemas import ClienteRequest, HealthResponse, PrediccionResponse
from src.inference.predictor import MODEL_VERSION, cargar_modelo, predecir

logger = configurar_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("servicio iniciado", extra={"contexto": {"model_version": MODEL_VERSION}})
    yield
    logger.info("servicio detenido", extra={"contexto": {}})


app = FastAPI(
    title="Customer Churn API",
    description="Servicio de inferencia para predicción de abandono de clientes.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def registrar_cada_request(request: Request, call_next):
    # El identificador lo genera el middleware, no el endpoint: así también
    # quedan registradas las requests que la validación rechaza antes de llegar
    # al modelo.
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    inicio = time.perf_counter()

    try:
        respuesta = await call_next(request)
    except Exception:
        logger.exception(
            "request con error no controlado",
            extra={"contexto": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "duration_ms": round((time.perf_counter() - inicio) * 1000, 2),
            }},
        )
        raise

    duracion_ms = round((time.perf_counter() - inicio) * 1000, 2)
    respuesta.headers["X-Request-ID"] = request_id
    logger.log(
        logging.WARNING if respuesta.status_code >= 400 else logging.INFO,
        "request",
        extra={"contexto": {
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status": respuesta.status_code,
            "duration_ms": duracion_ms,
            "model_version": MODEL_VERSION,
        }},
    )
    return respuesta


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
def predict(cliente: ClienteRequest, request: Request):
    request_id = getattr(request.state, "request_id", str(uuid.uuid4()))

    try:
        resultado = predecir(cliente.model_dump())
    except FileNotFoundError as error:
        logger.error(
            "modelo no disponible",
            extra={"contexto": {"request_id": request_id, "detalle": str(error)}},
        )
        raise HTTPException(status_code=503, detail=str(error))

    logger.info(
        "inferencia",
        extra={"contexto": {
            "request_id": request_id,
            "prediction": resultado["prediction"],
            "probability": resultado["probability"],
            "risk_level": resultado["risk_level"],
            "model_version": resultado["model_version"],
        }},
    )
    return PrediccionResponse(**resultado, request_id=request_id)