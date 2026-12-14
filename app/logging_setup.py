import json
import logging
import os
import sys
from datetime import datetime, timezone


class FormatoJson(logging.Formatter):
    """Cada línea de log es un objeto JSON, para poder filtrarla con herramientas."""

    def format(self, record: logging.LogRecord) -> str:
        datos = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "evento": record.getMessage(),
        }
        datos.update(getattr(record, "contexto", {}) or {})
        if record.exc_info:
            datos["error"] = self.formatException(record.exc_info)
        return json.dumps(datos, ensure_ascii=False)


def configurar_logging() -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(FormatoJson())

    raiz = logging.getLogger()
    raiz.handlers = [handler]
    raiz.setLevel(os.getenv("LOG_LEVEL", "INFO"))

    return logging.getLogger("churn-api")