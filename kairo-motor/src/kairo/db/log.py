import logging
from datetime import datetime
from kairo.config import DATA_DIR

LOG_FILE = DATA_DIR / "LOG.txt"

class TxtFormatter(logging.Formatter):
    def format(self,record):
        hora = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S")
        extra = getattr(record, "extra_data", "-")
        salida = getattr(record, "output", "-")
        return f'"{record.filename}" : "{record.getMessage()} - {extra} - {salida} - {hora}"'

def get_logger() -> logging.Logger:
    logger = logging.getLogger("app")
    if not logger.handlers:
        logger.setLevel(logging.DEBUG)
        handler = logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8")
        handler.setFormatter(TxtFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger