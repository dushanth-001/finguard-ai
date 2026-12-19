import logging
import os

os.makedirs("logs", exist_ok=True)
FMT = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")


def get_logger(name: str) -> logging.Logger:
  logger = logging.getLogger(name)
  if logger.handlers:
    return logger
  logger.setLevel(logging.INFO)
  for h in (logging.StreamHandler(), logging.FileHandler("logs/app.log")):
    h.setFormatter(FMT)
    logger.addHandler(h)
  return logger