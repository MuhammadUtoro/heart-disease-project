## Module for extracting data
from pathlib import Path
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_data(filepath, filename):
  file = Path(filepath, filename)
  try:
    logger.info(f'Starting extraction: {file}')
    df = pd.read_csv(file)
    logger.info(
      f"Extraction successful!, "
      f"Rows: {df.shape[0]}, Columns: {df.shape[1]}"
    )
    return df
  except FileNotFoundError:
    logger.error(f'File not found: {file}')
    raise
  except PermissionError:
    logger.error(f'Permission denied!')
    raise