## module to load the data
import os
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def load_data(df, filepath, filename):
  file = os.path.join(filepath, filename)
  try:
    os.makedirs(filepath, exist_ok=True)
    if df.empty:
      raise ValueError("Cannot load an empty data!")
    df.to_csv(file, index=False)
    logger.info(
      f'Data successfully saved to {file}'
      f'Rows: {df.shape[0]}, Columns: {df.shape[1]}'
    )
    return file
  except OSError:
    logger.exception(f'Failed to load data to {file}')
    raise
