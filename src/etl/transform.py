## Module for transforming the data
# %%
import pandas as pd
import logging
from src.etl.extract import extract_data

logger = logging.getLogger(__name__)

def transform_data(df):
  logger.info("Starting data transformation")

  ## Check if DF is empty
  if df.empty:
    logger.warning('Dataset is empty!')
    raise ValueError('Cannot transform empty dataset')

  ## Remove duplicates
  df = df.drop_duplicates()
  init_rows = len(df)
  duplicates_removed = init_rows - len(df)
  logger.info(f'Duplicates removed: {duplicates_removed}')

  ## Check null-values
  null_values = df.isnull().sum()
  total_missing = null_values.sum()
  if total_missing > 0:
    logger.warning(f'Missing values: {total_missing}')
  else:
    logger.info('No missing values detected')

  ## Standardise column names
  df.columns = df.columns.str.lower().str.replace(' ', '_')

  ## Check duplicate column names
  if df.columns.duplicated().any():
   raise ValueError('Duplicate column names detected!')
  else:
    logger.info('Column names are unique')

  logger.info(
    f'Transformation completed!'
    f'Rows: {df.shape[0]}, Columns: {df.shape[1]}'
  )

  return df
