## Main module to orchestrate
import logging
from src.etl.extract import extract_data
from src.etl.transform import transform_data
from src.etl.load import load_data

logging.basicConfig(
  level=logging.INFO,
  format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
  handlers=[
    logging.StreamHandler(),
    logging.FileHandler('logs/etl.log', mode='a')
  ],
  force=True
)

def main():
  ## Extract data
  filepath = 'data/raw/'
  filename = 'heart_disease_dataset.csv'
  df_raw = extract_data(filepath, filename)

  ## Transform data
  transformed_df = transform_data(df_raw)

  ## Load data
  filepath = 'data/processed/'
  filename = 'cleaned_dataset.csv'
  load_data(transformed_df, filepath, filename)

if __name__ == '__main__':
  main()
