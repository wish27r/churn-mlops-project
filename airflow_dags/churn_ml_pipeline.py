from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime
import subprocess

default_args = {
    'owner': 'sachi',
    'start_date': datetime(2026, 3, 13),
    'retries': 1
}

dag = DAG(
    'churn_ml_pipeline',
    default_args=default_args,
    schedule_interval=None,  # Run manually
    catchup=False
)

def run_data_ingestion():
    subprocess.run(["python", "src/data_ingestion.py"], check=True)

def run_preprocessing():
    subprocess.run(["python", "src/preprocessing.py"], check=True)

def run_training():
    subprocess.run(["python", "src/train.py"], check=True)

def run_evaluation():
    subprocess.run(["python", "src/evaluate.py"], check=True)

def register_model():
    # Optional: log to MLflow or copy model to models/production
    subprocess.run(["python", "src/train.py"], check=True)

# Define tasks
task_data_ingestion = PythonOperator(task_id="data_ingestion", python_callable=run_data_ingestion, dag=dag)
task_preprocessing = PythonOperator(task_id="preprocessing", python_callable=run_preprocessing, dag=dag)
task_training = PythonOperator(task_id="training", python_callable=run_training, dag=dag)
task_evaluation = PythonOperator(task_id="evaluation", python_callable=run_evaluation, dag=dag)
task_register = PythonOperator(task_id="model_registration", python_callable=register_model, dag=dag)

# Set dependencies
task_data_ingestion >> task_preprocessing >> task_training >> task_evaluation >> task_register