from airflow.sdk import dag
from datetime import datetime
from airflow.providers.cncf.kubernetes.operators.job import KubernetesJobOperator

@dag(
    dag_id="kjo_example",
    schedule=None,
    start_date=datetime(2026, 10, 10),
    catchup=False,
    tags=["example"],
    default_args={"retries": 0},
)
def kjo_example():

    kjo_backfill = KubernetesJobOperator(
        task_id="kjo_backfill",
        in_cluster=True,
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/label-backfill.yaml",
        wait_until_job_complete=True
    )

kjo_example()
