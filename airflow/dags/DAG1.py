from airflow.sdk import dag, task, DeltaTriggerTimetable
from datetime import datetime, timedelta
from airflow.providers.cncf.kubernetes.operators.job import KubernetesJobOperator
import requests

JOB_DEFAULTS = {
    "in_cluster": True,
    "wait_until_job_complete": True,
    "parallelism": 1,
    "execution_timeout": timedelta(minutes=55),  # below the Jobs' activeDeadlineSeconds (3600s)
}
WINDOW = [
    "--window-start", "{{ data_interval_start.strftime('%Y-%m-%dT%H:%M:%S') }}",
    "--window-end",   "{{ data_interval_end.strftime('%Y-%m-%dT%H:%M:%S') }}",
]
    

@dag(
    dag_id="weekly-monitoring",
    schedule=DeltaTriggerTimetable(timedelta(days=3), interval=timedelta(days=7)),
    start_date=datetime(2026, 10, 10),
    catchup=False,
    tags=["monitoring"],
    default_args={"retries": 2, "retry_delay": timedelta(minutes=5)},
)
def weekly_monitoring():
    
    label_backfill = KubernetesJobOperator(
        task_id="label_backfill",
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/label-backfill.yaml",
        **JOB_DEFAULTS
    )

    @task()
    def get_api_runID():
        modle_conf = requests.get("http://api-service.api:8000/model", timeout=10)
        modle_conf.raise_for_status()
        run_id = modle_conf.json().get("run_id")
        if not run_id:
            raise ValueError("API /model endpoint did not return a run_id")
        return run_id
    
    run_id = get_api_runID()

    compute_references = KubernetesJobOperator(
        task_id="compute_references",
        namespace= "api",
        job_template_file="/mnt/k8s/jobs/compute-references.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", run_id]
        
    )

    drift_report = KubernetesJobOperator(
        task_id="drift_report",
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/drift-report.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", run_id, *WINDOW],
        do_xcom_push=True
    )
    
    quality_report = KubernetesJobOperator(
        task_id="quality_report",
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/quality-report.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", run_id, *WINDOW],
        do_xcom_push=True
    )

  

    @task.branch
    def check_model_quality(quality: dict | None, drift: dict | None) -> str:
        # None = the job found nothing to compare in this window
        drifted = bool(drift and drift["dataset_drift"])
        degraded = bool(
            quality
            and quality["n_current"] > 50
            and quality["benchmark_f1"] - quality["current_f1"] > 0.1
        )
        return "notify_degradation" if drifted or degraded else "no_action"

    @task
    def notify_degradation():
        print("Model quality degradation detected!")
        # TODO: Send notification (email, Slack, etc.)
    
    @task
    def no_action():
        print("No action needed")
    
    compute_references >> [drift_report, quality_report]
    label_backfill >> quality_report
    check_model_quality(quality_report.output, drift_report.output) >> [notify_degradation(), no_action()]


weekly_monitoring()

