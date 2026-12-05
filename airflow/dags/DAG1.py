import html
from datetime import datetime, timedelta

import requests
from airflow.providers.cncf.kubernetes.operators.job import KubernetesJobOperator
from airflow.providers.telegram.hooks.telegram import TelegramHook
from airflow.sdk import DeltaTriggerTimetable, dag, task
from telegramNotifier import TelegramNotifier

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
    default_args={"retries": 2, "retry_delay": timedelta(minutes=3)},
    on_failure_callback=TelegramNotifier(message="{{ dag.dag_id }} failed! on task {{ task.task_id }} because of {{ reason }} on {{ data_interval_start }}")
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
        model_conf = requests.get("http://api-service.api:8000/model", timeout=10)
        model_conf.raise_for_status()
        model_run_id = model_conf.json().get("run_id")
        if not model_run_id:
            raise ValueError("API /model endpoint did not return a run_id")
        return model_run_id
    
    model_run_id = get_api_runID()

    compute_references = KubernetesJobOperator(
        task_id="compute_references",
        namespace= "api",
        job_template_file="/mnt/k8s/jobs/compute-references.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", model_run_id]
        
    )

    drift_report = KubernetesJobOperator(
        task_id="drift_report",
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/drift-report.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", model_run_id, *WINDOW],
        do_xcom_push=True
    )
    
    quality_report = KubernetesJobOperator(
        task_id="quality_report",
        namespace= "monitoring",
        job_template_file="/mnt/k8s/jobs/quality-report.yaml",
        **JOB_DEFAULTS,
        arguments=["--run-id", model_run_id, *WINDOW],
        do_xcom_push=True
    )

  

    @task.branch
    def check_model_quality(quality: dict | None, drift: dict | None) -> str:
        # The report jobs always write an XCom: their summary, or {"status": "no_data"}
        # when the window had nothing to compare. None means the job is broken
        # (e.g. an image without the XCom code), so fail loudly instead of "no_action".
        if quality is None or drift is None:
            raise ValueError(f"Missing report XCom (quality={quality!r}, drift={drift!r})")
        has_drift_data = drift.get("status") != "no_data"
        has_quality_data = quality.get("status") != "no_data"
        drifted = has_drift_data and bool(drift["dataset_drift"])
        degraded = (
            has_quality_data
            and quality["n_current"] > 50
            and quality["benchmark_f1"] - quality["current_f1"] > 0.1
        )
        return "notify_degradation" if drifted or degraded else "no_action"

    @task
    def notify_degradation(quality: dict | None, drift: dict | None, model_run_id: str, run_id, dag , data_interval_start, data_interval_end):
        lines = [
        "<b>⚠️ Model degradation detected</b>",
         f"Model run: <code>{html.escape(model_run_id)}</code>",
        f"DAG: <code>{html.escape(dag.dag_id)}</code>  run: <code>{html.escape(run_id)}</code>",
        f"Window: {data_interval_start:%Y-%m-%d %H:%M} → {data_interval_end:%Y-%m-%d %H:%M} UTC",
        ]
        if drift.get("status") != "no_data":
            lines.append(f"Drift: dataset_drift={drift['dataset_drift']}, "
                        f"tile cols drifted={drift['tile_drift_count']}, input cols drifted={drift['input_drift_count']}")
        if quality.get("status") != "no_data":
            lines.append(f"F1: benchmark {quality['benchmark_f1']:.3f} → current {quality['current_f1']:.3f} "
                        f"(n={quality['n_current']})")
        TelegramHook(telegram_conn_id="telegram_alerts").send_message(
            {"text": "\n".join(lines), "parse_mode": "HTML"}
        )
    
    @task
    def no_action():
        print("No action needed")
    
    compute_references >> [drift_report, quality_report]
    label_backfill >> quality_report
    check_model_quality(quality_report.output, drift_report.output) >> [notify_degradation(quality_report.output, drift_report.output, model_run_id), no_action()]
    


weekly_monitoring()

