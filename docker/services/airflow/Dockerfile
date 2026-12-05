# docker/services/airflow/Dockerfile
# Stock Airflow plus the providers our DAGs need beyond what the official
# image ships. Every Airflow component (api-server, scheduler, dag-processor,
# triggerer, init Job) runs this same image so they all see the same
# providers.
#
# Installs follow Airflow's guidance for extending the image:
#   - re-pin apache-airflow to the base version so pip can't up/downgrade it
#     while resolving the new packages;
#   - resolve against the official constraints file for this Airflow/Python
#     pair, which pins every transitive dependency (e.g. python-telegram-bot)
#     to versions tested together, so rebuilds are reproducible.
#
# Bump the image tag in k8s/Makefile (AIRFLOW_IMAGE) and the k8s/airflow/
# manifests whenever this file changes.
ARG AIRFLOW_VERSION=3.3.2
ARG PYTHON_VERSION=3.12
FROM apache/airflow:${AIRFLOW_VERSION}-python${PYTHON_VERSION}

ARG AIRFLOW_VERSION
ARG PYTHON_VERSION

# Telegram alerts (TelegramHook / TelegramNotifier) for the monitoring DAGs.
RUN pip install --no-cache-dir \
        "apache-airflow==${AIRFLOW_VERSION}" \
        "apache-airflow-providers-telegram==4.9.6" \
        --constraint "https://raw.githubusercontent.com/apache/airflow/constraints-${AIRFLOW_VERSION}/constraints-${PYTHON_VERSION}.txt"
