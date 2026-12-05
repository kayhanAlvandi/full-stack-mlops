# kind cluster lifecycle.
#
# kind does not expand environment variables in its own config file, so
# host-machine paths (../data, plus the externally-supplied O_DRIVE_PATH /
# TOOLS_LIB_PATH from .env) are rendered into kind-cluster.yaml via envsubst
# before being handed to `kind create cluster`.
#
# Requires envsubst (GNU gettext). On Windows, install via Git Bash's package
# manager or `choco install gettext`; it ships by default on Linux/macOS.

# leading '-' -- don't hard-fail if .env doesn't exist yet (see .env.example)
-include .env
export

# Always "<repo>/data" / "<repo>/monitoring/reports" / "<repo>/mlflow-data"
# relative to this Makefile -- never hand-set, so they're correct on every
# machine without editing .env. reports needs to exist upfront: kind's
# extraMounts (and Docker bind mounts generally) require the host path to
# already exist.
DATA_PATH := $(abspath ../data)
REPORTS_PATH := $(abspath ../monitoring/reports)
MLFLOW_DATA_PATH := $(abspath ../mlflow-data/mlruns)
AIRFLOW_PATH := $(abspath ../airflow)
K8S_PATH := $(abspath .)

export DATA_PATH REPORTS_PATH MLFLOW_DATA_PATH AIRFLOW_PATH K8S_PATH

# targets share names with real dirs/files (addons/, api/, jobs/) -- without
# .PHONY, make treats e.g. `addons` as up-to-date and silently skips the recipe
.PHONY: kind-up kind-down addons bootstrap bootstrap-dev \
	build-api-image load-api-image build-airflow-image load-airflow-image \
	simulate-internal simulate-internal-clean simulate-external airflow-up airflow-up-dev

CLUSTER_NAME := image-classifier

# Must match the image: in k8s/api/api-deployement.yaml -- bootstrap-dev
# builds and loads exactly this tag so the Deployment manifest never needs
# to change between "local dev" and "the real pushed image".
API_IMAGE := ghcr.io/kayhanalvandi/full-stack-mlops/api:latest

# Must match the image: in k8s/airflow/airflow-init.yaml and every
# k8s/airflow/deployment/ manifest, and extra_tag in
# .github/workflows/cd_airflow.yml (which publishes it to GHCR). Versioned
# (<airflow>-<build>) rather than :latest so a rollout always means a known
# image; bump the suffix in all of them whenever
# docker/services/airflow/Dockerfile changes.
AIRFLOW_IMAGE := ghcr.io/kayhanalvandi/full-stack-mlops/airflow:3.3.2-1

kind-up:
	python -c "import os,string,sys; sys.stdout.write(string.Template(open('kind-cluster.yaml').read()).substitute(os.environ))" | kind create cluster --name $(CLUSTER_NAME) --config -

kind-down:
	kind delete cluster --name $(CLUSTER_NAME)

# ── Bootstrap: everything needed after a fresh kind-up ───────────────────
# kind wipes the node's image store on every kind-down/kind-up, so
# imagePullPolicy: IfNotPresent will otherwise silently pull the real
# :latest from GHCR instead of using local changes -- load-api-image exists
# so that can never happen by accident in dev.
#
# NOT covered here (gitignored / credential-bearing, apply once yourself):
#   kubectl create secret generic api-secrets -n api --from-literal=API_DB_URI=...
#   kubectl create secret docker-registry ghcr-pull -n api ...   (only if GHCR package is private)
build-api-image:
	docker build -f ../docker/services/api/Dockerfile -t $(API_IMAGE) ..

load-api-image: build-api-image
	kind load docker-image $(API_IMAGE) --name $(CLUSTER_NAME)

# Local Airflow image, same idea as load-api-image: airflow-up-dev uses it to
# test Dockerfile changes before cd_airflow.yml publishes them. The build is
# cached, so re-running it is cheap when the Dockerfile hasn't changed.
build-airflow-image:
	docker build -t $(AIRFLOW_IMAGE) ../docker/services/airflow

load-airflow-image: build-airflow-image
	kind load docker-image $(AIRFLOW_IMAGE) --name $(CLUSTER_NAME)

addons:
	kubectl apply -f addons/metrics-server.yaml
	kubectl apply -f addons/ingress-nginx.yaml
	kubectl wait --namespace ingress-nginx --for=condition=ready pod \
		--selector=app.kubernetes.io/component=controller --timeout=180s



# Final/stable: no local build/load -- relies on the real image already
# pushed to GHCR and imagePullPolicy: IfNotPresent pulling it normally.
bootstrap: addons
	kubectl apply -f namespaces/ || kubectl apply -f namespaces/
	kubectl apply -k .

bootstrap-dev: load-api-image addons
	kubectl apply -f namespaces/ || kubectl apply -f namespaces/
	kubectl apply -k .

# ── Simulate live prediction traffic ─────────────────────────────────────
# Exercise the served API with the manifest-driven traffic generator
# (scripts/simulate_live_predictions.py) two ways:
#
#   simulate-internal -- from a pod *inside* the cluster, hitting the API's
#                        in-cluster Service DNS. Proves pod-to-pod serving
#                        (Service + readiness gating) independent of ingress.
#                        Runs as the simulate-live Job (python:3.12-slim with
#                        the data/O-drive host mounts). The script reaches it
#                        through the simulate-script ConfigMap, rebuilt from
#                        the local file on every run; its traffic args are the
#                        `args:` list in jobs/simulate-live.yaml.
#   simulate-external -- from the host, hitting the ingress hostname. Proves
#                        ingress-nginx routes external traffic to the API.
#
# Change internal traffic by editing `args:` in jobs/simulate-live.yaml.
# Override external traffic per run, e.g.:
#   make simulate-external EXTERNAL_ARGS="--manifest ../data/custom_v1/dataset_manifest.json --loop"
SIM_JOB := simulate-live
SIM_SCRIPT := ../scripts/simulate_live_predictions.py
EXTERNAL_ARGS ?= --manifest ../data/custom_v1/dataset_manifest.json --count 10 --min-interval 0 --max-interval 1
Windows_O_Drive_Path := D:\personal_project\microscopy_data

# Jobs are immutable, so any previous run is deleted before re-applying.
# Follow the run with: kubectl logs -f job/simulate-live -n api
simulate-internal:
	kubectl create configmap simulate-script -n api \
		--from-file=$(SIM_SCRIPT) \
		--dry-run=client -o yaml | kubectl apply -f -
	kubectl delete job $(SIM_JOB) -n api --ignore-not-found
	kubectl apply -f jobs/simulate-live.yaml

# Remove the Job and ConfigMap right away instead of waiting for the TTL.
simulate-internal-clean:
	kubectl delete job $(SIM_JOB) -n api --ignore-not-found
	kubectl delete configmap simulate-script -n api --ignore-not-found

simulate-external:
	python $(SIM_SCRIPT) --base-url http://api.localtest.me --data-root $(Windows_O_Drive_Path) $(EXTERNAL_ARGS)

#### airflow up
# airflow-up: pulls AIRFLOW_IMAGE from GHCR (published by cd_airflow.yml).
# airflow-up-dev: builds and loads it locally first, so an unpublished
# Dockerfile change is what runs. Same split as bootstrap / bootstrap-dev.
airflow-up:
	kubectl apply -f airflow/airflow-init.yaml
	kubectl wait --for=condition=complete job/airflow-init -n airflow --timeout=300s
	kubectl apply -f airflow/deployment/
	kubectl apply -f airflow/rbac.yaml

# Prerequisites run left to right, so the image is loaded before airflow-up.
airflow-up-dev: load-airflow-image airflow-up