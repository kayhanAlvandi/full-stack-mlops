# Plan: Airflow Implementation (in-cluster on kind)

Plan for running Airflow as the orchestrator for this project's monitoring and
promotion pipelines, **inside** the existing `kind` cluster from
`kubernetes-plan.md` rather than as a separate host-level service. The companion
doc `airflow-terraform-overview.md` covers the concepts and defines the two
target DAGs (DAG 1: weekly monitoring, DAG 2: promotion) that this plan exists
to deliver.

> Context: this project is a **template for practicing production-level MLOps**
> (see `AGENTS.md`). The job volume here doesn't *require* Airflow-in-cluster
> over a simpler setup. It's adopted deliberately because it's the real
> production pattern, and because running in-cluster removes a standing
> fragility (see "In-cluster, not host-level" below) without adding
> disproportionate infra.

---

## Status (2026-12-05)

| Milestone | Status |
|---|---|
| A: cluster plumbing | Done |
| B: Airflow component manifests | Done |
| C: validate with one real job | Done. The bridge DAG has since been removed |
| D: real DAGs | DAG 1 (`weekly-monitoring`) done, with Telegram alerts. DAG 2 still blocked on prerequisites |

Bring-up from scratch (all from `k8s/`): `make kind-up` → `make bootstrap` →
`make airflow-up` (pulls the Airflow image from GHCR), or `make airflow-up-dev`
to build and load the image locally first. UI at http://airflow.localtest.me.
Day-to-day commands are in `docs/cheatsheet.md`.

---

## Decisions

Decisions that changed during implementation are marked **(changed)**, with
the reason.

- **In-cluster, not host-level.** Airflow's components run as Deployments in
  the `kind` cluster. Every task launch, status poll and log fetch goes
  through the Kubernetes API. In-cluster that's free (mounted ServiceAccount
  token, cluster DNS). Out-of-cluster it needs a kubeconfig, a reachable API
  server, and on kind `host.docker.internal` + `insecure-skip-tls-verify`
  workarounds that never go away.
- **Executor: `LocalExecutor`.** No Redis, Celery workers or Flower. Tasks run
  as subprocesses of the scheduler pod, which is proportional to a single-node
  cluster and weekly DAGs. Components: `airflow-api` (api-server),
  `airflow-scheduler`, `airflow-dag-processor`, `airflow-triggerer` (one
  replica each), plus the one-shot `airflow-init` Job (`airflow db migrate` +
  admin user).
- **Airflow version: 3.3.2, custom image (changed twice).** All components
  (and the init Job) run `ghcr.io/kayhanalvandi/full-stack-mlops/airflow:3.3.2-1`
  with `FabAuthManager`. The stock `apache/airflow:3.3.2-python3.12` was used
  first, since it already ships `apache-airflow-providers-cncf-kubernetes`
  (10.22.0). Telegram alerts then needed `apache-airflow-providers-telegram`,
  so `docker/services/airflow/Dockerfile` extends the stock image, installing
  against Airflow's official constraints file so rebuilds are reproducible.
  `cd_airflow.yml` publishes it to GHCR on pushes to `main`. The tag is
  versioned (`<airflow>-<build>`), and the suffix is bumped in the Makefile,
  the manifests and the workflow whenever the Dockerfile changes. The GHCR
  package is private, so the `airflow` namespace needs a `ghcr-pull` Secret.
- **Metadata DB: an `airflow` database on the existing external Postgres.**
  Created by `database/init/05_airflow.sql` on a fresh volume, or by hand
  (`CREATE DATABASE airflow;`) on an existing one.
- **DB connectivity: reuse the `api` namespace's `postgres` ExternalName
  Service (changed).** The plan was to add a second `postgres` ExternalName
  Service in the `airflow` namespace. Instead, the connection string uses the
  cross-namespace name `postgres.api.svc.cluster.local`, which already
  resolves to `host.docker.internal`. One Service fewer, same effect.
- **Namespace: dedicated `airflow` namespace** (`k8s/namespaces/airflow.yaml`),
  which also defines the `airflow-scheduler` ServiceAccount.
- **Task execution: `KubernetesJobOperator` with the existing Job YAMLs
  (changed).** The plan was `KubernetesPodOperator`. Since every job already
  exists as a `batch/v1` Job manifest in `k8s/jobs/`, `KubernetesJobOperator`
  with `job_template_file=` reuses those manifests unchanged. One source of
  truth serves both `kubectl apply` and Airflow. The Job runs as a normal pod
  in its own namespace, so its volumes, Secrets and ConfigMaps resolve exactly
  as with `kubectl apply`. The scheduler needs no access to them.
- **Job templates reach the scheduler via a `k8s/` mount.** New `K8S_PATH`
  extraMount (repo `k8s/` → node `/mnt/k8s`). The scheduler mounts only the
  `api/` and `jobs/` subPaths read-only, at `/mnt/k8s/api` and `/mnt/k8s/jobs`.
  `k8s/config/` (real secrets) is never mounted into a pod.
- **RBAC: scheduler-only identity, both namespaces now (changed).** With
  `LocalExecutor`, task code runs inside the scheduler pod, so only the
  scheduler's ServiceAccount needs permissions. `k8s/airflow/rbac.yaml` has
  Roles + RoleBindings in **`monitoring` and `api`**. `api` was planned as
  "later"; it was added now for `compute-references` and for DAG 2's
  rollout/rollback. Permissions actually required by `KubernetesJobOperator`
  (verified against the installed provider source):

  | Resource | Verbs | Used for |
  |---|---|---|
  | `jobs` | create, get, list, watch, patch, delete | Create the Job; patch/delete on kill or timeout |
  | `jobs/status` | get | `wait_until_job_complete` polling (a separate subresource) |
  | `pods` | get, list, watch, patch, delete | Find the Job's pod; label it "already checked"; delete it on finish |
  | `pods/log` | get | Stream the pod's logs into the Airflow task log |
  | `events` (optional) | list | Only with `log_events_on_failure=True` |

  The `api` Role additionally covers `deployments` for DAG 2. Pod `create` is
  **not** needed, because the Job controller creates the pods.
- **Ownership of retries, timeouts and cleanup.** Airflow makes the workflow
  decisions; the Job YAML keeps safety nets that still work if Airflow is gone.

  | Concern | Owner | Setting |
  |---|---|---|
  | Retries | Airflow | `retries`/`retry_delay`; Job `backoffLimit: 0` |
  | Timeout | Airflow | `execution_timeout`; Job `activeDeadlineSeconds` slightly longer, as a backstop for an orphaned Job |
  | Pod cleanup | Airflow | `on_finish_action` default (`delete_pod`) |
  | Job object cleanup | Job | `ttlSecondsAfterFinished: 300` (the operator deletes the Job only on kill) |
  | Logs | Airflow | `get_logs=True` (default) keeps them in the task log after the pod is gone |

- **DAG and log delivery: `hostPath`, for now.** Repo `airflow/` → node
  `/mnt/airflow`, mounted into each component as `dags`, `logs`, `plugins` and
  `config` subPaths. `airflow/logs/`, `airflow/config/` and the generated
  `airflow/airflow.cfg` are gitignored. This is a local-dev stand-in (see open
  decisions).
- **UI access: Ingress on `airflow.localtest.me` (changed from
  "port-forward first").** `kubectl port-forward -n airflow
  svc/airflow-apiservice 8080:8080` is the fallback.

---

## Milestone A: cluster plumbing (done)

- `k8s/kind-cluster.yaml` + `k8s/Makefile`: `AIRFLOW_PATH` (`/mnt/airflow`)
  and `K8S_PATH` (`/mnt/k8s`) extraMounts, derived like `DATA_PATH`.
- `k8s/namespaces/airflow.yaml`: namespace + `airflow-scheduler`
  ServiceAccount.
- `k8s/airflow/rbac.yaml`: Roles/RoleBindings in `monitoring` and `api` (see
  the table above).
- Metadata DB: `database/init/05_airflow.sql`.

## Milestone B: component manifests (done)

- `k8s/config/airflow-configs.yaml`: `LocalExecutor`, `FabAuthManager`,
  examples off, DAGs paused at creation, scheduler health check on.
- `k8s/config/airflow-secrets.yaml` (gitignored; template in
  `k8s/config/secret-examples/airflow-secrets.example.yaml`): two Secrets.
  `airflow-secret` holds the DB connection, Fernet key, JWT secret/issuer and
  execution API URL. `airflow-init-secret` holds the admin user, read only by
  the init Job. Both are included in `k8s/kustomization.yaml`.
- `k8s/airflow/airflow-init.yaml`: one-shot Job.
- `k8s/airflow/deployment/`: the four Deployments, the `airflow-apiservice`
  ClusterIP Service, and the Ingress.
- `make airflow-up`: init Job → wait for completion → Deployments → RBAC.

## Milestone C: validation (done)

- Bridge DAG `airflow/dags/ex2_KJO.py` (`kjo_example`): one
  `KubernetesJobOperator` task running `/mnt/k8s/jobs/label-backfill.yaml` in
  `monitoring` with `wait_until_job_complete=True`. It runs to success, with
  pod logs in the Airflow task log.
- It proved the RBAC, the template mount, and that the Job's own mounts,
  Secret and image pull work unchanged when launched from Airflow.
- Deleted once DAG 1 was running.
- Day-to-day commands are documented in `docs/cheatsheet.md`. The bring-up
  steps are **not** yet in `k8s/README.md`.

### Lessons learned during bring-up

- **Exec probes need a real `timeoutSeconds`.** `airflow jobs check ...` takes
  2–3s to start, and the Kubernetes default is 1s. The dag-processor and
  triggerer were never Ready and were restarted by liveness. They now use
  `timeoutSeconds: 20`, `failureThreshold: 5`.
- **The scheduler's probe is its own health server** (`:8974/health`, enabled
  by `AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK`), not the api-server's
  `/api/v2/monitor/health`.
- **RBAC has to be applied explicitly.** `make bootstrap` doesn't apply it;
  `make airflow-up` does. A fresh cluster without it fails with
  `403 ... cannot create resource "jobs"`.
- **`KubernetesJobOperator` is a `KubernetesPodOperator` subclass.** It
  inherits pod-level behaviour (`on_finish_action="delete_pod"`, labelling
  pods "already checked"), which is why it needs `pods` patch/delete even
  though it never creates pods.
- **`wait_until_job_complete` defaults to `False`.** Without it the task
  succeeds as soon as the Job is created.
- **Operator Job-spec params can't override the template with `0`.** The
  merge treats falsy values as "not set", so `backoff_limit=0` or
  `ttl_seconds_after_finished=0` leaves the YAML value in place. Non-zero
  overrides, `cmds`, `arguments` and `env_vars` do apply (`env_vars` beat
  `envFrom` for the same key).

### Lessons learned while building DAG 1

- **Airflow 3 cron schedules have no data interval by default.**
  `create_cron_data_intervals` is `False`, so `@weekly` gives
  `data_interval_start == data_interval_end`. Use a trigger timetable with
  `interval=` to get a window.
- **XCom from a Job needs the image to write `return.json`.** A run with a
  stale `monitoring:latest` (pulled from GHCR, without the XCom code) returned
  `None`, and the branch quietly chose `no_action`. The jobs now always write
  an XCom, and the branch fails on `None`.
- **Unpinned requirements break rebuilds.** A fresh monitoring build picked up
  pandas 3.1, which removed an internal that evidently 0.6.7 imports; pinned to
  `pandas<3`. A lock file would prevent the whole class of problem.
- **Plugins import by module name.** Airflow puts `/opt/airflow/plugins` itself
  on `sys.path`, so it's `from telegramNotifier import ...`, not
  `from plugins.telegramNotifier import ...`.
- **Jinja only renders in `template_fields`.** Inside a `@task` body, read
  context values from keyword arguments (`dag=None`, `data_interval_end=None`,
  ...) instead. `run_id` is one of those context keys (the DAG run's ID), so the
  model's run_id is passed as `model_run_id`.
- **DAG-level callbacks run in the dag-processor**, with the template context
  of the run's last task instance. Every component therefore needs the
  `AIRFLOW_CONN_TELEGRAM_ALERTS` connection.
- **The official Telegram provider has a hook and an operator, but no
  notifier.** `airflow/plugins/telegramNotifier.py` is a small `BaseNotifier`
  on top of `TelegramHook`.

---

## Milestone D: real DAGs (DAG 1 done)

### DAG 1: weekly monitoring (done)

`airflow/dags/DAG1.py`, DAG id `weekly-monitoring`. Shape, refined from
`airflow-terraform-overview.md`:

```
get_api_runID ──► compute_references ──┬──► drift_report ────────────┐
                                       │                             ├──► check_model_quality ──► notify_degradation | no_action
label_backfill ────────────────────────┴──► quality_report ──────────┘
```

- `get_api_runID` is a `@task` that reads `run_id` from the API's
  `/model` endpoint **once** per DAG run. Every job then gets
  `arguments=["--run-id", run_id]`, so all of them score the same model even
  if a rollout happens mid-run.
- `compute_references` (namespace `api`) makes sure the served run has its
  validation and benchmark reference rows before the reports read them. It is
  resumable, so a week where they already exist costs one model load.
- `drift_report` needs no labels, so `label_backfill` only gates
  `quality_report`.
- Each job task is a `KubernetesJobOperator` with
  `job_template_file=/mnt/k8s/jobs/<job>.yaml` and shared `JOB_DEFAULTS`:
  `in_cluster=True`, `wait_until_job_complete=True`, `parallelism=1`, and an
  `execution_timeout` (55 min) shorter than the Job's `activeDeadlineSeconds`.
  `retries`/`retry_delay` come from the DAG's `default_args`.
- `backoffLimit: 0` is set in all monitoring Job YAMLs and in
  `compute-references.yaml`. Airflow owns retries.
- Schedule `DeltaTriggerTimetable(timedelta(days=3), interval=timedelta(days=7))`,
  `catchup=False`: runs every 3 days over the last 7 days. The reports get the
  run's data interval as `--window-start`/`--window-end` (naive UTC), so a
  cleared or backfilled run recomputes exactly its own window.
- The drift and quality jobs write a summary to `/airflow/xcom/return.json`
  (`do_xcom_push=True`, which needs `pods/exec` in the `monitoring` Role), or
  `{"status": "no_data"}` when the window had nothing to compare.
  `check_model_quality` branches on those dicts and raises if either is
  missing, so a broken job fails loudly instead of choosing `no_action`.
- Alerts go to a Telegram channel through the `telegram_alerts` connection
  (`AIRFLOW_CONN_TELEGRAM_ALERTS` in `airflow-secret`: bot token in `password`,
  chat ID in `host`). `notify_degradation` sends the drift/quality summary with
  `TelegramHook`, and the DAG-level `on_failure_callback` uses the
  `TelegramNotifier` plugin for pipeline failures.

Model pinning by `run_id` (done):

- `API_RUN_ID` is a third model source in `api/config.py` and
  `TilePredictor._load_model`, with priority `run_id > model_name > run_name`.
  `run_id` is the only immutable reference.
- `compute_predictions_references.py` takes `--run-id`, which overrides the
  `API_*` model source it inherits from `api-config`, and logs what it
  overrode. `run_drift_report` and `run_quality_report` already took
  `--run-id`.
- `compute-references.yaml` mounts `/mnt/mlruns`, and the script now passes
  `API_ARTIFACT_ROOT`, so the job loads artifacts off disk like the API.

Resolved questions for DAG 1:

- **How the branch gets the results:** XCom through the operator's sidecar
  (option (b)). It needs no Airflow Postgres connection, keeps the thresholds in
  the DAG, and the jobs still run unchanged under plain `kubectl apply`. The
  alternatives were reading the latest rows from Postgres in a `@task` (a), or
  evaluating thresholds inside the jobs and failing on regression (c).
- **Alert channel:** Telegram.
- **Report time window:** the DAG run's data interval.

### DAG 2: promotion

Still **blocked** on prerequisites tracked in `airflow-terraform-overview.md`:

- `@champion` alias resolution in `api/predictor.py`.
- The `benchmark_quality` table plus a `compute_benchmark_quality` step.

The RBAC side is ready: the `api` Role covers Jobs (for `compute-references`
fan-out) and Deployments. Rollout/rollback has no operator; it's planned as a
`@task` using `KubernetesHook`'s client to patch the Deployment and poll its
status. Rollback means re-patching the previous champion (kept in XCom), so
`replicasets` access isn't needed. Decide whether the model switch patches
`api-config` (which then conflicts with `kubectl apply -k`, needing
`configmaps` get/patch with `resourceNames: [api-config]`) or patches the
Deployment's env directly. If you use the hook's `get_deployment_status`, add
`deployments/status` get to the `api` Role.

---

## Verification

- `kubectl get pods -n airflow`: four components `1/1 Running`, and the
  `airflow-init` Job `Completed`. ✅
- UI reachable at http://airflow.localtest.me; a new file in `airflow/dags/`
  appears without a pod restart. ✅
- The bridge DAG launches, completes and reports a real `label-backfill` Job in
  `monitoring`. ✅
- DAG 1 end to end: rows and reports land in Postgres and
  `monitoring/reports/` exactly as when the jobs run via `kubectl apply`, and
  the branch reaches Telegram. ✅

## Open decisions

- **Cloud-phase DAG delivery.** `hostPath` has no cloud equivalent. Options:
  bake DAGs (and the Job templates now mounted from `k8s/`) into a custom
  image per CD push, or use a git-sync sidecar. Decide in the Terraform phase.

## Known follow-ups (small)

- The real `airflow-secrets.yaml` uses the key `FERNET_KEY`. Airflow only
  reads `AIRFLOW__CORE__FERNET_KEY` (the name in the example template). Rename
  it before storing any connections.
- The `api` Role grants `deployments` create/delete, and both Roles grant
  `jobs` update. Rollout and rollback only need get/list/watch/patch; trim it
  once DAG 2 is written.
- `airflow-init` is not idempotent on re-run: `users create` fails if the
  user exists. Delete the Job before re-applying it.
- Fold the bring-up steps into `k8s/README.md`.
- The DAG failure callback's message uses `{{ task.task_id }}`, which doesn't
  render if Airflow falls back to its minimal callback context. Test this.

## Deferred (recorded, not built now)

- **Helm chart migration:** plain manifests first; revisit if duplication
  across the four component manifests becomes painful.
- **`KubernetesExecutor`:** only pays off with real multi-node or parallel
  task scaling. Revisit if DAG 2's per-candidate fan-out outgrows the
  scheduler's subprocesses.
- **Terraform-provisioned managed metadata DB:** rides along with moving
  Postgres to a managed service (`airflow-terraform-overview.md`, Part 2).
