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

## Status (2026-12-01)

| Milestone | Status |
|---|---|
| A: cluster plumbing | Done |
| B: Airflow component manifests | Done |
| C: validate with one real job | Done. Bridge DAG runs `label-backfill` end to end |
| D: real DAGs | **Next.** DAG 1 not started; DAG 2 still blocked on prerequisites |

Bring-up from scratch (all from `k8s/`): `make kind-up` → `make bootstrap` →
`make airflow-up`. UI at http://airflow.localtest.me. Day-to-day commands are
in `docs/cheatsheet.md`.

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
- **Airflow version: 3.3.2, stock image (changed).** All components run
  `apache/airflow:3.3.2-python3.12` with `FabAuthManager`. The original plan
  was a custom image under `docker/services/airflow/` published by a
  `cd_airflow.yml` workflow. That turned out to be unnecessary: the stock
  image already ships `apache-airflow-providers-cncf-kubernetes` (10.22.0) and
  the `kubernetes` client. A custom image is deferred until a DAG needs a
  package the stock image lacks. This also settles the "image privacy" open
  question, since the image is public.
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
- Kept as a working reference until DAG 1 exists; delete it then.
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

---

## Milestone D: real DAGs (next)

### DAG 1: weekly monitoring

Shape, refined from `airflow-terraform-overview.md`:

```
resolve_served_model ──► compute_references ──┬──► drift_report ────────────┐
                                              │                             ├──► branch: alert vs. no-op
label_backfill ───────────────────────────────┴──► quality_report ──────────┘
```

- `resolve_served_model` is a `@task` that reads `run_id` from the API's
  `/model` endpoint **once** per DAG run. Every job then gets
  `arguments=["--run-id", run_id]`, so all of them score the same model even
  if a rollout happens mid-run.
- `compute_references` (namespace `api`) makes sure the served run has its
  validation and benchmark reference rows before the reports read them. It is
  resumable, so a week where they already exist costs one model load.
- `drift_report` needs no labels, so `label_backfill` only gates
  `quality_report`.
- Each job task is a `KubernetesJobOperator` following the `ex2_KJO.py`
  pattern: `job_template_file=/mnt/k8s/jobs/<job>.yaml`, `in_cluster=True`,
  `wait_until_job_complete=True`, `parallelism=1`, plus `retries`,
  `retry_delay` and an `execution_timeout` shorter than the Job's
  `activeDeadlineSeconds`.
- `backoffLimit: 0` is set in all monitoring Job YAMLs and in
  `compute-references.yaml`. Airflow owns retries.
- Schedule `@weekly`, `catchup=False`.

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

Open questions for DAG 1:

- **How the branch gets the results.** The Job writes `drift_report` /
  `quality_report` rows to Postgres, but `KubernetesJobOperator` doesn't
  return them. Options:
  - (a) A downstream `@task` reads the latest rows from Postgres. This needs
    an Airflow Postgres connection, and `psycopg` in the image, which may mean
    the custom image after all.
  - (b) The jobs print a JSON summary that is pushed to XCom via the sidecar
    (`do_xcom_push`), which needs `pods/exec`.
  - (c) Thresholds are evaluated inside the jobs, which exit non-zero on
    regression, so the branch is just task success or failure.

  (a) keeps the jobs simple and the decision logic in the DAG.
- **Alert channel:** still undecided (log-only, email, Slack webhook).
- **Report time window:** should it come from the DAG run's data interval
  (`window_start`/`window_end`) or stay `--window-days N`? Using the data
  interval would allow backfills over past windows.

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
  `monitoring/reports/` exactly as when the jobs run via `kubectl apply`. ⏳

## Open decisions

- **Cloud-phase DAG delivery.** `hostPath` has no cloud equivalent. Options:
  bake DAGs (and the Job templates now mounted from `k8s/`) into a custom
  image per CD push, or use a git-sync sidecar. Decide in the Terraform phase.
- **Custom Airflow image.** Only if DAG 1's branch step (option (a) above) or
  later DAGs need packages the stock image lacks. It would then follow the
  `docker/services/{api,mlflow}` layout with a `cd_airflow.yml` workflow.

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

## Deferred (recorded, not built now)

- **Helm chart migration:** plain manifests first; revisit if duplication
  across the four component manifests becomes painful.
- **`KubernetesExecutor`:** only pays off with real multi-node or parallel
  task scaling. Revisit if DAG 2's per-candidate fan-out outgrows the
  scheduler's subprocesses.
- **Terraform-provisioned managed metadata DB:** rides along with moving
  Postgres to a managed service (`airflow-terraform-overview.md`, Part 2).
