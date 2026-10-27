# Plan: Airflow Implementation (in-cluster on kind)

Detailed, ready-to-implement plan for standing up Airflow as the orchestrator
for this project's monitoring/promotion pipelines, running **inside** the
existing `kind` cluster from `kubernetes-plan.md` rather than as a separate
host-level service. Companion doc `airflow-terraform-overview.md` covers the
concepts/use-cases at a conceptual level and defines the two target DAGs
(DAG 1 — weekly monitoring, DAG 2 — promotion) this plan exists to deliver.

> Context: this project is a **template for practicing production-level MLOps**
> (see `AGENTS.md`). As with `kubernetes-plan.md`, the actual job volume here
> does not *require* Airflow-in-cluster over a simpler host-level setup; it's
> adopted deliberately because it's the real production pattern and because it
> removes a standing fragility (see "Why in-cluster" below) rather than adding
> disproportionate infra.

---

## Current-state facts (from codebase research + prior sandbox practice)

- A scratch learning sandbox already exists outside this repo
  (`learning/airflow/`, official Airflow `docker-compose.yaml` +
  `CeleryExecutor`) used to practice TaskFlow, branching, dynamic mapping,
  sensors (poke/reschedule/deferrable), and scheduling/backfill semantics.
  That sandbox is **not** reused as-is here — its `CeleryExecutor` + Redis +
  dedicated Postgres shape is disproportionate to this project's single-node,
  weekly-cadence needs (see "Executor" decision below).
- `k8s/` (from `kubernetes-plan.md`, already implemented) gives us: a working
  `kind` cluster (`k8s/kind-cluster.yaml`), namespaces `api` + `monitoring`
  each with a `ghcr-pull`-bearing default `ServiceAccount`, `ExternalName`
  Services pointing `postgres`/`mlflow` at `host.docker.internal` (one per
  namespace — `ExternalName` Services are namespaced), job manifests
  (`k8s/jobs/{label-backfill,drift-report,quality-report,register-benchmark,
  compute-references}.yaml`) this plan's DAGs will launch via
  `KubernetesPodOperator`, and a `k8s/Makefile` pattern for deriving host
  paths (`DATA_PATH`, `REPORTS_PATH`, `MLFLOW_DATA_PATH`) via `envsubst`
  into `kind-cluster.yaml`'s `extraMounts`.
- Postgres is a real external Docker container (`docker-compose.postgres.yaml`
  at the repo root, `pg_network`), hosting this project's `prediction` DB
  (schema in `database/init/`). It is reachable from in-cluster pods only via
  `host.docker.internal` (kind's node is a separate Docker network from the
  Compose network Postgres itself runs on) — the same mechanism `k8s/`
  already uses for the API/monitoring jobs.
- MLflow is likewise external (`docker/services/mlflow/docker-compose.yaml`),
  reached the same way.
- `docker/services/{api,mlflow}` is the established pattern for this
  project's own built-and-pushed images: a `Dockerfile` + a `docker-compose.yaml`
  for local build/run, published to GHCR by a dedicated CI workflow
  (`ci_serving.yml`'s build-push job for `api`; the standalone `cd_mlflow.yml`
  for `mlflow`, since it has no test suite to gate on).

---

## Decisions locked (from discussion)

- **In-cluster, not host-level.** Airflow's components run as Deployments
  inside the `kind` cluster, not as a separate Docker Compose stack on the
  host. Rationale: `KubernetesPodOperator` needs to talk to the K8s API for
  every task launch/poll/log-fetch; in-cluster this is free (mounted
  `ServiceAccount` token, internal cluster DNS), whereas out-of-cluster it
  requires a kubeconfig, a reachable API server endpoint, and (on kind,
  concretely) `host.docker.internal` + `insecure-skip-tls-verify` workarounds
  that don't go away with scale — they're a standing fragility, not a one-time
  setup tax. Since this project has no real multi-node scaling need to justify
  staying outside, the correct-for-production shape (in-cluster) is also the
  less fragile one here.
- **Executor: `LocalExecutor`.** No Redis, no Celery worker Deployment, no
  Flower — the scheduler runs tasks as local subprocesses directly. Proportional
  to a single-node `kind` cluster and weekly-cadence DAGs (see `AGENTS.md`'s
  "don't reach for infra disproportionate to actual complexity"). Components
  deployed: `airflow-apiserver`, `airflow-scheduler`, `airflow-dag-processor`,
  `airflow-triggerer` (long-running Deployments, one replica each) +
  `airflow-init` (one-shot Job: DB migration + admin user creation).
- **Metadata DB: reuse the existing external Postgres server.** Create a
  sibling `airflow` database on the same Postgres instance that already hosts
  `prediction` (one `CREATE DATABASE airflow;`, run once, documented — not a
  new Postgres container). Airflow's pods reach it exactly like the API/
  monitoring pods already do: via an `ExternalName` Service → `host.docker.internal`,
  **not** container DNS (`pg_network` only connects Docker Compose peers on
  the host, which in-cluster pods are not).
- **MLflow: unaffected.** Stays external; no new connectivity needed for
  Airflow itself (the job Pods it launches already know how to reach MLflow).
- **Namespace: new, dedicated `airflow` namespace**, separate from `monitoring`/
  `api`. Airflow's scheduler `ServiceAccount` gets cross-namespace RBAC
  (`Role` + `RoleBinding` in `monitoring`, since DAG 1's three jobs all live
  there) to create/watch/delete Pods and read their logs. Extend to the `api`
  namespace later only if a DAG ever launches an api-image job (e.g.
  `compute-references`). *(Revisit if this split turns out to add more RBAC
  ceremony than it's worth — collapsing into the existing `monitoring`
  namespace is a one-line change.)*
- **Task execution model: `KubernetesPodOperator` under `LocalExecutor`.**
  Because there's no Celery/`KubernetesExecutor`, task code runs as a
  subprocess of the `airflow-scheduler` pod itself — so it's specifically the
  **scheduler's** `ServiceAccount` that needs the Pod-management RBAC in
  `monitoring`, not a separate worker identity.
- **DAG file delivery: `hostPath` mount, for now.** Consistent with the
  existing `kind-cluster.yaml` `extraMounts` pattern already used for
  `data/`, `mlruns`, `tools`, `monitoring/reports`: add one more derived path
  (e.g. `AIRFLOW_DAGS_PATH`, computed in `k8s/Makefile` the same way
  `DATA_PATH` is) mounted into the kind node and from there into every Airflow
  pod that needs DAGs (`apiserver`, `scheduler`, `dag-processor`, `triggerer`
  all need read access per Airflow's architecture). Explicitly a **local-dev
  stand-in** — there's no laptop filesystem to `hostPath` from once this
  moves to real cloud K8s. The cloud-phase replacement (bake DAGs into a
  custom image per CD push, vs. a git-sync sidecar) is an open decision,
  deliberately not resolved now (see below).
- **Custom Airflow image.** New `docker/services/airflow/{Dockerfile,
  docker-compose.yaml}`, mirroring the `mlflow`/`api` service layout —
  extends the official `apache/airflow` base image, pre-installs
  `apache-airflow-providers-cncf-kubernetes` (required for
  `KubernetesPodOperator`) and anything else the real DAGs end up needing.
  Published to GHCR via a new standalone `cd_airflow.yml` workflow (same
  composite build-push action as everything else; no test suite to gate on,
  matching the `cd_mlflow.yml` precedent).

---

## Milestone A — cluster plumbing

1. `k8s/kind-cluster.yaml` — add the `AIRFLOW_DAGS_PATH` `extraMount` (repo
   root `airflow/dags/`, or wherever the real DAG files end up living in this
   repo — decide the exact in-repo path when implementing). `k8s/Makefile` —
   derive `AIRFLOW_DAGS_PATH` the same way `DATA_PATH`/`REPORTS_PATH` are
   derived (`$(abspath ...)`, exported, substituted via `envsubst` at
   `kind-up`).
2. `k8s/namespaces/airflow.yaml` — new `Namespace` + default `ServiceAccount`
   (carrying `ghcr-pull` if the Airflow image ends up private, matching the
   `api`/`monitoring` namespace pattern).
3. `k8s/airflow/rbac.yaml` — dedicated `ServiceAccount` for the scheduler
   Deployment to use (not the namespace's `default` SA, to keep the Pod-
   management grant scoped and explicit) + a `Role` in `monitoring` (verbs:
   `get/list/watch/create/delete` on `pods`, `get` on `pods/log`) + a
   `RoleBinding` tying them together.
4. `k8s/external-services/` — add a `postgres` `ExternalName` Service scoped
   to the new `airflow` namespace (one per namespace is required; copy the
   existing `api`/`monitoring` ones, same `externalName: host.docker.internal`).
   Add this file to `k8s/kustomization.yaml`'s `resources:`.
5. One-time manual step (documented in `k8s/README.md`'s "One-time setup"
   section, not scripted): `CREATE DATABASE airflow;` on the external
   Postgres server.

## Milestone B — Airflow component manifests

6. `k8s/airflow/configmap.yaml` — non-secret `AIRFLOW__*` env vars
   (`AIRFLOW__CORE__EXECUTOR=LocalExecutor`, `AIRFLOW__CORE__LOAD_EXAMPLES=false`,
   `AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=true`,
   `AIRFLOW__SCHEDULER__ENABLE_HEALTH_CHECK=true`,
   `AIRFLOW__API_AUTH__JWT_ISSUER`, DAGs folder path, etc.).
7. `k8s/config/secret-examples/airflow-secrets.example.yaml` — template for
   `AIRFLOW__DATABASE__SQL_ALCHEMY_CONN` (pointing at the new `airflow` DB via
   the `postgres` `ExternalName` Service in the `airflow` namespace),
   `AIRFLOW__CORE__FERNET_KEY`, `AIRFLOW__API_AUTH__JWT_SECRET`, admin user
   creds — mirroring the existing `config/secret-examples/*.example.yaml`
   convention (gitignored real file, committed example).
8. `k8s/airflow/airflow-init-job.yaml` — one-shot `Job` running `airflow db
   migrate` + admin user creation (the K8s-Job equivalent of the
   `airflow-init` service in the Compose tutorial template — runs once to
   completion, not restarted).
9. `k8s/airflow/{scheduler,apiserver,dag-processor,triggerer}-deployment.yaml`
   — one `Deployment` each, same image, distinct `command:`
   (`scheduler`/`api-server`/`dag-processor`/`triggerer`), the `AIRFLOW_DAGS_PATH`
   `hostPath` volume mounted read-only into each, resource requests/limits
   sized for a `kind` node. The scheduler Deployment additionally sets
   `serviceAccountName` to the dedicated SA from Milestone A.3.
10. `k8s/airflow/apiserver-service.yaml` — `ClusterIP` Service for the
    webserver UI; `kubectl port-forward` for local access initially (ingress
    under `api.localtest.me`-style hostname is a later/optional nicety, not
    needed to validate the pipeline).

## Milestone C — validate with one real job (bridge step before real DAGs)

11. Bring-up order: `make kind-up` (picks up the new `extraMount`) →
    `make bootstrap` (namespaces incl. `airflow`, Kustomization) → apply
    `k8s/airflow/*` in dependency order (RBAC → ConfigMap/Secret →
    `airflow-init` Job, wait for completion → the four Deployments) → confirm
    all pods `Running`/`Ready`.
12. **One throwaway bridge DAG**: a single `KubernetesPodOperator` task
    launching the exact image/command/args from `k8s/jobs/label-backfill.yaml`
    as a Pod in `monitoring`. Confirms: the scheduler's RBAC actually permits
    Pod creation, the Airflow UI/logs correctly reflect the launched Pod's
    status, and the `ghcr-pull` secret / volume mounts the real job manifest
    needs are carried through correctly via the operator's parameters. Delete
    this DAG once it's proven — it's a connectivity check, not a real pipeline
    task.
13. Document the full bring-up/teardown flow — fold into `k8s/README.md`
    alongside the existing `k8s`/jobs instructions (one README, not a second
    one, unless it grows unwieldy).

## Milestone D — real DAGs

14. **DAG 1 (weekly monitoring)** — `label_backfill → {run_quality_report,
    run_drift_report} (parallel) → branch (alert vs. no-op)`, each job task a
    `KubernetesPodOperator` against the corresponding `k8s/jobs/*.yaml`
    image/command/args, the branch/trigger-rule shape already practiced in
    the sandbox's Exercise 6. This finally resolves the open decision in
    `kubernetes-plan.md` Milestone 2B / `airflow-terraform-overview.md`
    (K8s `CronJob` vs. Airflow DAG for weekly scheduling) in favor of Airflow
    — the jobs stay plain `Job` manifests, parameterized/launched by the DAG.
15. **DAG 2 (promotion)** — blocked on the prerequisites already tracked in
    `airflow-terraform-overview.md` (`@champion` alias resolution in
    `api/predictor.py`, the `benchmark_quality` table). Do not start this
    milestone until those land independently of Airflow work.

---

## Verification

- `kubectl get pods -n airflow` — all four components `Running`, `airflow-init`
  Job `Completed`.
- Airflow UI reachable via port-forward; DAG processor picks up DAG files from
  the `hostPath` mount without a pod restart (confirms the mount is live, not
  a one-time copy).
- Bridge DAG (Milestone C.12) successfully launches, completes, and reports
  status for a real `k8s/jobs/label-backfill.yaml`-equivalent Pod in
  `monitoring`.
- DAG 1 run end-to-end: rows/artifacts land in the external Postgres/MLflow
  exactly as they do when the same jobs are run manually via
  `kubectl apply -f jobs/...` today.

## Open decisions (explicitly deferred, not resolved now)

- **Cloud-phase DAG delivery.** `hostPath` has no cloud equivalent — decide
  between baking DAGs into the custom image (redeploy per DAG change, matches
  this project's existing immutable-image CD pattern) and a git-sync sidecar
  (standard production pattern, one more moving part) once the Terraform
  phase is actually reached.
- **RBAC scope.** Whether the scheduler's `Role` should also cover the `api`
  namespace now or only when a DAG actually needs to launch an api-image job.
- **Ingress for the Airflow UI** vs. port-forward-only for local kind use.
- **Image privacy.** Whether the `docker/services/airflow` image is public or
  private on GHCR (private needs `ghcr-pull` wired into the new `airflow`
  namespace too, same as `api`/`monitoring`).

## Deferred (recorded, not built now)

- **Helm chart migration** — plain manifests first, same philosophy as
  `k8s/`'s Phase 2; revisit if manifest duplication across the four
  components becomes painful.
- **`KubernetesExecutor`** — only pays off with real multi-node/parallel task
  scaling; `LocalExecutor` is correct for this project's actual DAG volume.
  Revisit if/when DAG 2's dynamic fan-out (per-candidate scoring) becomes
  large enough that running every task as a scheduler subprocess becomes a
  bottleneck.
- **Terraform-provisioned managed metadata DB** — the cloud phase already
  covers lifting Postgres to a managed service generally
  (`airflow-terraform-overview.md`, Part 2); Airflow's `airflow` database
  rides along with that move, no separate plan needed.
