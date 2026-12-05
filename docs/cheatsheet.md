# Cheatsheet: Kubernetes (kind) + Airflow

Commands used most often with this project's local cluster. Names match this repo:
the cluster is `image-classifier`, and the namespaces are `api`, `monitoring` and `airflow`.
Commands work in both PowerShell and Git Bash unless marked otherwise.

`make` targets run from `k8s/`. `kubectl apply -f <path>` paths below are relative to `k8s/`.

---

## 1. Cluster lifecycle

```bash
make kind-up              # create the cluster (needs Docker Desktop running)
make bootstrap            # addons + namespaces + configs/secrets/external services (pulls api image from GHCR)
make bootstrap-dev        # same, but builds the local api image and loads it into kind
make airflow-up           # airflow-init Job -> wait for it -> Airflow Deployments, Service, Ingress
make kind-down            # delete the cluster
```

- `kind-down` deletes everything in the cluster. Postgres, MLflow, the `airflow` database and
  `airflow/logs/` live outside the cluster and survive it.
- Each `kind-up` starts with an empty image store, so run `bootstrap-dev` again if you need a
  local, unpushed api image.
- `extraMounts` in `kind-cluster.yaml` only apply at `kind-up`. After changing them, run
  `kind-down` and then `kind-up`.

```bash
kind get clusters                                         # is the cluster there?
kubectl config current-context                            # should be kind-image-classifier
kind load docker-image <image:tag> --name image-classifier  # push a local image into the node
```

---

## 2. Looking around

```bash
kubectl get pods -A                          # every pod in every namespace
kubectl get all -n airflow                   # pods, deployments, replicasets, services in one namespace
kubectl get pods -n airflow -w               # watch pods change live (Ctrl+C to stop)
kubectl get pods -n airflow -o wide          # plus node and pod IP
kubectl get deploy,svc,ingress -n api
kubectl get events -n airflow --sort-by=.lastTimestamp   # most recent events last
kubectl describe pod <pod> -n airflow        # probes, mounts, restart reasons, events at the bottom
kubectl describe deploy airflow-scheduler -n airflow
kubectl get pod <pod> -n airflow -o yaml     # full live spec + status
```

Set a default namespace so you can drop `-n`:

```bash
kubectl config set-context --current --namespace=airflow
```

Resource usage (needs metrics-server, installed by `make bootstrap`):

```bash
kubectl top nodes
kubectl top pods -n airflow
```

---

## 3. Logs and getting inside a pod

```bash
kubectl logs deploy/airflow-scheduler -n airflow          # picks one pod of the Deployment
kubectl logs -f deploy/airflow-scheduler -n airflow       # follow (tail -f)
kubectl logs --tail=100 deploy/airflow-api -n airflow     # only the last 100 lines
kubectl logs --since=10m deploy/api-deployment -n api     # only the last 10 minutes
kubectl logs --previous <pod> -n airflow                  # logs of the crashed/restarted container
kubectl logs -l app=airflow-triggerer -n airflow          # by label
kubectl logs job/<job-name> -n monitoring                 # a Job's pod

kubectl exec -it deploy/airflow-scheduler -n airflow -- bash   # shell inside the pod
kubectl exec deploy/airflow-scheduler -n airflow -- ls /opt/airflow/dags   # one-off command
```

When a pod restarts, `kubectl logs` shows only the new container. Use `--previous` to see
why the last one died.

---

## 4. API serving (`api` namespace)

```bash
kubectl apply -f api/                                      # Deployment + Service + HPA + Ingress
kubectl get hpa -n api                                     # TARGETS shows <unknown> until metrics-server reports
kubectl port-forward -n api svc/api-service 8000:8000      # alternative to the ingress
curl.exe http://api.localtest.me/health
curl.exe http://api.localtest.me/model
```

Rolling out a different model:

```bash
# 1. edit API_MODEL_NAME in config/api-configs.yaml
kubectl apply -k .
kubectl rollout restart deployment/api-deployment -n api
kubectl rollout status  deployment/api-deployment -n api   # waits until the new pods are Ready
```

```bash
kubectl rollout history deployment/api-deployment -n api
kubectl rollout undo    deployment/api-deployment -n api   # back to the previous revision
kubectl scale deployment/api-deployment -n api --replicas=2  # the HPA will override this
```

`rollout undo` reverts the pod template only. If you changed `API_MODEL_NAME` in the
ConfigMap, revert it there too, or the rolled-back pods still load the new model.

Generate traffic:

```bash
make simulate-internal          # from a pod inside the cluster
make simulate-internal-clean    # remove the debug pod afterwards
make simulate-external          # from the host through the ingress
```

---

## 5. Batch Jobs (`monitoring` and `api` namespaces)

Jobs are immutable: delete one before re-applying it.

```bash
kubectl apply  -f jobs/label-backfill.yaml
kubectl get jobs -n monitoring
kubectl wait --for=condition=complete job/label-backfill -n monitoring --timeout=600s
kubectl logs -f job/label-backfill -n monitoring
kubectl delete -f jobs/label-backfill.yaml          # before re-running

kubectl get pods -n monitoring -l job-name=label-backfill   # the Job's pod(s)
kubectl describe job label-backfill -n monitoring           # retries, failure reason
```

Available Jobs: `register-benchmark`, `label-backfill`, `drift-report`, `quality-report`
(in `monitoring`), and `compute-references` (in `api`).

Jobs with `ttlSecondsAfterFinished` delete themselves, together with their pod and its logs,
a few minutes after they finish. Read failure logs promptly.

---

## 6. Config, secrets, RBAC

```bash
kubectl apply -k .                                   # re-apply ConfigMaps, Secrets, ExternalName Services
kubectl get cm airflow-config -n airflow -o yaml
kubectl get secret -n airflow                        # names only
```

Read one secret value:

```bash
# Git Bash
kubectl get secret airflow-init-secret -n airflow -o jsonpath="{.data._AIRFLOW_WWW_USER_USERNAME}" | base64 -d
```

```powershell
# PowerShell
[Text.Encoding]::UTF8.GetString([Convert]::FromBase64String((kubectl get secret airflow-init-secret -n airflow -o jsonpath="{.data._AIRFLOW_WWW_USER_USERNAME}")))
```

Pods read env from ConfigMaps and Secrets only at startup. After changing one, restart the
Deployment with `kubectl rollout restart deployment/<name> -n <ns>`.

Check what the Airflow scheduler is allowed to do:

```bash
kubectl auth can-i create jobs -n monitoring --as=system:serviceaccount:airflow:airflow-scheduler
kubectl auth can-i patch deployments -n api --as=system:serviceaccount:airflow:airflow-scheduler
kubectl auth can-i --list -n monitoring --as=system:serviceaccount:airflow:airflow-scheduler
```

---

## 7. Debugging recipes

| Symptom | First command | Usual cause |
|---|---|---|
| `Pending` | `kubectl describe pod <pod>`, then read Events | Not enough CPU/memory for the requests, or a missing volume or host path |
| `ImagePullBackOff` | `kubectl describe pod <pod>` | Wrong tag, private GHCR image without `ghcr-pull`, or local image not `kind load`ed |
| `CrashLoopBackOff` | `kubectl logs --previous <pod>` | The app exits at startup: bad config, DB unreachable |
| `Running` but `0/1` Ready | `kubectl describe pod <pod>`, then check probe lines in Events | Probe failing or timing out (the exec probe default `timeoutSeconds` is 1s) |
| `CreateContainerConfigError` | `kubectl describe pod <pod>` | A referenced ConfigMap or Secret doesn't exist in that namespace |
| Service gives no response | `kubectl get endpoints <svc> -n <ns>` | No Ready pods match the Service selector |

Can pods reach Postgres and MLflow on the host?

```bash
kubectl run -it --rm netcheck -n api --image=busybox --restart=Never -- sh -c "nc -zv host.docker.internal 5432; nc -zv host.docker.internal 5000"
```

---

## 8. Airflow

### Access

- UI: http://airflow.localtest.me, or `kubectl port-forward -n airflow svc/airflow-apiservice 8080:8080`
  and then http://localhost:8080
- Login: the `_AIRFLOW_WWW_USER_*` values in `airflow-init-secret` (see section 6)
- Health: `curl.exe http://airflow.localtest.me/api/v2/monitor/health` (metadatabase,
  scheduler, triggerer, dag-processor)

### Components

```bash
kubectl get pods -n airflow
kubectl logs -f deploy/airflow-scheduler     -n airflow   # task execution, scheduling decisions
kubectl logs -f deploy/airflow-dag-processor -n airflow   # DAG parsing; import errors show here
kubectl logs -f deploy/airflow-api           -n airflow   # UI / REST API
kubectl logs -f deploy/airflow-triggerer     -n airflow   # deferrable operators and sensors
kubectl logs job/airflow-init -n airflow                  # DB migration + admin user creation

kubectl rollout restart deployment -n airflow             # restart all four, e.g. after a config change
```

### Airflow CLI (run inside the scheduler pod)

Every command below starts with `kubectl exec deploy/airflow-scheduler -n airflow --`,
for example:

```bash
kubectl exec deploy/airflow-scheduler -n airflow -- airflow dags list
```

Optional PowerShell profile shortcut, so you can type `af dags list`:

```powershell
function af { kubectl exec deploy/airflow-scheduler -n airflow -- airflow @args }
```

| Purpose | Command (after `airflow`) |
|---|---|
| List DAGs | `dags list` |
| Why a DAG isn't showing up | `dags list-import-errors` |
| Re-parse DAG files now | `dags reserialize` |
| Unpause or pause a DAG | `dags unpause <dag_id>` / `dags pause <dag_id>` |
| Trigger a run | `dags trigger <dag_id>` |
| Trigger with parameters | `dags trigger <dag_id> -c '{"window_days": 14}'` |
| List runs | `dags list-runs <dag_id>` |
| State of one run | `dags state <dag_id> <run_id>` |
| Task states in a run | `tasks states-for-dag-run <dag_id> <run_id>` |
| List a DAG's tasks | `tasks list <dag_id>` |
| Run one task without the scheduler | `tasks test <dag_id> <task_id>` |
| Run a whole DAG once, in-process | `dags test <dag_id>` |
| Delete a DAG's history | `dags delete <dag_id> -y` |
| Components alive? | `jobs check --job-type SchedulerJob` (also `TriggererJob`, `DagProcessorJob`) |
| Metadata DB reachable? | `db check` |
| Effective config value | `config get-value core executor` |
| Installed providers | `providers list` |
| Connections / variables | `connections list` / `variables list` |

Notes:
- New DAGs start **paused** (`DAGS_ARE_PAUSED_AT_CREATION=true`). Unpause before triggering.
- The DAG processor scans for **new** files every 300s. Edits to existing files are picked up
  sooner. Run `dags reserialize` to skip the wait.
- `tasks test` and `dags test` don't record state in the scheduler, but a
  `KubernetesJobOperator` task still creates a **real** Job in `monitoring`.

### Task logs

- In the UI: open the DAG, then the run, then the task, then **Logs**.
- On the host (`airflow/logs` is mounted into the pods):
  `airflow/logs/dag_id=<dag>/run_id=<run>/task_id=<task>/attempt=<n>.log`

### Jobs launched by DAGs

A `KubernetesJobOperator` task creates a normal Job in the target namespace, so the
section 5 commands apply:

```bash
kubectl get jobs -n monitoring
kubectl get pods -n monitoring -w
kubectl logs -f job/<job-name> -n monitoring
```

When a task fails, check both places: the Airflow task log shows what the operator saw, and
`kubectl describe job` and `kubectl logs` show what happened inside the Job.
