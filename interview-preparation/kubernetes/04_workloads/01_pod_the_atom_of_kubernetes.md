[← Back to index](../README.md)

# 4.1 Pod: the atom of Kubernetes

## Understanding Pods (plain English)

**What is a Pod?** The **smallest thing Kubernetes can run**. A Pod wraps **one or more containers** that are tightly coupled and must live together. Kubernetes never runs a bare container; it always runs a Pod.

**Why a Pod and not just a container?** Sometimes two processes need to be *very close*: a web app plus a log shipper, or an app plus a local proxy. A Pod guarantees containers in it:
- are placed on the **same node**,
- share **one IP address** and can talk over `localhost`,
- can share **volumes** (folders),
- start and stop together.

> **Analogy: roommates in one apartment.** They share an address (IP), a front door (network), and can leave notes on the shared fridge (volumes), but each has their own bedroom (own filesystem and process space).

**90% of Pods have exactly one container.** Add a second only when it truly is a helper for the first (sidecar pattern).

**Pods are disposable ("cattle, not pets").** A Pod is never "repaired." If it dies, a *controller* creates a new Pod with a *new name and new IP*. So: never depend on a Pod's IP or name, never store important data inside, and never create bare Pods in production (nothing would recreate them): always use a Deployment/StatefulSet/Job.

**The smallest possible Pod YAML**, read it line by line:
```yaml
apiVersion: v1            # Pods live in the core API group
kind: Pod                 # the object type
metadata:
  name: hello             # unique name within the namespace
  labels:
    app: hello            # a tag that Services/Deployments can select
spec:                     # desired state
  containers:             # list (note the dash)
  - name: app             # container name, used in `kubectl logs -c app`
    image: hello:1.0      # which image to run
    ports:
    - containerPort: 8000 # documentation: the port the app listens on
```
Create it with `kubectl apply -f pod.yaml`. The much longer template below shows the *production-grade* version, with every field explained after it.

A Pod = one or more containers that **share a network namespace (one IP, localhost between them), IPC namespace, UTS, and volumes**. Scheduled **together on one node**, live and die together. Pods are **ephemeral and replaceable**, never "repair" a pod; replace it.

```
 ┌──────────────────────────── POD (one IP: 10.244.1.7) ───────────────────────────┐
 │  ┌─────────────┐   (pause/sandbox container: owns the net namespace)            │
 │  │  pause      │                                                                │
 │  └─────────────┘                                                                │
 │  ┌─────────────┐  ┌─────────────┐   ┌───────────────┐                          │
 │  │ init ctr(s) │→ │  app ctr    │◄─►│ sidecar ctr   │  talk via localhost      │
 │  │ (run to end,│  │ :8080       │   │ (proxy/logger)│  share volumes           │
 │  │  in order)  │  └──────┬──────┘   └──────┬────────┘                          │
 │  └─────────────┘         └────volume───────┘                                   │
 └─────────────────────────────────────────────────────────────────────────────────┘
```

## Production-grade Pod spec template (annotated)

**How to read the big template above, field by field (in plain words):**
| Field | Meaning | Why you would set it |
|---|---|---|
| `serviceAccountName` | The identity this Pod uses when calling the Kubernetes API | Least-privilege access (see RBAC, Part 10) |
| `automountServiceAccountToken: false` | Don't put an API token file into the container | If your app never calls the API, don't hand it a key |
| `securityContext` (pod level) | Run as a non-root user, set file ownership, enable seccomp | Defense in depth |
| `terminationGracePeriodSeconds` | How long Kubernetes waits after SIGTERM before force-killing | Time for graceful shutdown |
| `initContainers` | Containers that must **finish** (in order) before the main app starts | Wait for a database, run migrations, fetch config |
| `image` pinned by digest | Exact immutable version | Reproducible, secure |
| `imagePullPolicy` | When to download the image (`Always`, `IfNotPresent`, `Never`) | Default is `Always` for `:latest`, else `IfNotPresent` |
| `command` / `args` | Override the image's ENTRYPOINT / CMD | Customize startup |
| `env` / `envFrom` | Environment variables (literal, from a Secret/ConfigMap, or from the Downward API) | Configuration |
| `resources.requests/limits` | Reserved vs maximum CPU/memory | Scheduling, fairness, stability (Part 5.4) |
| container `securityContext` | No privilege escalation, read-only root filesystem, drop all capabilities | Hardening |
| `startupProbe` / `readinessProbe` / `livenessProbe` | Health checks | Self-healing and safe traffic routing (§4.3) |
| `lifecycle.preStop` | A command run just before SIGTERM | Let load balancers drain (§4.2) |
| `volumeMounts` + `volumes` | Attach storage/config into the container | Files, scratch space, config |
| `topologySpreadConstraints`, `affinity`, `tolerations` | Placement rules | High availability (Part 6) |
| `restartPolicy` | What to do when a container exits: `Always` (default), `OnFailure`, `Never` | Services use Always; Jobs use Never/OnFailure |

```yaml
apiVersion: v1
kind: Pod
metadata:
  name: demo
  labels: {app: demo}
spec:
  serviceAccountName: demo-sa
  automountServiceAccountToken: false        # don't mount API token unless needed
  securityContext:                           # POD-level
    runAsNonRoot: true
    runAsUser: 10001
    runAsGroup: 10001
    fsGroup: 10001                           # volume ownership
    seccompProfile: {type: RuntimeDefault}
  terminationGracePeriodSeconds: 45          # default 30
  priorityClassName: high-priority
  initContainers:
  - name: wait-db
    image: busybox:1.36
    command: ["sh","-c","until nc -z db 5432; do sleep 2; done"]
  containers:
  - name: app
    image: registry.example.com/demo@sha256:abc123...     # pin by digest
    imagePullPolicy: IfNotPresent            # Always for :latest (default), IfNotPresent otherwise
    command: ["/app"]                        # overrides ENTRYPOINT
    args: ["--port=8080"]                    # overrides CMD
    ports: [{name: http, containerPort: 8080}]
    env:
    - {name: LOG_LEVEL, value: "info"}
    - name: POD_IP
      valueFrom: {fieldRef: {fieldPath: status.podIP}}      # Downward API
    - name: DB_PASSWORD
      valueFrom: {secretKeyRef: {name: db, key: password}}
    envFrom:
    - configMapRef: {name: app-config}
    resources:
      requests: {cpu: 250m, memory: 256Mi}
      limits:   {memory: 512Mi}              # (cpu limit optional; see §1.3)
    securityContext:                         # CONTAINER-level
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: true
      capabilities: {drop: ["ALL"]}
    startupProbe:   {httpGet: {path: /healthz, port: http}, failureThreshold: 30, periodSeconds: 5}
    readinessProbe: {httpGet: {path: /ready,   port: http}, periodSeconds: 5, failureThreshold: 3}
    livenessProbe:  {httpGet: {path: /healthz, port: http}, periodSeconds: 10, failureThreshold: 3}
    lifecycle:
      preStop: {exec: {command: ["sh","-c","sleep 10"]}}    # let LB/endpoints drain
    volumeMounts:
    - {name: tmp, mountPath: /tmp}
    - {name: cfg, mountPath: /etc/app, readOnly: true}
  volumes:
  - {name: tmp, emptyDir: {}}
  - {name: cfg, configMap: {name: app-config}}
  topologySpreadConstraints: []              # see Part 6
  affinity: {}                               # see Part 6
  tolerations: []
  dnsPolicy: ClusterFirst
  restartPolicy: Always                      # Always | OnFailure | Never
```

---

[← Previous: 3.6 Guided first lab: from Dockerfile to a scaled, self-healing, updated app](../03_kubectl_yaml_api/06_guided_first_lab_from_dockerfile_to_a_scaled.md) | [Index](../README.md) | [Next: 4.2 Pod lifecycle & phases →](../04_workloads/02_pod_lifecycle_and_phases.md)
