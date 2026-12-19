[← Back to index](../README.md)

# 4.4 Init containers, sidecars, ephemeral containers

**Diagram: Pod startup timeline (illustrative seconds)**

```mermaid
gantt
    title Pod startup timeline
    dateFormat X
    axisFormat %S
    section Startup
    Schedule and pull image            :a1, 0, 4
    Init container 1 wait for DB       :a2, after a1, 3
    Init container 2 run migration     :a3, after a2, 4
    App container starts               :a4, after a3, 2
    section Running
    Sidecar runs alongside the app     :a5, after a3, 16
    startupProbe until app is ready    :a6, after a4, 5
    Ready and receiving traffic        :crit, a7, after a6, 6
```


**Init containers.** *Helpers that run to completion, one after another, **before** the main containers start.* Use them for one-time setup: wait until the database is reachable, run a schema migration, download a file, set permissions on a volume. If an init container fails, the Pod retries it and the main app never starts.

**Sidecar containers.** *Helpers that run **alongside** the main container for the whole life of the Pod*: log shippers, proxies (service-mesh), config reloaders. Classic problem: a sidecar had no guaranteed start/stop order and could keep a Job from ever finishing. Newer Kubernetes (GA in 1.33) has "native sidecars": an init container marked `restartPolicy: Always` starts first, keeps running, and is stopped after the main container.

**Ephemeral containers.** *A temporary debug container you attach to an already-running Pod* with `kubectl debug`. Useful because production images are often minimal (no shell, no curl): you attach a toolbox image that **shares the Pod's namespaces** so you can inspect the live process.

**Common patterns:** *sidecar* (extend the main app), *ambassador* (proxy outbound connections), *adapter* (translate output, e.g., metrics format).

- **Init containers**: run sequentially to completion *before* app containers. Use for migrations, waiting for deps, fetching config, permission setup. Resource request for pod = max(largest init, sum of app).
- **Native sidecar containers** (init container with `restartPolicy: Always`): start before app, run alongside, **stop after app**, properly handled for Jobs (Job completes when main containers finish). GA in **1.33**. Solves the old problem of service-mesh proxies starting late or keeping Jobs alive.
- **Ephemeral containers** (`kubectl debug`): inject a debug container into a running pod (can't be removed, no resources/ports).
- **Multi-container patterns**: sidecar (logging/proxy), ambassador (outbound proxy), adapter (normalize metrics).

---

[← Previous: 4.3 Probes](../04_workloads/03_probes.md) | [Index](../README.md) | [Next: 4.5 ReplicaSet → Deployment →](../04_workloads/05_replicaset_deployment.md)
