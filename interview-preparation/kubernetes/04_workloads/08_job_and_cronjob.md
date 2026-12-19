[← Back to index](../README.md)

# 4.8 Job & CronJob

## Understanding Jobs and CronJobs (plain English)

**Problem:** not all work is "run forever." Some tasks must **run once to completion**: a database migration, a report, a batch computation. If you used a Deployment, Kubernetes would keep restarting the Pod after it successfully finished.

**Job:** runs Pods until a target number have **succeeded**, retrying failures up to `backoffLimit` times (with growing delay). Settings: `completions` (how many successes needed), `parallelism` (how many Pods at once), `activeDeadlineSeconds` (hard timeout), `ttlSecondsAfterFinished` (auto-cleanup). `restartPolicy` must be `Never` or `OnFailure`.

**CronJob:** creates a Job **on a schedule** using classic cron syntax: `"0 2 * * *"` = 02:00 every day (fields: minute, hour, day-of-month, month, day-of-week). `concurrencyPolicy` chooses what to do if the previous run is still going (`Allow`, `Forbid`, `Replace`). `timeZone` avoids surprises (otherwise the controller's time zone, usually UTC, is used).

> **Analogy:** a Deployment is a permanent employee. A **Job** is a contractor hired for one task and released when done. A **CronJob** is a contractor booked every night at 2 a.m.

**Watch out:** make jobs **idempotent** (running twice must be safe), because in rare cases a scheduled run may execute twice or be skipped. A CronJob that misses over 100 schedules (e.g., the controller was down) stops and needs attention.


**Diagram: Job lifecycle**

```mermaid
stateDiagram-v2
  [*] --> Active
  Active --> Active: pod fails, retry with backoff while under backoffLimit
  Active --> Complete: completions reached
  Active --> Failed: backoffLimit or activeDeadlineSeconds exceeded
  Complete --> [*]: ttlSecondsAfterFinished cleanup
  Failed --> [*]
```

**Diagram: CronJob creates Jobs**

```mermaid
flowchart LR
  CR["CronJob schedule + timeZone"] --> J["Job"] --> P["Pod"]
  CR -.->|"concurrencyPolicy Allow, Forbid or Replace"| J
  CR -.->|"startingDeadlineSeconds: missed runs skipped"| J
```

```yaml
apiVersion: batch/v1
kind: Job
metadata: {name: migrate}
spec:
  completions: 10                 # total successful pods needed
  parallelism: 3                  # concurrent pods
  completionMode: Indexed         # each pod gets JOB_COMPLETION_INDEX (0..9)
  backoffLimit: 4                 # retries before Failed (default 6); backoff 10s,20s,40s... cap 6m
  backoffLimitPerIndex: 1         # (Indexed) per-index retries
  activeDeadlineSeconds: 3600     # hard time limit
  ttlSecondsAfterFinished: 86400  # auto-cleanup
  podFailurePolicy:               # fine-grained: ignore disruptions, fail fast on app bug exit codes
    rules:
    - action: FailJob
      onExitCodes: {containerName: main, operator: In, values: [42]}
    - action: Ignore
      onPodConditions: [{type: DisruptionTarget}]
  template:
    spec:
      restartPolicy: Never        # Job requires Never or OnFailure
      containers: [{name: main, image: busybox, command: ["sh","-c","echo work"]}]
---
apiVersion: batch/v1
kind: CronJob
metadata: {name: nightly}
spec:
  schedule: "0 2 * * *"
  timeZone: "Asia/Kolkata"        # GA since 1.27; otherwise controller-manager's TZ (usually UTC)
  concurrencyPolicy: Forbid       # Allow | Forbid | Replace
  startingDeadlineSeconds: 300    # if missed by > this → skipped
  successfulJobsHistoryLimit: 3
  failedJobsHistoryLimit: 1
  jobTemplate:
    spec: {template: {spec: {restartPolicy: OnFailure, containers: [{name: j, image: busybox, command: ["date"]}]}}}
```
Gotcha: a CronJob that misses **>100** schedules since last run (e.g., controller down, or tiny `startingDeadlineSeconds` misconfig) stops scheduling with an error. Jobs must be **idempotent** (at-least-once; CronJob may rarely run twice or zero times).

---

[← Previous: 4.7 DaemonSet (one pod per (matching) node)](../04_workloads/07_daemonset_one_pod_per_matching_node.md) | [Index](../README.md) | [Next: 4.9 Services & Endpoints (preview; internals in Part 8) →](../04_workloads/09_services_and_endpoints_preview_internals_in.md)
