[← Back to index](../README.md)

# 11.1 Observability stack

**How the common stack fits together:** **Prometheus** *pulls* ("scrapes") metrics from endpoints every ~15-30 s and stores them; **kube-state-metrics** exposes the *state of Kubernetes objects* ("how many replicas are unavailable?"); **cAdvisor** (inside the kubelet) exposes container CPU/memory; **node-exporter** exposes machine metrics; **Alertmanager** routes alerts to on-call; **Grafana** draws dashboards. Logs are collected from each node by an agent (Fluent Bit/Vector) into Loki/Elasticsearch. Traces are emitted by apps via **OpenTelemetry** to Tempo/Jaeger.

**Frameworks for deciding *what* to watch:**
- **Golden signals:** Latency, Traffic, Errors, Saturation.
- **RED** (for services): Rate, Errors, Duration.
- **USE** (for resources): Utilization, Saturation, Errors.
**Alert on symptoms users feel** (error rate, latency), not on every cause (a single high CPU). Too many alerts cause **alert fatigue**.

**Memory metrics:** the number that matters for OOM kills is the **working set** (`container_memory_working_set_bytes`), not total usage including easily-reclaimed cache.


**Diagram: Observability architecture**

```mermaid
flowchart LR
  subgraph SRC["Sources"]
    KL["kubelet and cAdvisor"]
    KSM["kube-state-metrics"]
    NE["node-exporter"]
    APP["App metrics, traces, logs"]
  end
  KL --> PROM["Prometheus"]
  KSM --> PROM
  NE --> PROM
  APP --> PROM
  PROM --> AM["Alertmanager"] --> ONC["On-call"]
  PROM --> GR["Grafana"]
  PROM --> LT["Thanos or Mimir: long-term"]
  APP --> OTEL["OTel Collector"] --> TR["Tempo or Jaeger"]
  LOGS["stdout in /var/log/pods"] --> FB["Fluent Bit or Vector"] --> LK["Loki or Elasticsearch"]
```

```
 Metrics: kubelet/cAdvisor, kube-state-metrics (object state), node-exporter, apiserver/etcd/scheduler/CoreDNS metrics
          → Prometheus (scrape; ServiceMonitor/PodMonitor via Prometheus Operator) → Alertmanager → Grafana;
          long-term: Thanos / Mimir / VictoriaMetrics / Cortex
 Logs:    container stdout/stderr → /var/log/pods → Fluent Bit/Vector (DaemonSet) → Loki/Elasticsearch/cloud logging
 Traces:  OpenTelemetry SDK/Collector → Tempo/Jaeger/vendor
 Events:  kubectl get events (1 h TTL by default!) → export to long-term store (e.g., event exporter)
 Profiling/eBPF: Pixie, Parca, Cilium Hubble, Beyla
```
**Golden signals** (latency, traffic, errors, saturation), **RED** (Rate, Errors, Duration) for services, **USE** (Utilization, Saturation, Errors) for resources. SLI/SLO/error budgets → burn-rate alerts (multi-window multi-burn).

Essential alerts: pod CrashLooping, pod not ready for >X min, Deployment replicas mismatch, node NotReady, node pressure, PVC >85 %, CPU throttling >25 %, OOMKills, HPA maxed out, etcd leader changes / fsync latency / DB size, apiserver 5xx / latency / 429s, certificate expiry (<14 days), CoreDNS SERVFAIL rate, image pull failures, job failures, pending pods >5 min.

Key PromQL examples:
```promql
# CPU throttling ratio per container
sum by (namespace,pod,container)(rate(container_cpu_cfs_throttled_periods_total[5m]))
  / sum by (namespace,pod,container)(rate(container_cpu_cfs_periods_total[5m]))
# Restarts in last hour
increase(kube_pod_container_status_restarts_total[1h]) > 3
# Memory working set vs limit
container_memory_working_set_bytes / on(namespace,pod,container) kube_pod_container_resource_limits{resource="memory"}
# OOM kills
kube_pod_container_status_last_terminated_reason{reason="OOMKilled"} == 1
# apiserver p99 latency
histogram_quantile(0.99, sum by (le,verb)(rate(apiserver_request_duration_seconds_bucket{verb!~"WATCH|CONNECT"}[5m])))
```
Note: eviction/OOM decisions use **working set** (`container_memory_working_set_bytes`), not RSS or total usage incl. cache.

---

[← Previous: Part 11 Overview](../11_observability_troubleshooting/00_overview.md) | [Index](../README.md) | [Next: 11.2 The universal troubleshooting method →](../11_observability_troubleshooting/02_the_universal_troubleshooting_method.md)
