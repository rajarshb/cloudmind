[← Back to index](../README.md)

# 15.4 API Priority and Fairness (APF)

**Plain-English summary:** the API server can be overloaded by a misbehaving client (a buggy script listing all Pods in a loop). APF is a **traffic cop**: it classifies each request (who, what) into a priority level with its own queues and concurrency share, so one noisy client can't starve important system traffic (like node heartbeats and leader election). Excess requests receive HTTP **429 Too Many Requests**.

Protects the apiserver from noisy clients. Each request is classified by a **FlowSchema** into a **PriorityLevelConfiguration**, queued per flow with shuffle-sharding and fair queuing; overflow gets HTTP 429.
```mermaid
flowchart LR
  R["Incoming request"] --> FS["FlowSchema match: user, group, verb, resource"] --> PL["PriorityLevel: exempt, leader-election, workload-high, workload-low, global-default, catch-all"]
  PL --> Q["Queues per flow: shuffle sharding"] --> FQ["Fair queuing and concurrency limit"] --> EXE["Execute"]
  Q -->|"queue full"| R429["429 Too Many Requests with Retry-After"]
```
Debug: `kubectl get flowschemas,prioritylevelconfigurations`; metrics `apiserver_flowcontrol_rejected_requests_total`, `apiserver_flowcontrol_current_inqueue_requests`.

---

[← Previous: 15.3 Leader election with Leases](../15_advanced_internals/03_leader_election_with_leases.md) | [Index](../README.md) | [Next: 15.5 kubeadm cluster bootstrap →](../15_advanced_internals/05_kubeadm_cluster_bootstrap.md)
