[← Back to index](../README.md)

# 15.8 `kubectl exec` and `port-forward` path

**Plain-English summary:** when you `exec` into a Pod, your request goes to the **API server** (which checks RBAC for `pods/exec` and logs it), which forwards a streaming connection to the **kubelet** on the Pod's node, which asks the **runtime** to start the process inside the container's namespaces. That is why the permission is dangerous: it's remote code execution inside your workloads, and why it should be audited and limited in production.

```mermaid
sequenceDiagram
  participant U as kubectl
  participant API as apiserver
  participant K as kubelet 10250
  participant R as containerd CRI streaming
  participant C as Container namespaces
  U->>API: POST pods/exec, upgrade to WebSocket or SPDY
  API->>API: authenticate and authorize verb create on pods/exec, audit log
  API->>K: proxy stream over TLS
  K->>R: Exec request
  R->>C: runc exec joins namespaces, runs process
  C-->>U: stdin, stdout, stderr streamed back
```
Security takeaway: `pods/exec` equals code execution inside the workload, so restrict it in production and audit it.

---

[← Previous: 15.7 Helm release lifecycle](../15_advanced_internals/07_helm_release_lifecycle.md) | [Index](../README.md) | [Next: 15.9 Image pull and kubelet sync loop →](../15_advanced_internals/09_image_pull_and_kubelet_sync_loop.md)
