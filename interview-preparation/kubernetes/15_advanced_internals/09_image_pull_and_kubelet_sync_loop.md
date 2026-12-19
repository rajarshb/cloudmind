[← Back to index](../README.md)

# 15.9 Image pull and kubelet sync loop

**Plain-English summary:** the kubelet runs a **sync loop** per Pod: ensure the sandbox and network exist, pull images if missing, start init containers in order, then app containers, run probes, and report status. A separate component, **PLEG** (Pod Lifecycle Event Generator), regularly asks the runtime "what's the state of all containers?"; if that takes too long, the kubelet reports *PLEG is not healthy* and the node flaps to NotReady: a sign the runtime or disk is overloaded.

```mermaid
flowchart TD
  W["kubelet watches pods for this node"] --> SL["SyncPod loop"]
  SL --> SB["Create or verify sandbox: pause container and CNI"]
  SB --> IP{"Image present?"}
  IP -->|"no"| PULL["Pull via CRI with imagePullSecrets or node credentials"] --> CRT["Create and start init containers in order"]
  IP -->|"yes"| CRT
  CRT --> APPC["Start app containers, run startup, liveness, readiness probes"]
  APPC --> STAT["Report status to apiserver"]
  PLEG["PLEG relists runtime state"] --> SL
  PLEG -.->|"relist too slow: PLEG is not healthy, node flaps NotReady"| NR["NotReady"]
```

---

[← Previous: 15.8 `kubectl exec` and `port-forward` path](../15_advanced_internals/08_kubectl_exec_and_port_forward_path.md) | [Index](../README.md) | [Next: 15.10 Request path from the internet to a database call (whole-system view) →](../15_advanced_internals/10_request_path_from_the_internet_to_a_database.md)
