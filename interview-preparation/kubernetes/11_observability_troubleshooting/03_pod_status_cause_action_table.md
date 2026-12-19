[← Back to index](../README.md)

# 11.3 Pod status → cause → action table

**How to read this table:** start from the status you see in `kubectl get pods`, then run the first command listed. 90% of cases are answered by `kubectl describe pod` (Events section at the bottom) and `kubectl logs --previous`. Remember: `CrashLoopBackOff` is a *symptom*; the cause is in the exit code and logs (137 = killed, usually OOM; 1 = app error; 127 = command not found).


**Diagram: Pod status triage tree**

```mermaid
flowchart TD
  P["Pod unhealthy"] --> S{"Status"}
  S -->|"Pending"| A["describe pod events: resources, taints, affinity, PVC, quota"]
  S -->|"ContainerCreating"| B["FailedMount, CNI sandbox failure, image pull, missing ConfigMap or Secret"]
  S -->|"ImagePullBackOff"| C["tag, registry auth, rate limit, network, architecture"]
  S -->|"CrashLoopBackOff"| D["logs --previous and exit code: 137 OOM, 1 app error, 127 command not found"]
  S -->|"Running but not Ready"| E["readiness probe failing"]
  S -->|"Evicted"| F["node pressure: memory, disk, inodes, PID"]
  S -->|"Terminating forever"| G["finalizers, volume unmount, dead node"]
```

| Status / symptom | Typical causes | First commands / fix |
|---|---|---|
| `Pending` | Unschedulable (resources, taints, affinity, PVC), quota | `describe pod` Events; `kubectl get nodes`; `describe node` Allocated |
| `ContainerCreating` (long) | Image pulling, CNI failure, volume attach/mount, missing ConfigMap/Secret | Events: `FailedMount`, `FailedCreatePodSandBox`; check CNI pods, CSI |
| `ImagePullBackOff` / `ErrImagePull` | Wrong image/tag, auth (imagePullSecret/IAM), registry rate limits (Docker Hub), network/DNS to registry, arch mismatch | Events; `crictl pull` on node; check secret `kubernetes.io/dockerconfigjson` |
| `CrashLoopBackOff` | App crash, bad config/env, missing dependency, OOMKilled, bad command, failing liveness | `logs --previous`; `describe` → Last State/Exit Code/Reason |
| `CreateContainerConfigError` | Referenced ConfigMap/Secret/key missing | `describe pod` |
| `OOMKilled` (137) | memory limit too low / leak / JVM heap > limit / page cache + tmpfs counted | Raise limit/fix leak; JVM `-XX:MaxRAMPercentage=75`; check `emptyDir Memory` |
| `Evicted` | Node pressure (memory/disk/inodes/PID) | `describe node` conditions; clean logs/images; add capacity; fix BestEffort pods |
| `Terminating` forever | Finalizers, volume unmount hang, node down, kubelet dead, process in D state, preStop hang | `kubectl get pod -o yaml` finalizers; `--grace-period=0 --force` (last resort; StatefulSet risk of split-brain) |
| `Running` but not Ready | Readiness failing | `describe` → probe failure message; hit endpoint manually |
| `Error` / `Completed` unexpected | Job/command exits | logs, exit code |
| Node `NotReady` | kubelet down, runtime down, CNI not initialized, network partition, resource exhaustion, cert expiry | `systemctl status kubelet containerd`; `journalctl -u kubelet -n 200`; `describe node` conditions/events |
| Deployment stuck | `ProgressDeadlineExceeded`, quota, readiness, PDB/maxUnavailable math | `rollout status`, `describe rs` |
| 5xx during deploy | no preStop/readiness gating/connection draining | See §4.2 |
| Intermittent latency | CPU throttling, noisy neighbor, DNS, conntrack, GC pauses, cross-AZ, retries storms | metrics §11.1 |

---

[← Previous: 11.2 The universal troubleshooting method](../11_observability_troubleshooting/02_the_universal_troubleshooting_method.md) | [Index](../README.md) | [Next: 11.4 Node-level debugging →](../11_observability_troubleshooting/04_node_level_debugging.md)
