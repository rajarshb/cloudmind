[← Back to index](../README.md)

# 6.4 Taints & tolerations (repel pods from nodes)

## Understanding taints and tolerations (plain English)

**The problem:** affinity lets a *Pod* choose nodes, but sometimes the *node* should say: "stay away unless you're special" (GPU machines are expensive; control-plane nodes should not run apps; a node may be misbehaving).

- A **taint** is a "keep out" sign placed on a **node**: `dedicated=gpu:NoSchedule`.
- A **toleration** is a permission slip on a **Pod**: "I'm allowed past that sign."

> **Analogy: a VIP lounge with a rope.** The taint is the rope across the lounge entrance. A toleration is the VIP pass. A VIP pass lets you *enter*; it does not force you to go there.

**The three effects:**
| Effect | Meaning |
|---|---|
| `NoSchedule` | New Pods without the toleration won't be scheduled here |
| `PreferNoSchedule` | Try to avoid, but allowed if necessary |
| `NoExecute` | Also **evicts running Pods** that don't tolerate it (optionally after `tolerationSeconds`) |

**Crucial subtlety:** a toleration only *allows* a Pod onto a tainted node; it does **not attract** it. To *dedicate* a node pool to a workload you need **both**: a taint (keep others out) **and** a nodeSelector/affinity on the Pod (pull it in).

**Built-in taints:** Kubernetes itself taints nodes automatically, e.g., `node.kubernetes.io/not-ready` and `unreachable` (node trouble), `memory-pressure`, `disk-pressure`. Pods get a default 300-second toleration for not-ready/unreachable, which is why Pods linger ~5 minutes on a dead node before being evicted.


**Diagram: Taint and toleration decision**

```mermaid
flowchart TD
  P["Pod"] --> T{"Node has a taint?"}
  T -->|"no"| OK["Schedulable"]
  T -->|"yes"| TOL{"Pod tolerates it?"}
  TOL -->|"yes"| OK2["Allowed but not attracted: add nodeSelector or affinity to dedicate the node"]
  TOL -->|"no and NoSchedule"| NO["Not scheduled"]
  TOL -->|"no and NoExecute"| EV["Already running pod is evicted"]
```

```bash
kubectl taint nodes gpu-1 dedicated=gpu:NoSchedule
```
| Effect | Behavior |
|---|---|
| `NoSchedule` | New pods without toleration not scheduled |
| `PreferNoSchedule` | Soft version |
| `NoExecute` | Also **evicts** running pods without toleration (optionally after `tolerationSeconds`) |
```yaml
tolerations:
- {key: dedicated, operator: Equal, value: gpu, effect: NoSchedule}
- {key: node.kubernetes.io/not-ready, operator: Exists, effect: NoExecute, tolerationSeconds: 60}
```
**A toleration only *allows* scheduling on a tainted node; it doesn't *attract* the pod.** To dedicate nodes: taint + toleration **and** nodeSelector/affinity. Built-in taints: `node.kubernetes.io/{not-ready, unreachable, memory-pressure, disk-pressure, pid-pressure, network-unavailable, unschedulable}`, `node-role.kubernetes.io/control-plane:NoSchedule`.

---

[← Previous: 6.3 Pod affinity / anti-affinity](../06_scheduling/03_pod_affinity_anti_affinity.md) | [Index](../README.md) | [Next: 6.5 Topology spread constraints (the modern HA tool) →](../06_scheduling/05_topology_spread_constraints_the_modern_ha_tool.md)
