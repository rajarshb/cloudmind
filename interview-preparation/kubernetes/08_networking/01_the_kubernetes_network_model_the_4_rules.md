[← Back to index](../README.md)

# 8.1 The Kubernetes network model (the 4 rules)

## Understanding the Kubernetes network model (plain English)

Kubernetes does not build a network itself. It **defines rules** that any network must follow, and a **CNI plug-in** implements them. The rules, with plain meaning:
1. **Every Pod has its own IP address.** (Not shared with the node, unlike a plain Docker setup with port juggling.)
2. **Any Pod can reach any other Pod directly using that IP, without NAT**, even on a different node. "Without NAT" means: when Pod B receives a packet, the source address it sees is Pod A's **real** IP, not a translated one.
3. **Agents on a node** (kubelet) can reach all Pods on that node.

**Why "no NAT" matters:** it makes networking *simple for applications*: a Pod's IP is the same from every point of view. Software doesn't have to know about translation tricks.

**The four different communication problems, each solved by a different mechanism:**
| # | Problem | Solved by |
|---|---|---|
| 1 | Container ↔ container **in the same Pod** | They share one network namespace: use `localhost` |
| 2 | **Pod ↔ Pod** (same or different node) | The **CNI plug-in** (veth, bridge/routes, overlay/BGP/eBPF) |
| 3 | **Pod ↔ Service** (stable virtual IP) | **kube-proxy / eBPF**: rewrites the virtual IP to a real Pod IP (DNAT) |
| 4 | **Outside world ↔ cluster** | NodePort, LoadBalancer, Ingress / Gateway |


**Diagram: Four communication problems**

```mermaid
flowchart LR
  A["Container A"] -->|"1 same Pod: localhost"| B["Container B"]
  P1["Pod"] -->|"2 Pod to Pod: CNI"| P2["Pod"]
  P3["Pod"] -->|"3 Pod to Service: kube-proxy or eBPF DNAT"| SV["Service ClusterIP"] --> P4["Pod"]
  EXT["External client"] -->|"4 NodePort, LB, Ingress, Gateway"| SV2["Service"]
```

1. Every **Pod gets its own IP**.
2. **All Pods can talk to all other Pods without NAT** (pod IP seen by receiver = real sender pod IP), regardless of node.
3. **Agents on a node** (kubelet, daemons) can talk to all pods on that node.
4. Pods in the host network namespace (`hostNetwork: true`) can reach all pods without NAT.

Kubernetes **defines** the model; a **CNI plugin implements** it. Four distinct communication problems:
```
 (1) container ↔ container in same Pod   → localhost (shared netns)
 (2) Pod ↔ Pod (same node, different node)→ CNI (veth, bridge/routes, overlay/BGP/eBPF)
 (3) Pod ↔ Service                       → kube-proxy / eBPF (virtual IP → DNAT to a pod IP)
 (4) External ↔ Service                  → NodePort / LoadBalancer / Ingress / Gateway
```

---

[← Previous: Part 8 Overview](../08_networking/00_overview.md) | [Index](../README.md) | [Next: 8.2 Linux networking building blocks (must know cold) →](../08_networking/02_linux_networking_building_blocks_must_know_cold.md)
