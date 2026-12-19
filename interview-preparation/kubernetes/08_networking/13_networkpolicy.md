[← Back to index](../README.md)

# 8.13 NetworkPolicy

<p align="center">
  <img src="../assets/network_policy.svg" alt="Animated NetworkPolicy allowing and dropping traffic" width="900">
</p>
<p align="center"><sub><b>Animated:</b> NetworkPolicy: a firewall for Pods (allow-list)</sub></p>


## Understanding NetworkPolicy (plain English)

**The default is wide open.** In Kubernetes, *any Pod can talk to any other Pod* in the cluster. For security you want "the frontend may talk to the API, the API to the database, and nothing else." **NetworkPolicy** objects are **firewall rules for Pods**.

> **Analogy: a company with open offices and no locked doors.** NetworkPolicy adds locks and a guest list to each room.

**How it behaves:**
- It is an **allow-list**: you write what is *allowed*; there are no "deny" rules.
- A Pod with **no** policy selecting it is fully open.
- The moment **any** policy selects a Pod for a direction (ingress or egress), that direction becomes **deny by default**, and only traffic allowed by at least one policy gets through. Multiple policies **add up** (union).
- Rules identify peers by **Pod labels**, **namespace labels**, or **IP ranges**, plus ports.
- **Replies are automatic** (stateful).
- **It only works if your CNI enforces it.** With Flannel alone, the objects are accepted but **silently ignored**. Calico, Cilium, and others enforce them.

**Classic recipe:** (1) apply a **default-deny** for the namespace, (2) **allow DNS egress** to CoreDNS (forgetting this makes "everything time out" because names can't be resolved), (3) allow specific flows (frontend→API), (4) allow monitoring scrapes and ingress-controller traffic.

**Subtle trap:** under `from:`, a single list item containing both `namespaceSelector` and `podSelector` means **AND**; two separate items mean **OR**. Mixing them up opens far more than intended.

**Rollout advice:** introduce policies gradually, in audit/observe mode where available (Cilium, Calico), because a missing allow rule is a production outage.


**Diagram: NetworkPolicy evaluation**

```mermaid
flowchart TD
  T["Traffic to a pod"] --> S{"Any NetworkPolicy selects the pod for this direction?"}
  S -->|"no"| ALLOW["Allowed: default allow"]
  S -->|"yes"| M{"Matches an allow rule in ANY policy? union"}
  M -->|"yes"| ALLOW2["Allowed, replies automatic"]
  M -->|"no"| DENY["Dropped"]
  CNI["CNI must enforce policy: Flannel alone ignores NetworkPolicy"] -.-> S
```

- **Default: all pods can talk to all pods.** NetworkPolicy is **allow-list, additive**; once **any** policy selects a pod for a direction (Ingress/Egress), that direction becomes **default-deny** except what policies allow. **Enforced by the CNI**: with Flannel (no policy engine) policies are **silently ignored**.
- Selects pods by `podSelector`, peers by `podSelector`, `namespaceSelector`, `ipBlock`; ports/protocols (incl. `endPort` ranges). Stateful (reply traffic allowed automatically). No deny rules, no L7, no logging in core API (Cilium/Calico extend; AdminNetworkPolicy/BaselineAdminNetworkPolicy in `policy.networking.k8s.io` for cluster-admin-level guardrails).
```yaml
# 1. Default deny all ingress+egress in namespace
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: default-deny, namespace: prod}
spec: {podSelector: {}, policyTypes: [Ingress, Egress]}
---
# 2. Allow DNS egress (forgetting this is THE classic mistake → "everything times out")
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: allow-dns, namespace: prod}
spec:
  podSelector: {}
  policyTypes: [Egress]
  egress:
  - to: [{namespaceSelector: {matchLabels: {kubernetes.io/metadata.name: kube-system}}, podSelector: {matchLabels: {k8s-app: kube-dns}}}]
    ports: [{protocol: UDP, port: 53}, {protocol: TCP, port: 53}]
---
# 3. Allow web → api on 8080, from same namespace only
apiVersion: networking.k8s.io/v1
kind: NetworkPolicy
metadata: {name: api-from-web, namespace: prod}
spec:
  podSelector: {matchLabels: {app: api}}
  policyTypes: [Ingress]
  ingress:
  - from: [{podSelector: {matchLabels: {app: web}}}]
    ports: [{protocol: TCP, port: 8080}]
```
Subtle: `from: [{namespaceSelector: A, podSelector: B}]` in **one** list item = AND; two separate items = OR (very common bug). Policies apply to **pod IPs, after** Service DNAT on the source side (egress policy sees pod IP, not ClusterIP). `hostNetwork` pods and node-local traffic (kubelet probes) behave CNI-dependently.

---

[← Previous: 8.12 DNS in Kubernetes (CoreDNS), the #1 debugging topic](../08_networking/12_dns_in_kubernetes_coredns_the_1_debugging_topic.md) | [Index](../README.md) | [Next: 8.14 Network troubleshooting master flow →](../08_networking/14_network_troubleshooting_master_flow.md)
