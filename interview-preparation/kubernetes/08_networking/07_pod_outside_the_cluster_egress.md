[← Back to index](../README.md)

# 8.7 Pod → outside the cluster (egress)

**In plain English:** Pod IPs are private; the internet doesn't know them. So when a Pod calls an external API, the **node rewrites the source address to its own IP** (SNAT/masquerade). The external server replies to the node, and conntrack remembers "this reply belongs to that Pod" and rewrites it back.

**Consequence:** the outside world sees the **node's (or NAT gateway's) IP**, not the Pod's. If a partner needs a fixed IP to allow-list you, use a **NAT gateway with a fixed address** or an **egress gateway** feature (Cilium/Calico/mesh).

**Failure to know:** many connections from many Pods to the same external IP/port through one node IP can exhaust the **source ports** available for NAT ("SNAT port exhaustion"), causing random timeouts. Mitigate with connection reuse and more NAT IPs.


**Diagram: Egress path with SNAT**

```mermaid
flowchart LR
  POD["Pod 10.244.1.2"] --> NODE["Node POSTROUTING: SNAT or MASQUERADE to node IP"] --> NAT["NAT gateway or node public IP"] --> NET["Internet"]
  NODE -.->|"conntrack reverses NAT on replies"| POD
  EG["Egress gateway for fixed source IPs: Cilium, Calico, mesh"] -.-> NAT
```

```
 Pod 10.244.1.2 ─► node ─► POSTROUTING: MASQUERADE/SNAT to node IP (ip-masq-agent / CNI) ─► internet
 • Return traffic matched by conntrack and reverse-NATed to the pod.
 • Remote services see the NODE IP (or NAT gateway IP), not pod IP → allow-listing is hard.
   Solutions: dedicated egress gateway nodes/IPs (Cilium Egress Gateway, Calico egress), NAT gateway with fixed EIP, 
   service mesh egress gateway.
 • With AWS VPC CNI: pod→internet is SNAT'd to the node's primary ENI IP by default (AWS_VPC_K8S_CNI_EXTERNALSNAT toggles).
 • Cluster-internal CIDRs (pod/service/node) are excluded from masquerade (ip-masq-agent nonMasqueradeCIDRs).
```

---

[← Previous: 8.6 Inspecting pod networking on a real node (hands-on)](../08_networking/06_inspecting_pod_networking_on_a_real_node_hands.md) | [Index](../README.md) | [Next: 8.8 Services: the virtual-IP abstraction →](../08_networking/08_services_the_virtual_ip_abstraction.md)
