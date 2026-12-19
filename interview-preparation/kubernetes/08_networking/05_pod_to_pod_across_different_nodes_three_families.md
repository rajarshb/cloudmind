[← Back to index](../README.md)

# 8.5 Pod-to-Pod across DIFFERENT nodes: three families

<p align="center">
  <img src="../assets/vxlan_cross_node.svg" alt="Animated cross-node packet wrapped in a VXLAN envelope" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Pod → Pod across nodes with an overlay (VXLAN)</sub></p>


## Understanding cross-node networking (plain English)

**The challenge:** Pod A (`10.244.1.2`, on Node 1) sends to Pod B (`10.244.2.5`, on Node 2). The physical network between the nodes knows the **node** addresses (`10.0.0.11`, `10.0.0.12`) but has **never heard of** `10.244.x.x`. How does the packet get there? There are three families of answers.

**(a) Overlay networking (VXLAN/IPIP): "put it in an envelope."**
Node 1 sees the destination `10.244.2.5` belongs to Node 2's Pod range. It **wraps** the whole original packet inside a new UDP packet addressed Node 1 → Node 2. The physical network happily carries it (it only sees node addresses). Node 2 **unwraps** it and delivers the original packet to Pod B. Pros: works on any network, no cooperation from network team. Cons: ~50 bytes overhead (MTU), CPU cost, harder to debug (use `tcpdump` on UDP 8472/4789), Pod IPs invisible to the underlay.

**(b) Native routing / BGP: "teach the network."**
No envelope. The nodes (or routers) simply **know routes** for each node's Pod range: "10.244.2.0/24 via 10.0.0.12." Routes are distributed by BGP (a routing protocol), cloud route tables, or static config. Pros: fastest and simplest packets, Pod IPs are real and visible. Cons: the underlay must carry those routes (on clouds, source/dest checks may need to be disabled).

**(c) Cloud-native VPC IPs (AWS VPC CNI, Azure CNI, GKE alias IPs): "Pods are first-class citizens of the cloud network."**
Pods receive **real addresses from the cloud network (VPC) itself**, usually by attaching extra IPs to the node's network interface. The cloud's native routing delivers packets; security groups can apply to Pods. **Limit:** the number of IPs per node interface caps Pods per node (e.g., ~29 on m5.large unless using prefix delegation), and subnets can run out of IPs.

**(d) eBPF dataplane (Cilium):** instead of iptables/routes everywhere, small kernel programs decide forwarding, load-balancing and policy, based on *identities* (derived from labels) rather than IPs. Fast and observable (Hubble); needs a modern kernel.

**How to choose?** A lot comes down to your environment: managed cloud → use the provider's recommended CNI (VPC CNI, Azure CNI, Dataplane V2); on-prem with network team → BGP/native routing; need rich policy and observability → Cilium; lab/simple → Flannel.


**Diagram: Cross-node VXLAN overlay**

```mermaid
sequenceDiagram
  participant A as Pod A 10.244.1.2
  participant N1 as Node1 10.0.0.11
  participant U as Underlay network
  participant N2 as Node2 10.0.0.12
  participant B as Pod B 10.244.2.5
  A->>N1: inner packet src 10.244.1.2 dst 10.244.2.5
  N1->>N1: route 10.244.2.0/24 via vxlan device, encapsulate
  N1->>U: outer src 10.0.0.11 dst 10.0.0.12, UDP 8472 or 4789, VXLAN VNI
  U->>N2: deliver
  N2->>N2: decapsulate, route to pod veth
  N2->>B: inner packet unchanged, no NAT
```


```
 Pod A 10.244.1.2 (Node1 10.0.0.11)  ───►  Pod B 10.244.2.5 (Node2 10.0.0.12)
```

## (a) Overlay: VXLAN (Flannel vxlan, Calico VXLAN, Cilium tunnel mode)
```
  Node1                                                           Node2
  Pod A ─► veth ─► [route: 10.244.2.0/24 via flannel.1/vxlan] ─► physical network ─► eth0
                      │                                            │
   inner: SRC 10.244.1.2 DST 10.244.2.5                            ▼ VTEP decapsulates
   outer: SRC 10.0.0.11  DST 10.0.0.12  UDP/8472 (or 4789) + VXLAN header (VNI)
   ┌─────────────┬────────────┬─────────┬────────────┬─────────────────────────┐
   │ Outer Eth   │ Outer IP   │ UDP     │ VXLAN hdr  │ Inner Eth|Inner IP|data │
   └─────────────┴────────────┴─────────┴────────────┴─────────────────────────┘
   Encapsulation overhead ≈ 50 bytes → pod MTU must be (node MTU − 50), e.g. 1450 for 1500.
   Pros: works on any L3 network.  Cons: CPU cost, MTU issues, harder to debug, no native pod-IP visibility to the underlay.
```
Flannel: node-local `flannel.1` VTEP; subnet leases from etcd/kube API; FDB entries map remote VTEP MAC → node IP. Calico IPIP (IP protocol 4, 20 B overhead) is another encapsulation option, "CrossSubnet" mode encapsulates only between subnets.

## (b) Routed / BGP (Calico BGP, Cilium native routing, kube-router)
```
  Node1 route table:  10.244.2.0/24 via 10.0.0.12 dev eth0     (learned via BGP or set by controller/cloud)
  Packet leaves Node1 with ORIGINAL pod IPs; no encapsulation.
  Requirement: underlay must route pod CIDRs (same L2 subnet with static routes, BGP peering with ToR switches, or cloud route tables).
  Pros: fastest, simple packet capture, pod IPs visible on network. Cons: needs underlay cooperation; source/dest check must be disabled on cloud VMs (AWS) unless using ENI IPs.
```

## (c) Cloud-native VPC IPs (AWS VPC CNI, Azure CNI, GKE VPC-native alias IPs)
```
  AWS VPC CNI: Pod gets a REAL VPC IP from a secondary IP (or prefix) on the node's ENI.
  Node: ENI(s) with N secondary IPs → ipamd (L-IPAM daemon, "aws-node" DaemonSet) warm pool
  Pod ↔ Pod anywhere in VPC: ordinary VPC routing, security groups (optionally per pod), no overlay.
  LIMIT: max pods per node ≈ ENIs × (IPs per ENI − 1) + 2 (e.g. m5.large: 3 ENIs × 10 IPs → 29 pods). 
         Mitigate with prefix delegation (/28 per slot → hundreds of pods) or custom networking.
  Also: VPC subnet IP exhaustion is a real outage cause → plan CIDRs / use secondary CIDR (100.64.0.0/10).
```

## (d) eBPF dataplane (Cilium)
Replaces iptables/kube-proxy with eBPF programs attached at **tc ingress/egress on the veth (lxc*) and the NIC**, plus **socket-level load balancing** (connect() hook rewrites service IP → pod IP before a packet exists), identity-based policy (labels → numeric security identity, not IPs), Hubble observability, optional transparent encryption (WireGuard/IPsec), ClusterMesh multi-cluster, Gateway API / ingress, bandwidth manager, BGP control plane. Requires modern kernel (5.10+ recommended).

## CNI comparison

**Diagram: Choosing a pod network dataplane**

```mermaid
flowchart TD
  Q["Choose pod network dataplane"] --> U{"Underlay can route pod CIDRs?"}
  U -->|"yes: BGP, cloud routes, same L2"| R["Native routing: fastest, pod IPs visible"]
  U -->|"no"| O["Overlay VXLAN or IPIP: works anywhere, about 50 byte MTU cost"]
  Q --> C{"Cloud VPC native IPs available?"}
  C -->|"yes"| V["VPC CNI, Azure CNI, GKE alias IPs: watch IP exhaustion and pods per node"]
  Q --> E{"Need L7 policy, kube-proxy replacement, flow visibility?"}
  E -->|"yes"| EB["eBPF: Cilium, kernel 5.10 or newer"]
```

| CNI | Dataplane | Policy | Notable |
|---|---|---|---|
| **Flannel** | VXLAN / host-gw | **None** (needs add-on) | Simplest; labs/small clusters |
| **Calico** | iptables / nftables / eBPF; IPIP/VXLAN/BGP/native | K8s NP + Calico NP (global, ordered, deny rules) | Mature; BGP; large installs |
| **Cilium** | eBPF | K8s NP + CiliumNP (L3-L7, DNS/FQDN) | kube-proxy replacement, Hubble, mesh |
| **AWS VPC CNI** | native VPC | NP via eBPF agent (newer) | EKS default; pod density limits |
| **Azure CNI / Overlay** | VNet / overlay | NP (Azure NPM / Cilium) | AKS |
| **Weave Net** | VXLAN/sleeve | NP | Project unmaintained; avoid for new |
| **Multus** | meta-CNI | – | Attach multiple interfaces (telco/SR-IOV) |

---

[← Previous: 8.4 Pod-to-Pod on the SAME node](../08_networking/04_pod_to_pod_on_the_same_node.md) | [Index](../README.md) | [Next: 8.6 Inspecting pod networking on a real node (hands-on) →](../08_networking/06_inspecting_pod_networking_on_a_real_node_hands.md)
