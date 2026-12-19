[← Back to index](../README.md)

# 8.4 Pod-to-Pod on the SAME node

<p align="center">
  <img src="../assets/pod_to_pod_same_node.svg" alt="Animated pod to pod on one node through veth pairs and a bridge" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Pod → Pod on the same node: veth cable + bridge</sub></p>


**Plain English:** two Pods on the same machine are connected, via their veth cables, to a common point on the host, and the host forwards packets between them. There are two designs:

- **Bridge model (Flannel, basic bridge):** both veth ends plug into one software switch (`cni0`). Pod A sends a packet to Pod B's IP; the bridge looks up B's MAC address and delivers it. It's pure layer-2 switching: no routing, no NAT, like two PCs on the same office switch.
- **Routed model (Calico, Cilium native):** no bridge. Each Pod's host-side veth has no IP; the host has a **/32 route per Pod** ("10.244.1.3 → veth cali-B"). When A sends to B, the packet enters the host via A's veth, the host's **routing table** forwards it out B's veth. Firewall/policy (iptables or eBPF) is enforced on those veths. Pod's default gateway is a dummy link-local address (169.254.1.1) that the host answers via ARP proxy.

Either way the application sees: "I sent to 10.244.1.3, it arrived, source was my real IP."


**Diagram: Bridge model, same node**

```mermaid
flowchart TB
  subgraph NODE["Node 1 10.0.0.11"]
    subgraph PA["Pod A netns"]
      EA["eth0 10.244.1.2"]
    end
    subgraph PB["Pod B netns"]
      EB["eth0 10.244.1.3"]
    end
    VA["vethA host side"]
    VB["vethB host side"]
    BR["cni0 bridge 10.244.1.1: L2 switch"]
    EA --- VA --- BR
    EB --- VB --- BR
    BR --> HOST["host IP stack and eth0"]
  end
```

**Diagram: Routed model (Calico, Cilium native), same node**

```mermaid
flowchart LR
  subgraph PA["Pod A netns"]
    EA["eth0 10.244.1.2/32, default via 169.254.1.1"]
  end
  subgraph PB["Pod B netns"]
    EB["eth0 10.244.1.3/32"]
  end
  EA --- V1["host veth cali-A, no IP"] --> RT["host routing table: one /32 route per pod"] --> V2["host veth cali-B"] --- EB
```


## Bridge model (Flannel, kubenet, bridge plugin)
```
 NODE 1 (10.0.0.11)
 ┌────────────────────────────────────────────────────────────────────┐
 │  Pod A netns               Pod B netns                             │
 │  ┌────────────────┐        ┌────────────────┐                      │
 │  │ eth0 10.244.1.2│        │ eth0 10.244.1.3│                      │
 │  └───────┬────────┘        └───────┬────────┘                      │
 │          │ veth pair               │ veth pair                     │
 │  ┌───────┴────────┐        ┌───────┴────────┐                      │
 │  │   vethA        │        │   vethB        │   (host netns)       │
 │  └───────┬────────┘        └───────┬────────┘                      │
 │          └──────────┬──────────────┘                               │
 │               ┌─────┴──────┐ cni0 bridge 10.244.1.1/24 (L2 switch) │
 │               └─────┬──────┘                                       │
 │                     │ host IP stack / routes                       │
 │                 eth0 10.0.0.11                                     │
 └────────────────────────────────────────────────────────────────────┘
 A → B: eth0(A) → vethA → cni0 (MAC lookup) → vethB → eth0(B). Pure L2, no NAT, no routing.
```

## Routed model (Calico, Cilium native routing: no bridge)
```
 Pod netns:  eth0 10.244.1.2/32   default via 169.254.1.1 dev eth0 (Calico link-local gateway)
             (static ARP / proxy-ARP: host veth answers ARP for the gateway with its own MAC)
 Host:       cali1234abcd  (veth host side, no IP)
             ip route: 10.244.1.2 dev cali1234abcd scope link   ← one /32 route PER POD
 Packet A→B on same node: eth0(A) → host veth → host routing table → B's veth → eth0(B).
 Policy enforced in iptables (Calico) or eBPF programs on the veth (Cilium).
```

---

[← Previous: 8.3 What happens when a Pod is created: the CNI flow](../08_networking/03_what_happens_when_a_pod_is_created_the_cni_flow.md) | [Index](../README.md) | [Next: 8.5 Pod-to-Pod across DIFFERENT nodes: three families →](../08_networking/05_pod_to_pod_across_different_nodes_three_families.md)
