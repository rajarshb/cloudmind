[← Back to index](../README.md)

# 8.9 kube-proxy modes and how a packet reaches a pod

## Understanding how kube-proxy implements Services

**Reminder:** kube-proxy does not carry traffic. It **writes rules** into the Linux kernel; the kernel does the forwarding. There are several ways to write those rules:

| Mode | How it works in plain words | Strengths | Weaknesses |
|---|---|---|---|
| **iptables** (classic default) | Creates chains of firewall rules: one match per Service, then random choice among endpoints | Simple, robust, everywhere | Rules are checked **one after another**; thousands of Services make rule updates and packet matching slow |
| **IPVS** | Uses the kernel's real load balancer (hash tables) | Very fast lookups, more algorithms (least connections etc.) | Needs kernel modules; upstream now prefers nftables |
| **nftables** (GA in 1.33) | Modern replacement of iptables with sets/maps | Faster updates and lookups, cleaner | Needs newer kernel |
| **eBPF (Cilium)** | Kernel programs decide the backend, often at the moment the app calls `connect()` | Fastest, no conntrack for pod→service, great observability | Needs modern kernel and Cilium |

**Load balancing is per connection, not per request.** The kernel chooses a Pod when a new TCP connection is opened; all requests on that connection go to the same Pod. Consequence: long-lived connections (gRPC/HTTP2, WebSockets) pin to one Pod and **don't spread**: use a proxy/service mesh/headless-with-client-side-balancing for them.

**The iptables chain walk** (follow it once, slowly, in the diagram below): a packet addressed to the ClusterIP enters the `KUBE-SERVICES` chain, matches the Service, jumps to that Service's chain `KUBE-SVC-...`, which randomly picks an endpoint chain `KUBE-SEP-...` using probabilities (1/3, 1/2, 1), and that chain performs the **DNAT** to the Pod IP and port. The connection is recorded in conntrack so replies are translated back.


## iptables mode: exact chain walk

**Diagram: Connection tracking states**

```mermaid
stateDiagram-v2
  [*] --> NEW: first packet SYN, a rule picks a backend
  NEW --> ESTABLISHED: reply seen
  ESTABLISHED --> ESTABLISHED: packets match the stored NAT entry
  ESTABLISHED --> CLOSING: FIN or RST
  CLOSING --> [*]: entry expires
  NEW --> [*]: dropped or insert_failed
```


**Diagram: kube-proxy iptables chain walk**

```mermaid
flowchart TD
  P["Packet to ClusterIP 10.96.0.50:80"] --> PRE["PREROUTING nat"] --> KS["KUBE-SERVICES"] --> SVC["KUBE-SVC-xxx: random probability"]
  SVC -->|"1/3"| S1["KUBE-SEP-A: DNAT to 10.244.1.9:8080"]
  SVC -->|"1/3"| S2["KUBE-SEP-B: DNAT to 10.244.2.5:8080"]
  SVC -->|"1/3"| S3["KUBE-SEP-C: DNAT to 10.244.3.4:8080"]
  S1 --> RT["Routing to pod IP"]
  S2 --> RT
  S3 --> RT
  RT --> CT["conntrack stores mapping so replies are un-DNATed"]
```

```
 Pod A (client) sends to ClusterIP 10.96.0.50:80
   │
   ▼  (packet leaves pod netns via veth to host netns)
 PREROUTING (nat) ──► KUBE-SERVICES
        match: -d 10.96.0.50 -p tcp --dport 80 ──► KUBE-SVC-XYZ
 KUBE-SVC-XYZ  (load-balance with random probability; 3 endpoints):
        -m statistic --mode random --probability 0.33333 ──► KUBE-SEP-AAA
        -m statistic --mode random --probability 0.50000 ──► KUBE-SEP-BBB
        (fallthrough) ──► KUBE-SEP-CCC
 KUBE-SEP-AAA:   -s 10.244.1.9 ──► KUBE-MARK-MASQ   (hairpin: pod talking to itself)
                 -p tcp -j DNAT --to-destination 10.244.1.9:8080
   ▼
 Destination now = pod IP 10.244.1.9:8080  → normal routing (local veth, or via overlay/route to another node)
 conntrack remembers the mapping so replies are un-DNAT'd (src rewritten back to ClusterIP) before reaching Pod A.
```
- Rule count grows **O(services + endpoints)**; sequential chain evaluation → at 10k+ services iptables rule *updates* (full table rewrite via `iptables-restore`) get slow; this motivated ipvs/nftables/eBPF.
- Load balancing = **random per new connection** (not per request; long-lived HTTP/2 or gRPC connections stick to one pod → need L7 LB / client-side LB / mesh).
- `kube-proxy` only **programs rules**; it is not in the data path (except legacy userspace mode).

## IPVS mode
Uses kernel IPVS virtual server table (hash lookups: O(1)), algorithms `rr, lc, wrr, sh...`; still uses some iptables/ipset for masquerade/filtering. Needs `ip_vs*` kernel modules. Dummy interface `kube-ipvs0` holds ClusterIPs. Upstream is steering users to **nftables mode** (GA 1.33) as the modern replacement (better performance than iptables, simpler rules) **[verify current deprecation status]**.

## nftables mode
Single-table atomic updates, map/set-based lookups (O(1) service matching) → faster than iptables at scale, cleaner. Requires kernel ≥ 5.13 and nft tooling.

## eBPF replacement (Cilium `kubeProxyReplacement`)
Socket-LB: `connect()` syscall hook picks backend and rewrites destination **before** the packet exists → no per-packet DNAT, no conntrack entries for pod→service traffic. NodePort/LB via XDP/tc with DSR option (direct server return).

## externalTrafficPolicy & source IP

**The problem:** for traffic arriving from outside via NodePort/LoadBalancer, a node that doesn't host a local Pod must forward to another node, and the packet's **source IP** may be rewritten so replies return through the same path. So your app sees a node IP instead of the real client IP.
- `externalTrafficPolicy: Cluster` (default): any node accepts and forwards anywhere; even spread, but an extra network hop and the **client IP is lost** (SNAT).
- `externalTrafficPolicy: Local`: a node only serves traffic to Pods **on itself**; no extra hop, **client IP preserved**; nodes without a local Pod fail the load balancer's health check and get no traffic; spread can be uneven.
Alternatives to keep the client IP: the PROXY protocol, or the `X-Forwarded-For` header at layer 7.


**Diagram: externalTrafficPolicy Cluster vs Local**

```mermaid
flowchart TD
  LB["Cloud LB"] --> N1["Node 1: has local pod"]
  LB --> N2["Node 2: no local pod"]
  N1 --> POD1["Pod on Node 1"]
  N2 -->|"Cluster policy: extra hop and SNAT, client IP lost"| POD1
  N2 -.->|"Local policy: fails health check, receives no traffic"| X["Not used"]
```

```
 type: NodePort / LoadBalancer
 externalTrafficPolicy: Cluster (default)      Local
   LB → any node → may hop to a pod on         LB → only nodes with a local ready pod
   ANOTHER node (extra hop)                    (kube-proxy serves a healthCheckNodePort so LB knows)
   SNAT applied → client IP LOST               NO SNAT → client source IP preserved
   even load spread                            risk of imbalance; no cross-node hop
```

---

[← Previous: 8.8 Services: the virtual-IP abstraction](../08_networking/08_services_the_virtual_ip_abstraction.md) | [Index](../README.md) | [Next: 8.10 End-to-end packet flow diagrams →](../08_networking/10_end_to_end_packet_flow_diagrams.md)
