[← Back to index](../README.md)

# 8.10 End-to-end packet flow diagrams

<p align="center">
  <img src="../assets/request_journey.svg" alt="Animated journey of a request from browser to database with failure points" width="900">
</p>
<p align="center"><sub><b>Animated:</b> The whole journey of one request, from browser to database</sub></p>


**How to use these flows:** read them as *stories of one request*. Each arrow is a real step. In an interview you can be asked to "walk me through what happens when pod A calls service B"; the best answer follows Flow 1: DNS → ClusterIP → DNAT in the kernel → routing or tunnel → destination node → Pod → reply path undone by conntrack.


## Flow 1: Pod A → Service → Pod B on another node (overlay)

**Narration (in words):**
1. The app in Pod A calls `web.prod.svc.cluster.local`. The resolver asks CoreDNS and gets `10.96.0.50` (the Service's ClusterIP).
2. Pod A sends a TCP SYN to `10.96.0.50:80`. It leaves the Pod through its veth and enters the node's networking.
3. The node's NAT rules (installed by kube-proxy) match the ClusterIP, choose one endpoint at random, e.g., Pod B `10.244.2.5:8080`, and **rewrite the destination**. conntrack records the rewrite.
4. The packet now has a normal Pod destination. The node's routing sends it toward Node 2 (directly, or wrapped in VXLAN).
5. Node 2 unwraps it if needed and delivers it to Pod B's veth. Pod B sees the **real source** `10.244.1.2`.
6. B's reply goes back; on Node 1 conntrack **reverses the rewrite**, so the reply appears to come from `10.96.0.50:80`, exactly what Pod A expects.


**Diagram: Pod to Service to Pod across nodes**

```mermaid
sequenceDiagram
  participant A as Pod A 10.244.1.2
  participant D as CoreDNS
  participant H1 as Node1 netfilter
  participant H2 as Node2
  participant B as Pod B 10.244.2.5
  A->>D: web.prod.svc.cluster.local
  D-->>A: 10.96.0.50
  A->>H1: SYN to 10.96.0.50:80
  H1->>H1: KUBE-SVC picks endpoint, DNAT to 10.244.2.5:8080, conntrack entry
  H1->>H2: forward via VXLAN or routing, source stays 10.244.1.2
  H2->>B: SYN to 10.244.2.5:8080
  B-->>H2: SYN-ACK from 10.244.2.5
  H2-->>H1: return path
  H1->>H1: conntrack reverse NAT, source rewritten to 10.96.0.50:80
  H1-->>A: SYN-ACK from 10.96.0.50
```

```
 Pod A (10.244.1.2, Node1)                                  Pod B (10.244.2.5, Node2)
  1. app: connect("web.prod.svc.cluster.local:80")
     └─ DNS (see 8.12) → 10.96.0.50
  2. packet SRC 10.244.1.2:41000  DST 10.96.0.50:80
  3. veth → host netns → iptables nat PREROUTING → KUBE-SVC → DNAT to 10.244.2.5:8080
     conntrack entry: (10.244.1.2:41000 → 10.96.0.50:80) ⇄ (10.244.1.2:41000 → 10.244.2.5:8080)
  4. routing: 10.244.2.0/24 via flannel.1 (VXLAN) → encapsulate: outer 10.0.0.11 → 10.0.0.12 UDP 8472
  5. underlay delivers to Node2; kernel decapsulates; inner dst 10.244.2.5 → route to B's veth
  6. Pod B receives SRC 10.244.1.2 → DST 10.244.2.5:8080   (source preserved: no SNAT, per K8s model)
  7. Reply SRC 10.244.2.5:8080 → DST 10.244.1.2:41000 → encap → Node1 → conntrack un-DNAT rewrites
     SRC to 10.96.0.50:80 → Pod A sees the reply coming from the Service IP it called. ✔
```

## Flow 2: Internet → LoadBalancer Service → Pod (AWS NLB example, externalTrafficPolicy: Cluster)

**Narration:** an internet client hits the cloud load balancer. In "instance" mode, the LB forwards to a node's NodePort; the node's rules DNAT to a Pod (maybe on another node) and SNAT the source so the reply returns the same way. In "IP/target" mode with a VPC-native CNI, the load balancer sends **directly to the Pod IP**, skipping the NodePort hop and preserving more information. Idle timeouts differ per component (e.g., ALB 60 s, NLB 350 s), and a mismatch with your app's keep-alive timeout is a classic source of random 502s.


**Diagram: LoadBalancer paths**

```mermaid
flowchart LR
  C["Client 203.0.113.9"] --> LB["Cloud LB"]
  LB -->|"instance mode"| NP["Node NodePort 31234"] --> IPT["KUBE-NODEPORTS, KUBE-SVC, DNAT"] --> POD["Pod, maybe on another node"]
  LB -->|"ip target mode with VPC CNI"| POD
```

```
 Client 203.0.113.9 ─► NLB (public IP) ─► Node X NodePort 31234 (instance mode)
   ─► iptables: KUBE-NODEPORTS → KUBE-EXT-... → MASQ mark → KUBE-SVC → DNAT → Pod (maybe on node Y)
   ─► SNAT to node IP (to ensure symmetric return path) → Pod replies to node X → conntrack reverse → NLB → client
 With AWS Load Balancer Controller "ip" target mode: NLB/ALB targets Pod IPs DIRECTLY (VPC CNI) → skip NodePort hop.
 Preserve client IP: externalTrafficPolicy: Local, or Proxy Protocol, or X-Forwarded-For at L7.
```

## Flow 3: Ingress / Gateway (L7)

**Narration:** for web traffic the usual front door is **Ingress or Gateway**: DNS points at a cloud load balancer, which sends traffic to **proxy Pods** (nginx, Envoy, Traefik, cloud-managed). Those proxies read the HTTP `Host` and path, choose the matching backend Service, and send requests **straight to Pod IPs** (they read the EndpointSlices themselves, so kube-proxy isn't involved). TLS is typically terminated at the load balancer or the proxy.


**Diagram: Ingress / Gateway data path**

```mermaid
flowchart LR
  C["Client"] --> DNS["DNS"] --> LB["Cloud LB: TLS maybe terminated"] --> IC["Ingress or Gateway data plane pods"]
  IC -->|"Host and path match"| S1["web pod, direct to pod IP"]
  IC -->|"Host and path match"| S2["api pod, direct to pod IP"]
  K8S["Ingress or HTTPRoute objects plus EndpointSlices"] -.->|"controller programs config"| IC
```

```
 Client ─DNS─► LB (cloud) ─► Ingress controller pods (nginx/envoy/traefik/ALB) ─► picks backend by Host/Path
        TLS terminates at LB or controller; controller proxies to pod IPs (from EndpointSlices, bypasses kube-proxy)
 ┌──────────┐  HTTPS  ┌────────┐  HTTP  ┌──────────────┐        ┌─────┐
 │ Internet │────────►│  LB    │───────►│ Ingress ctrl │───────►│ Pod │
 └──────────┘         └────────┘        │ (Deployment) │ direct └─────┘
                                        └──────────────┘
```

---

[← Previous: 8.9 kube-proxy modes and how a packet reaches a pod](../08_networking/09_kube_proxy_modes_and_how_a_packet_reaches_a_pod.md) | [Index](../README.md) | [Next: 8.11 Ingress vs Gateway API →](../08_networking/11_ingress_vs_gateway_api.md)
