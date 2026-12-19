[← Back to index](../README.md)

# 8.8 Services: the virtual-IP abstraction

<p align="center">
  <img src="../assets/service_load_balancing.svg" alt="Animated Service load balancing with DNAT to one of three pods" width="900">
</p>
<p align="center"><sub><b>Animated:</b> How a Service load-balances: the ClusterIP is a fake address</sub></p>


## Understanding Services in depth (plain English)

**The problem:** Pods are disposable and their IPs change. Pod A cannot hard-code Pod B's IP, and when you have 3 replicas of B, A needs one address that spreads load across them.

**The solution: a Service** = a **stable name + stable virtual IP** that load-balances across whatever healthy Pods currently match a label selector.

> **Analogy: a company's main phone number.** Customers dial one number. Behind it, calls are routed to whichever employees are available today. Employees come and go; the number doesn't change.

**How it works, end to end (read slowly):**
1. You create a Service with `selector: app=web`. Kubernetes assigns a **ClusterIP**, e.g., `10.96.0.50`, from the *Service CIDR*, a range separate from Pod IPs.
2. The **EndpointSlice controller** continuously lists the **Ready** Pods matching the selector and records their IPs: e.g., `10.244.1.9, 10.244.2.5, 10.244.3.4`. (If a Pod fails its readiness probe it disappears from this list.)
3. **kube-proxy** (or eBPF) on **every node** watches Services and EndpointSlices and installs rules: "traffic to `10.96.0.50:80` → pick one of the endpoint IPs and rewrite the destination (DNAT) to it."
4. **CoreDNS** creates a DNS name `web.prod.svc.cluster.local` → `10.96.0.50`.
5. A client Pod calls `http://web`; DNS returns the ClusterIP; the packet leaves the Pod; **the rules on the client's own node rewrite the destination to a real Pod IP**; the packet is routed to that Pod.

**Crucial insight: the ClusterIP is fake.** It isn't assigned to any network interface anywhere. No machine "owns" it. It exists **only as a pattern in firewall/NAT rules**, which is why you **can't ping it** (there's no rule for ICMP) but TCP/UDP to its ports works. And because the rewrite happens **on the sender's node**, there is no central load balancer to fail.

**Service types, who can reach it:**
| Type | Reachable from | How |
|---|---|---|
| **ClusterIP** | Inside the cluster only | Virtual IP + DNS name |
| **NodePort** | Outside, via `nodeIP:30000-32767` | Opens the same port on every node, forwards to the ClusterIP |
| **LoadBalancer** | Outside, via a cloud load balancer IP/hostname | Cloud LB → NodePort (or directly to Pods) → ClusterIP |
| **ExternalName** | Inside | Just a DNS CNAME to an external name |
| **Headless** (`clusterIP: None`) | Inside | No virtual IP; DNS returns the Pod IPs directly (used by StatefulSets) |

**Ports, the three numbers people confuse:** `port` = the port the *Service* listens on; `targetPort` = the port on the *Pod* the traffic is sent to; `nodePort` = the port opened on nodes (NodePort/LoadBalancer only).

**"Service has no endpoints" is the #1 Service bug.** Causes: selector doesn't match Pod labels, Pods aren't Ready (readiness probe failing), wrong namespace, or Pods crash. Check: `kubectl get endpointslices -l kubernetes.io/service-name=web`.


## Why Services?
Pod IPs change on every restart. A **Service** gives a stable **virtual IP (ClusterIP)** + DNS name, load-balancing across ready pods selected by labels.

```yaml
apiVersion: v1
kind: Service
metadata: {name: web}
spec:
  type: ClusterIP
  selector: {app: web}             # pods with this label (and Ready) become endpoints
  ports:
  - {name: http, port: 80, targetPort: http, protocol: TCP}   # port=Service port; targetPort=container port/name
  sessionAffinity: None            # ClientIP possible (timeout 10800s default)
  internalTrafficPolicy: Cluster   # Local → only same-node endpoints
  trafficDistribution: PreferClose # (GA recent) hint to prefer same-zone endpoints [verify version]
```
- **ClusterIP is not assigned to any interface**: it's a **fake IP** that only exists in iptables/IPVS/eBPF rules. You can't ping it (ICMP isn't handled; with iptables mode there's no ICMP rule), but TCP/UDP to ClusterIP:port works.
- **EndpointSlice** (default since 1.19; legacy `Endpoints` deprecated since 1.33 **[verify]**): API objects listing ready pod IPs (≤100 per slice) for a Service, maintained by the EndpointSlice controller. Pods are included only when **Ready** (and not terminating; conditions `ready`, `serving`, `terminating`).
- Service CIDR (`--service-cluster-ip-range`, e.g. 10.96.0.0/12) is separate from pod CIDR (10.244.0.0/16) and node CIDR. They must **not overlap** each other or with on-prem ranges you need to reach.

---

[← Previous: 8.7 Pod → outside the cluster (egress)](../08_networking/07_pod_outside_the_cluster_egress.md) | [Index](../README.md) | [Next: 8.9 kube-proxy modes and how a packet reaches a pod →](../08_networking/09_kube_proxy_modes_and_how_a_packet_reaches_a_pod.md)
