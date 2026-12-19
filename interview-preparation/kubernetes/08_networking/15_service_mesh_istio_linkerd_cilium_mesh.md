[← Back to index](../README.md)

# 8.15 Service mesh (Istio, Linkerd, Cilium mesh)

## Understanding the service mesh (plain English)

**The problem:** in a system of many microservices every team must implement the same things in their code: encrypted traffic (mTLS), retries, timeouts, circuit breakers, traffic splitting, metrics, tracing. Different languages, different quality.

**The idea:** put a small **proxy** next to every app and let the proxies handle all service-to-service traffic. The app just talks plain HTTP to "localhost"; the proxy adds encryption, retries, and telemetry. A **control plane** configures all the proxies centrally.

- **Sidecar model (Istio, Linkerd):** a proxy container injected into each Pod; iptables rules redirect all Pod traffic through it.
- **Ambient/sidecarless:** one shared agent per node handles encryption (L4), and optional per-namespace proxies handle L7 features: less overhead per Pod.
- **eBPF-based (Cilium):** kernel-level, minimal proxies.

**Costs:** extra latency (small), memory/CPU per Pod, complexity and upgrades, another thing to debug. **Use a mesh when** you need uniform zero-trust mTLS, fine-grained traffic control, and rich observability across many teams; **skip it** for small systems.


**Diagram: Sidecar vs ambient mesh**

```mermaid
flowchart LR
  subgraph SC["Sidecar model"]
    AP1["App"] <--> PX1["Envoy sidecar"]
  end
  subgraph AM["Ambient model"]
    AP2["App"] --> ZT["ztunnel per node: L4 mTLS"] --> WP["waypoint proxy: optional L7"]
  end
  PX1 <-->|"mTLS"| PX2["Peer proxy"]
  CP["Control plane: istiod or linkerd"] -.-> PX1
  CP -.-> ZT
```

Adds **mTLS, L7 routing/retries/timeouts/circuit-breaking, telemetry** transparently. Models: **sidecar proxy** (Envoy / linkerd2-proxy; iptables or CNI redirect of all pod traffic to the proxy) vs **ambient/sidecarless** (Istio ambient: per-node ztunnel for L4 mTLS + optional waypoint proxies for L7) vs eBPF-based. Costs: latency (~ms), memory per pod, upgrade complexity, debugging surface. Use when you need uniform mTLS/policy/observability across many teams; avoid for small systems.

---

[← Previous: 8.14 Network troubleshooting master flow](../08_networking/14_network_troubleshooting_master_flow.md) | [Index](../README.md) | [Next: Check yourself (Part 8) →](../08_networking/16_check_yourself_part_8.md)
