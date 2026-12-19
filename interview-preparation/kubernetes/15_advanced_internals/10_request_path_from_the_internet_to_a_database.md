[← Back to index](../README.md)

# 15.10 Request path from the internet to a database call (whole-system view)

**Plain-English summary:** this diagram stitches the whole guide together: DNS → CDN/WAF → cloud load balancer → Gateway/Ingress Pods → Service (DNAT) → app Pod, which in turn resolves names via CoreDNS, talks to a cache or database, and sends metrics/traces/logs out. If you can narrate this path and name what can fail at each hop, you can troubleshoot almost any production issue.

```mermaid
flowchart LR
  U["User"] --> DNS["DNS"] --> CDN["CDN and WAF"] --> LB["Cloud LB"] --> GW["Gateway pods"] --> SVC["Service DNAT"] --> POD["App pod"]
  POD -->|"CoreDNS lookup"| CD["CoreDNS"]
  POD -->|"Service to cache"| REDIS["Redis"]
  POD -->|"egress SNAT"| EXT["External API or managed DB"]
  POD -->|"metrics and traces"| OBS["Observability"]
```

---

[← Previous: 15.9 Image pull and kubelet sync loop](../15_advanced_internals/09_image_pull_and_kubelet_sync_loop.md) | [Index](../README.md) | [Next: Diagram Index →](../16_appendix/01_diagram_index.md)
