[← Back to index](../README.md)

# 8.11 Ingress vs Gateway API

**Diagram: How cert-manager gets a TLS certificate**

```mermaid
sequenceDiagram
  participant G as Gateway or Ingress
  participant CM as cert-manager
  participant LE as Lets Encrypt ACME
  participant CH as DNS or HTTP challenge
  G->>CM: Certificate for app.example.com
  CM->>LE: order a certificate
  LE-->>CM: prove you own the domain
  CM->>CH: publish the challenge answer
  LE->>CH: verify it
  LE-->>CM: signed certificate
  CM->>G: store in a Secret and renew before expiry
```


## Understanding Ingress and Gateway API (plain English)

**The problem:** a `type: LoadBalancer` Service gives **one** cloud load balancer per Service (costly: 50 services = 50 load balancers), and it works at **layer 4** (just IP and port). Web apps want **layer 7** routing: `shop.example.com/api` → API service, `shop.example.com/` → website, with TLS certificates, redirects, and so on, through **one** entry point.

**Ingress** (the older API) is a set of HTTP routing rules. By itself it does nothing: you must install an **Ingress controller** (nginx, HAProxy, Traefik, cloud-specific) that reads the rules and configures a proxy. Limitations: only HTTP, every advanced feature is a controller-specific *annotation* (not portable), and one object mixes infrastructure and app concerns.

**Gateway API** (the modern successor, GA v1.0 in 2023) splits responsibilities among roles and is far more expressive:
- **GatewayClass**: which implementation (like an infrastructure type).
- **Gateway**: the actual entry point: ports, protocols, TLS. Owned by the platform team.
- **HTTPRoute / GRPCRoute / TCPRoute...**: routing rules owned by app teams, attached to a Gateway. Supports **weighted traffic splitting** (native canaries), header matching, redirects, mirroring, and cross-namespace sharing controlled by **ReferenceGrant**.

**Which to use for new projects?** Gateway API. Also note the community **ingress-nginx** controller has been announced as retiring (verify the current status), so many organizations are migrating.

**TLS certificates:** **cert-manager** automates issuing and renewing certificates (e.g., from Let's Encrypt) and stores them in Secrets that the Gateway/Ingress references.


**Diagram: Gateway API resource model**

```mermaid
flowchart TD
  GC["GatewayClass: infra provider"] --> GW["Gateway: listeners, ports, TLS: platform team"]
  GW --> HR["HTTPRoute, GRPCRoute, TCPRoute: app teams"]
  HR --> SVC1["Service v1 weight 90"]
  HR --> SVC2["Service v2 weight 10"]
  RG["ReferenceGrant: cross-namespace permission"] -.-> HR
```

**Ingress** (`networking.k8s.io/v1`): L7 HTTP(S) routing rules, implemented by an **Ingress controller** (nginx, HAProxy, Traefik, Contour, ALB, GCE...). Frozen API (feature-complete), config via vendor-specific annotations (non-portable).
> **Important operational note**: the Kubernetes project announced the **retirement of the community `ingress-nginx` controller (best-effort maintenance ending around March 2026)**. If your clusters run it, plan a migration (Gateway API implementations, or vendor-supported nginx/other controllers). **[verify current status on the kubernetes.io blog]** (This is distinct from F5/NGINX Inc.'s own controller.)

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata: {name: web}
spec:
  ingressClassName: nginx
  tls: [{hosts: [app.example.com], secretName: app-tls}]
  rules:
  - host: app.example.com
    http:
      paths:
      - {path: /api, pathType: Prefix, backend: {service: {name: api, port: {number: 80}}}}
      - {path: /,    pathType: Prefix, backend: {service: {name: web, port: {number: 80}}}}
```
**Gateway API** (`gateway.networking.k8s.io`, v1 GA since Oct 2023): role-oriented, expressive, portable successor.
```
 GatewayClass (infra provider, cluster admin)  ─►  Gateway (listeners: ports/TLS; platform team)
        ─► HTTPRoute / GRPCRoute / TLSRoute / TCPRoute (app teams; attach to Gateway; cross-namespace via ReferenceGrant)
```
```yaml
apiVersion: gateway.networking.k8s.io/v1
kind: HTTPRoute
metadata: {name: web}
spec:
  parentRefs: [{name: public-gw, namespace: infra}]
  hostnames: ["app.example.com"]
  rules:
  - matches: [{path: {type: PathPrefix, value: /}}]
    backendRefs:
    - {name: web-v1, port: 80, weight: 90}     # native weighted canary
    - {name: web-v2, port: 80, weight: 10}
    filters: [{type: RequestHeaderModifier, requestHeaderModifier: {add: [{name: X-Env, value: prod}]}}]
```
cert-manager automates TLS (ACME/Let's Encrypt, Vault, private CA) via `Certificate`/`Issuer`/`ClusterIssuer`.

---

[← Previous: 8.10 End-to-end packet flow diagrams](../08_networking/10_end_to_end_packet_flow_diagrams.md) | [Index](../README.md) | [Next: 8.12 DNS in Kubernetes (CoreDNS), the #1 debugging topic →](../08_networking/12_dns_in_kubernetes_coredns_the_1_debugging_topic.md)
