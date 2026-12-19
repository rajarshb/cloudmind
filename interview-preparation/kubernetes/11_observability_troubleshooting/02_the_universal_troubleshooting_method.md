[← Back to index](../README.md)

# 11.2 The universal troubleshooting method

**Diagram: Incident response flow**

```mermaid
flowchart TD
  A["Alert fires"] --> B["Acknowledge and declare severity"]
  B --> C["Assign roles: incident commander, ops lead, comms"]
  C --> D["Mitigate first: rollback, scale, failover, shed load"]
  D --> E{"User impact stopped?"}
  E -->|"no"| D
  E -->|"yes"| F["Find the root cause"]
  F --> G["Blameless postmortem with action items"]
  G --> H["Fix, test, track to completion"]
```


**In plain English:** under pressure people jump to guesses. A calm method beats cleverness:
1. **Define** the problem precisely: what is broken, for whom, since when, how bad, and *what changed* recently (deploys, config, certificates, traffic, infrastructure). Most incidents follow a change.
2. **Walk the layers** from the user inward: DNS → load balancer → Ingress/Gateway → Service → Endpoints → Pod → container → app → its dependencies → node → network → control plane → cloud.
3. **Form a hypothesis and test it cheaply** with read-only commands first.
4. **Mitigate first, diagnose after:** roll back, scale up, fail over, or shed load to stop the pain; you can find the root cause once users are safe.
5. **Write a blameless postmortem:** timeline, impact, causes, and concrete follow-ups.


**Diagram: Troubleshooting method**

```mermaid
flowchart LR
  D["1 Define: what, since when, blast radius, what changed"] --> L["2 Layer: client, DNS, LB, Service, Endpoints, Pod, App, Node, Network, Control plane, Cloud"] --> H["3 Hypothesize and test cheaply"] --> M["4 Mitigate first: rollback, scale, failover"] --> R["5 Root cause and blameless postmortem"]
```

```
 1. DEFINE: what is broken, since when, blast radius, what changed (deploys, config, infra, traffic, certs, quotas)
 2. LAYER: client → DNS → LB/Ingress → Service → Endpoints → Pod → Container → App → Dependencies → Node → Network → Control plane → Cloud
 3. HYPOTHESIZE + TEST cheaply; read-only commands first
 4. MITIGATE first (rollback, scale, failover, shed load), ROOT-CAUSE after
 5. DOCUMENT: timeline, impact, causes, action items (blameless postmortem)
```

---

[← Previous: 11.1 Observability stack](../11_observability_troubleshooting/01_observability_stack.md) | [Index](../README.md) | [Next: 11.3 Pod status → cause → action table →](../11_observability_troubleshooting/03_pod_status_cause_action_table.md)
