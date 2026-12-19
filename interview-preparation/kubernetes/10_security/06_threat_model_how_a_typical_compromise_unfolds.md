[← Back to index](../README.md)

# 10.6 Threat model: how a typical compromise unfolds & where you stop it

**How to read the attack chain:** a typical breach is a *sequence*. A bug in your app lets an attacker run code in a container; they look for credentials (the mounted ServiceAccount token, environment secrets, the cloud metadata endpoint); they use those to call APIs; they move sideways to other Pods; they try to escape to the node; finally they seek cluster admin. **Every arrow in the diagram can be blocked by a specific control**, shown as dotted lines. This "assume breach, limit blast radius" thinking is exactly what Staff/Principal interviews probe.


**Diagram: Attack chain and controls**

```mermaid
flowchart LR
  V["Vulnerable app RCE"] --> T["Read SA token, env secrets, metadata creds"] --> AP["Call API or cloud APIs"] --> LM["Lateral movement"] --> ES["Node escape"] --> CA["Cluster admin"]
  D1["Patch and scan"] -.-> V
  D2["No token mount, no env secrets, IMDSv2 hop limit 1"] -.-> T
  D3["RBAC least privilege, workload identity"] -.-> AP
  D4["NetworkPolicy egress deny"] -.-> LM
  D5["Restricted PSA, seccomp, non-root, sandbox runtime"] -.-> ES
  D6["Audit logs, Falco or Tetragon"] -.-> CA
```

```
 Vulnerable app (RCE) ─► reads SA token / env secrets ─► calls API / cloud metadata ─► lateral movement ─► node escape ─► cluster admin
   stop: patch/scan │ no mounted token, no secrets in env │ RBAC least priv, IMDS block, workload identity
         │ NetworkPolicy egress deny │ restricted PSA, seccomp, non-root, no privileged │ audit + Falco detection
```

---

[← Previous: 10.5 Supply chain & runtime security](../10_security/05_supply_chain_and_runtime_security.md) | [Index](../README.md) | [Next: Check yourself (Parts 9-10) →](../10_security/07_check_yourself_parts_9_10.md)
