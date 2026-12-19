[← Back to index](../README.md)

# 10.1 Security layers (4C's + more)

**Defense in depth** means no single control is relied upon: if an attacker defeats one layer, the next still holds. The 4C's: **Cloud** (accounts, networks, IAM, key management), **Cluster** (API access, RBAC, admission, etcd), **Container** (image, user, capabilities), **Code** (your app's own vulnerabilities and secrets handling).


**Diagram: Defense in depth**

```mermaid
flowchart TB
  CLOUD["Cloud and infra: IAM, VPC, KMS, node hardening"] --> CLUSTER["Cluster: authN/Z, admission, RBAC, PSA, audit, etcd encryption, NetworkPolicy"] --> CONT["Container: signed images, non-root, seccomp, read-only rootfs"] --> CODE["Code: dependencies, secrets handling"]
```

```
 Cloud/Infra  →  Cluster  →  Container  →  Code
 IAM, VPC, KMS   API authN/Z, admission,   image provenance,  SAST/deps,
 node hardening  RBAC, PSA, network policy runtime, seccomp,   secrets handling
                 audit logs, etcd encryption  non-root         
```

---

[← Previous: Part 10 Overview](../10_security/00_overview.md) | [Index](../README.md) | [Next: 10.2 Authentication (who?) →](../10_security/02_authentication_who.md)
