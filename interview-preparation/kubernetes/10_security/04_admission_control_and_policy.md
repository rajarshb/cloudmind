[← Back to index](../README.md)

# 10.4 Admission control & policy

## Understanding admission control (plain English)

**RBAC decides *who* may create a Pod. Admission control decides *whether this particular Pod is acceptable*.** After authorization and before saving, the API server runs the request past **admission plug-ins**:
- **Mutating**: may *change* the object (inject a sidecar, add default labels, set default resource limits).
- **Validating**: may only *accept or reject* (no root containers, no `latest` tag, namespace quota exceeded).

**Pod Security Admission (PSA)** is built in and enforces one of three standards per namespace via labels: **privileged** (no restrictions), **baseline** (blocks known dangerous settings: privileged, hostNetwork, hostPath...), **restricted** (best practice: non-root, no privilege escalation, dropped capabilities, seccomp). Each can be in `enforce` (reject), `audit` (log), or `warn` mode, so you can roll out gradually. (It replaced the old PodSecurityPolicy, removed in 1.25.)

**Policy engines** let you write custom rules: **Kyverno** (rules written in YAML; can validate, mutate, generate and verify image signatures), **OPA Gatekeeper** (rules in the Rego language), and the built-in **ValidatingAdmissionPolicy** (rules written in the CEL expression language, running inside the API server, no extra server needed).

**Webhook danger:** admission *webhooks* are external services the API server calls. If the webhook is **down** and its `failurePolicy` is `Fail`, **every matching create/update is rejected**, potentially preventing even the webhook's own Pods from starting. Safeguards: run replicas, exclude system namespaces, use short timeouts, and prefer in-process policies (CEL) where possible.


**Diagram: Admission pipeline**

```mermaid
flowchart LR
  REQ["Authorized request"] --> MUT["Mutating: webhooks, MutatingAdmissionPolicy, defaults, sidecar injection"] --> SCH["Schema validation"] --> VAL["Validating: PodSecurity, ResourceQuota, ValidatingAdmissionPolicy, webhooks"] --> ETCD[("etcd")]
  WH["Webhook down with failurePolicy Fail"] -.->|"blocks matching writes"| MUT
```

- Built-in admission plugins: `NamespaceLifecycle, LimitRanger, ServiceAccount, ResourceQuota, PodSecurity, DefaultStorageClass, DefaultTolerationSeconds, NodeRestriction, Priority, MutatingAdmissionWebhook, ValidatingAdmissionWebhook, ValidatingAdmissionPolicy`...
- **Pod Security Admission (PSA)** replaced PodSecurityPolicy (removed 1.25). Three standards: **privileged**, **baseline** (blocks known escalations: hostNetwork/PID, privileged, hostPath...), **restricted** (non-root, drop ALL, seccomp, no privilege escalation). Modes: `enforce`, `audit`, `warn` set via namespace labels:
```bash
kubectl label ns prod pod-security.kubernetes.io/enforce=restricted pod-security.kubernetes.io/enforce-version=latest
```
- **ValidatingAdmissionPolicy** (CEL, in-process, GA in 1.30) and **MutatingAdmissionPolicy** (CEL; beta/GA progression **[verify]**): no webhook server needed.
```yaml
apiVersion: admissionregistration.k8s.io/v1
kind: ValidatingAdmissionPolicy
metadata: {name: require-limits}
spec:
  failurePolicy: Fail
  matchConstraints: {resourceRules: [{apiGroups: ["apps"], apiVersions: ["v1"], operations: ["CREATE","UPDATE"], resources: ["deployments"]}]}
  validations:
  - expression: "object.spec.template.spec.containers.all(c, has(c.resources.limits) && has(c.resources.limits.memory))"
    message: "all containers must set memory limits"
```
- **Policy engines**: **Kyverno** (YAML policies; validate/mutate/generate/verify images), **OPA Gatekeeper** (Rego, ConstraintTemplates), **Kubewarden**, **jsPolicy**.
- **Webhook danger**: webhook down + `failurePolicy: Fail` → **blocks all matching API writes** (can brick cluster, including the webhook's own pods or kube-system). Mitigate: exclude system namespaces via `namespaceSelector`, `timeoutSeconds` small, `failurePolicy: Ignore` for non-critical, HA replicas, `objectSelector`.

---

[← Previous: 10.3 Authorization: RBAC in depth](../10_security/03_authorization_rbac_in_depth.md) | [Index](../README.md) | [Next: 10.5 Supply chain & runtime security →](../10_security/05_supply_chain_and_runtime_security.md)
