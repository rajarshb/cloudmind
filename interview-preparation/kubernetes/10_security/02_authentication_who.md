[← Back to index](../README.md)

# 10.2 Authentication (who?)

## Understanding authentication (plain English)

Kubernetes has **no built-in user database**. It trusts external proof of identity:
- **Humans:** certificates, or (best practice) your company's single sign-on via **OIDC** (Okta, Entra ID, Google, Keycloak), or the cloud's IAM (EKS/GKE/AKS). Prefer short-lived logins. A weakness of client-certificate kubeconfigs: **certificates can't be revoked**, so a leaked one stays valid until it expires.
- **Programs running in Pods:** a **ServiceAccount**: an identity object living in a namespace. A Pod uses a **token** (a signed JWT) to prove "I am ServiceAccount `payments/worker`."

**ServiceAccount tokens, the modern way:** the kubelet requests a **short-lived, audience-limited token bound to the Pod** and refreshes it automatically. If the Pod is deleted, the token becomes invalid. (Older clusters created permanent token Secrets; since 1.24 these are no longer auto-created.) If your app doesn't talk to the Kubernetes API, set `automountServiceAccountToken: false`: **don't hand out keys that aren't needed.**

**Workload identity to the cloud:** instead of putting cloud access keys in Secrets, your Pod's ServiceAccount token is **exchanged** with the cloud (AWS IRSA / EKS Pod Identity, GKE Workload Identity, Azure Workload Identity) for **temporary** cloud credentials. No static keys to leak or rotate.


**Diagram: Workload identity with projected tokens**

```mermaid
sequenceDiagram
  participant K as kubelet
  participant API as apiserver TokenRequest
  participant POD as Pod
  participant STS as Cloud STS or Vault
  K->>API: request bound token with audience and expiry, bound to the pod
  API-->>K: JWT
  K->>POD: project token file, refresh at 80 percent of TTL
  POD->>STS: present JWT
  STS->>API: verify signature via OIDC discovery and JWKS
  STS-->>POD: short-lived cloud credentials
```

- **Humans**: OIDC (Dex, Keycloak, cloud IAM: EKS `aws-iam-authenticator`/access entries, GKE IAM, AKS Entra ID), short-lived creds via `exec` credential plugins. Avoid shared client-cert kubeconfigs: certs **can't be revoked** (no CRL support in kube-apiserver).
- **Workloads**: **ServiceAccounts** (SA) → JWT tokens.
  - Modern: **bound, projected, audience-scoped, time-limited tokens** via `TokenRequest` API, auto-rotated by kubelet (default ~1 h, refreshed at 80 % of TTL), bound to the pod (invalidated when the pod is deleted).
  - Since 1.24: **no auto-generated long-lived SA Secrets**. Legacy tokens only if you explicitly create a `kubernetes.io/service-account-token` Secret.
  - `automountServiceAccountToken: false` for pods that don't call the API.
  - Cloud workload identity (token exchange → cloud IAM, no static keys): **EKS IRSA / Pod Identity, GKE Workload Identity (Federation), AKS Workload Identity**, SPIFFE/SPIRE.
```yaml
# Projected token with custom audience (e.g. for Vault)
volumes:
- name: vault-token
  projected:
    sources:
    - serviceAccountToken: {audience: vault, expirationSeconds: 3600, path: token}
```
- **Anonymous** requests: disable or ensure RBAC grants nothing to `system:anonymous`/`system:unauthenticated` (health endpoints only).

---

[← Previous: 10.1 Security layers (4C's + more)](../10_security/01_security_layers_4c_s_more.md) | [Index](../README.md) | [Next: 10.3 Authorization: RBAC in depth →](../10_security/03_authorization_rbac_in_depth.md)
