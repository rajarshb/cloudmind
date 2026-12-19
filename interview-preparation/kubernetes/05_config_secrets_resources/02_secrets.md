[← Back to index](../README.md)

# 5.2 Secrets

**Diagram: Encryption at rest with a KMS (envelope encryption)**

```mermaid
sequenceDiagram
  participant API as kube-apiserver
  participant KMS as KMS provider
  participant E as etcd
  API->>KMS: ask for a data key (DEK)
  KMS-->>API: DEK plus the DEK encrypted by the master key
  API->>API: encrypt the Secret with the DEK
  API->>E: store ciphertext and encrypted DEK
  Note over E: a stolen etcd disk or backup shows only ciphertext
```


## Understanding Secrets (plain English)

**What is a Secret?** The same idea as a ConfigMap but for **sensitive** data: passwords, API keys, TLS certificates, registry credentials. Kubernetes treats Secrets slightly more carefully (separate RBAC, mounted from memory, not printed by `describe`).

**The big misunderstanding: "base64 is not encryption."** In a Secret's YAML the values are **base64-encoded**. That is merely a way to represent binary data as text. Anyone can decode it in one command:
```bash
echo 'czNjcjN0' | base64 -d      # → s3cr3t
```
So a Kubernetes Secret is only as safe as **who can read it** and **whether the database (etcd) is encrypted**.

**Real protections (layered):**
1. **RBAC**: only the workloads/people that truly need `get secret` have it. Note: `list` also returns the contents; and anyone who can create a Pod in a namespace can mount *any* Secret in that namespace.
2. **Encryption at rest** for etcd, ideally with an external key manager (KMS provider), so a stolen disk or backup doesn't expose secrets.
3. **Mount as files, not env vars.** Env vars leak more easily (crash dumps, child processes, debug output).
4. **Keep the real secrets outside the cluster** in a dedicated secret manager and sync/mount them (next section).
5. **No long-lived static credentials**: use workload identity so Pods get short-lived tokens.
6. **Rotate** regularly and on staff changes; **audit** access.

**Special Secret types:** `kubernetes.io/tls` (certificate + key), `kubernetes.io/dockerconfigjson` (credentials to pull private images, referenced via `imagePullSecrets`), `Opaque` (generic).

```yaml
apiVersion: v1
kind: Secret
metadata: {name: db}
type: Opaque                  # also: kubernetes.io/tls, kubernetes.io/dockerconfigjson,
                              #       kubernetes.io/basic-auth, kubernetes.io/ssh-auth,
                              #       kubernetes.io/service-account-token (legacy, bound token preferred)
stringData: {password: s3cr3t}   # write-only convenience; stored base64 in `data`
```
## The most important facts about Secrets
1. **base64 is encoding, not encryption.** Anyone with `get secret` RBAC can decode. `kubectl get secret db -o jsonpath='{.data.password}' | base64 -d`.
2. By default Secrets are stored **unencrypted in etcd**. Fix with **encryption at rest** (`EncryptionConfiguration`): providers `aescbc`, `aesgcm`, `secretbox`, or **`kms` v2** (envelope encryption; KMS v2 GA in 1.29). Key rotation needs rewriting all secrets: `kubectl get secrets -A -o json | kubectl replace -f -`.
3. Mounted as **tmpfs** files (not written to node disk) when used as volumes; env vars can leak via `/proc`, crash dumps, `docker inspect`-like tooling, child processes, and logs → **prefer file mounts**.
4. Secrets are namespace-scoped; **anyone who can create a pod in a namespace can mount any Secret in that namespace** (and `list`/`watch` secrets ≈ read them all). RBAC on Secrets is crucial.
5. Size limit 1 MiB.

## Production secret management patterns

**Understanding the four patterns in plain English:**

- **Pattern A: External Secrets Operator (ESO).** The real secrets live in a cloud secret manager (AWS Secrets Manager, GCP Secret Manager, Azure Key Vault, Vault). A controller in the cluster **copies** them into ordinary Kubernetes Secrets automatically and keeps them refreshed. *Easy for apps (they just read a normal Secret)*, but the secret value does exist in etcd (so encrypt etcd).
- **Pattern B: Secrets Store CSI driver.** The secret is **mounted directly as a file** from the external store into the Pod at start-up, optionally never stored in etcd. *Less exposure*, a little more complexity.
- **Pattern C: HashiCorp Vault with the Kubernetes auth method.** The Pod proves its identity to Vault using its **ServiceAccount token**; Vault returns **dynamic, short-lived** credentials (for example a temporary database user that expires in an hour). *Most secure model*, most operational effort.
- **Pattern D: Encrypted secrets in Git (Sealed Secrets, SOPS).** For GitOps: you commit **encrypted** secrets, only the cluster (or a KMS key) can decrypt them. *Lets Git remain the single source of truth.*

**How to choose:** small teams with cloud-native stack → ESO or CSI with the cloud's secret manager; strict compliance/dynamic creds → Vault; GitOps purists → SOPS/Sealed Secrets (plus a plan for key management).


**Diagram: Secret delivery patterns**

```mermaid
flowchart LR
  subgraph EXT["External secret stores"]
    SM["AWS SM / GCP SM / Azure Key Vault"]
    V["HashiCorp Vault"]
  end
  SM -->|"workload identity"| ESO["External Secrets Operator"] --> KS["K8s Secret: encrypt etcd with KMS"] --> POD["Pod"]
  SM -->|"CSI driver"| CSI["Secrets Store CSI volume"] --> POD
  V -->|"K8s auth with SA JWT"| VA["Vault Agent or Vault Secrets Operator"] --> POD
  GIT["Git"] -->|"SOPS or Sealed Secrets"| KS
```

```
 Pattern A: External store + sync controller (most common)
   AWS Secrets Manager / GCP Secret Manager / Azure Key Vault / HashiCorp Vault
        │  (IRSA / Workload Identity / federated creds: no static keys)
        ▼
   External Secrets Operator (ExternalSecret CR → creates K8s Secret) ──► Pod envFrom/volume
   Pros: simple app, native K8s Secret.  Cons: secret still lands in etcd (encrypt it!).

 Pattern B: CSI Secrets Store driver (+ provider)
   SecretProviderClass → CSI volume mounts secret directly as files in pod (optionally sync to K8s Secret)
   Pros: needn't persist in etcd. Cons: secret needed at pod start; rotation via driver.

 Pattern C: Vault Agent / Vault Secrets Operator / sidecar injector
   Pod authenticates to Vault via K8s auth (ServiceAccount JWT) → dynamic short-lived creds (DB users).
   Pros: dynamic secrets, leasing, audit. Cons: operational complexity.

 Pattern D: GitOps-safe encrypted secrets in Git
   Sealed Secrets (cluster-key asymmetric) or SOPS (+age/KMS) with Flux/Argo CD plugins.
   Pros: Git as source of truth. Cons: key management; rotation discipline.
```
Best practice stack: **KMS encryption at rest + RBAC least privilege + workload identity (no long-lived keys) + external store + short TTL/dynamic creds + audit logging + secret scanning in CI + rotate on schedule/offboarding.**

Image pull secret:
```bash
kubectl create secret docker-registry regcred --docker-server=... --docker-username=... --docker-password=... 
# then pod.spec.imagePullSecrets: [{name: regcred}] or attach to ServiceAccount
```

---

[← Previous: 5.1 ConfigMap](../05_config_secrets_resources/01_configmap.md) | [Index](../README.md) | [Next: 5.3 Downward API →](../05_config_secrets_resources/03_downward_api.md)
