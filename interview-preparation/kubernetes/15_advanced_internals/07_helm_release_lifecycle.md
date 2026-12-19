[← Back to index](../README.md)

# 15.7 Helm release lifecycle

**Plain-English summary:** Helm **renders** templates into plain YAML using your values, validates it, runs optional **hooks** (e.g., a migration Job before upgrade), **records the release** (a Secret named `sh.helm.release.v1.<name>.v<N>` per revision), and applies the objects. With `--atomic --wait`, if the objects don't become Ready in time, Helm **rolls back automatically**. Known limits: it doesn't undo database migrations or manual changes, and keeping long release history grows etcd (use `--history-max`).

Helm 3 has no server-side Tiller. Each release revision is stored as a Secret (`sh.helm.release.v1.<name>.v<N>`) in the release namespace (this is a common source of etcd bloat; use `--history-max`).
```mermaid
flowchart TD
  CMD["helm upgrade --install --atomic --wait"] --> RENDER["Render templates with values"] --> VALID["Validate against API schema"] --> PRE["pre-install or pre-upgrade hooks"] --> REL["Store release revision Secret"] --> APPLY["Apply manifests"] --> WAIT{"Resources Ready before timeout?"}
  WAIT -->|"yes"| POST["post hooks, release deployed"]
  WAIT -->|"no and --atomic"| RB["Automatic rollback to previous revision"]
```
Limits: Helm does not manage CRD upgrades from `crds/` after install, does not revert out-of-band changes by itself, and a rollback does not undo database migrations.

---

[← Previous: 15.6 Kubelet TLS bootstrap and CSR flow](../15_advanced_internals/06_kubelet_tls_bootstrap_and_csr_flow.md) | [Index](../README.md) | [Next: 15.8 `kubectl exec` and `port-forward` path →](../15_advanced_internals/08_kubectl_exec_and_port_forward_path.md)
