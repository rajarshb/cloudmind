[← Back to index](../README.md)

# 5.1 ConfigMap

## Understanding ConfigMaps (plain English)

**The problem:** the same image must run in dev, staging, and prod with different settings (database address, log level, feature flags). If you bake settings into the image you need a different image per environment, which defeats the point. The rule (from the "Twelve-Factor App" method): **separate configuration from code.**

**ConfigMap:** an object holding **non-sensitive** key-value settings (or whole files) that you attach to Pods. (For passwords use a Secret, §5.2.)

**Three ways a Pod can consume it, with very different behavior:**
| Method | How it looks to the app | Updates automatically? |
|---|---|---|
| Environment variables (`env`, `envFrom`) | `LOG_LEVEL=info` | **No.** Read only when the container starts; restart the Pod to change |
| Mounted as files (volume) | `/etc/app/app.properties` | **Yes, eventually** (kubelet refreshes in about a minute), but the *app* must re-read the file |
| Mounted with `subPath` | A single file | **Never** updates |

**Practical advice:** to change config safely, make config changes **trigger a rollout**: e.g., Helm puts a hash of the config into a Pod annotation so a config change changes the Pod template and Kubernetes rolls the Pods. Or give ConfigMaps versioned names and mark them `immutable: true`. Size limit: 1 MiB.


**Diagram: How config reaches the container**

```mermaid
flowchart TD
  CM["ConfigMap or Secret"] --> ENV["env or envFrom"] --> R1["Read once at container start: restart needed"]
  CM --> VOL["Volume mount"] --> R2["Eventually updated by kubelet via symlink swap"]
  CM --> SUB["Volume with subPath"] --> R3["Never updated"]
  CM --> IMM["immutable true"] --> R4["Cannot change: roll out under a new name"]
```

```yaml
apiVersion: v1
kind: ConfigMap
metadata: {name: app-config}
data:
  LOG_LEVEL: info
  app.properties: |
    feature.x=true
binaryData: {}      # base64 binaries
immutable: true     # (optional) can't be changed; cheaper for kubelet (no watch); rotate by new name
```
Consumption modes:
| Mode | Updates propagate? |
|---|---|
| `env` / `envFrom` | **No**: only read at container start (restart needed) |
| Volume mount (directory) | **Yes**: kubelet syncs eventually (~ up to `syncFrequency` + cache TTL; ~1 min) via atomic symlink swap (`..data`) |
| Volume with `subPath` | **No**: never updated |
Max object size **1 MiB** (etcd limit).
Pattern for zero-surprise config rollout: **hash config into pod template annotation** (Helm `checksum/config`) so config change → rolling restart; or use immutable ConfigMaps with versioned names; or Reloader controller.

---

[← Previous: Check yourself (Parts 3-4)](../04_workloads/11_check_yourself_parts_3_4.md) | [Index](../README.md) | [Next: 5.2 Secrets →](../05_config_secrets_resources/02_secrets.md)
