[← Back to index](../README.md)

# 3.2 API groups & versions

**In plain English:** Kubernetes is, at heart, a **web service with a REST API** (URLs + JSON). `kubectl get pods` is just an HTTP `GET /api/v1/namespaces/default/pods`. You can see this with `kubectl -v=8 get pods`.

**Why "groups" and "versions"?** There are hundreds of object types, so they are organized in **groups** (`apps`, `batch`, `networking.k8s.io`, ...). The oldest core objects (Pod, Service, ConfigMap) live in the "core" group, written as just `v1`. The `apiVersion` field is `group/version`, e.g., `apps/v1`.

**Versions show maturity:**
- `v1alpha1`: experimental, off by default, may disappear.
- `v1beta1`: mostly tested, may still change.
- `v1`: stable.
**Deprecated versions are eventually removed** when you upgrade Kubernetes. A manifest using a removed `apiVersion` fails to apply. That is why upgrade checklists include scanning your YAML for deprecated APIs.

```
/api/v1                       core: pods, services, configmaps, secrets, nodes, pv, pvc, namespaces
/apis/apps/v1                 deployments, statefulsets, daemonsets, replicasets
/apis/batch/v1                jobs, cronjobs
/apis/networking.k8s.io/v1    ingress, networkpolicy, ingressclass
/apis/rbac.authorization.k8s.io/v1
/apis/autoscaling/v2          HPA
/apis/policy/v1               PodDisruptionBudget
/apis/storage.k8s.io/v1       StorageClass, CSIDriver, VolumeAttachment
/apis/gateway.networking.k8s.io/v1   Gateway API (CRDs)
```
Version maturity: `v1alpha1` (off by default, may vanish) → `v1beta1` (on by default for older; since 1.24 new beta APIs are off by default) → `v1` stable. **Deprecated APIs get removed** (e.g. `extensions/v1beta1 Ingress` removed 1.22; PSP removed 1.25): check with `kubectl convert`, `pluto`, `kubent`, and the apiserver metric `apiserver_requested_deprecated_apis`.

---

[← Previous: 3.1 Anatomy of every Kubernetes object](../03_kubectl_yaml_api/01_anatomy_of_every_kubernetes_object.md) | [Index](../README.md) | [Next: 3.3 kubectl essentials →](../03_kubectl_yaml_api/03_kubectl_essentials.md)
