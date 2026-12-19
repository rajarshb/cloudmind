[← Back to index](../README.md)

# 3.5 Package/template tools

**The problem:** You have the same app in dev, staging, and prod, differing only in replica count, image tag, and a few settings. Copy-pasting YAML three times is error-prone.

**Two common solutions:**
- **Helm**: like a *template with a settings file*. You write one chart with placeholders (`{{ .Values.replicas }}`) and supply `values.yaml` per environment. Helm also tracks *releases* (install, upgrade, rollback). Think of it as the "package manager" (like `apt`) for Kubernetes apps; huge ecosystem of ready-made charts.
- **Kustomize**: *patching without templates*. You keep a plain base YAML and write small **overlays** saying "in prod, change replicas to 10." It is built into `kubectl apply -k`.
Rule of thumb: Helm for installing third-party software and complex apps; Kustomize for lightweight per-environment variations; many teams use both.

| Tool | Model | Notes |
|---|---|---|
| **Helm** | Go-template charts + values, releases tracked as Secrets | `helm template`, `helm upgrade --install --atomic`, hooks, `helm diff` plugin. Helm 4 is current major **[verify]** |
| **Kustomize** | Overlay/patch (no templates), built into kubectl (`kubectl apply -k`) | bases + overlays, `patchesStrategicMerge`/`patches`, generators |
| **Jsonnet/CUE/cdk8s/Pulumi** | Programmatic | Typed config |

---

[← Previous: 3.4 YAML survival rules](../03_kubectl_yaml_api/04_yaml_survival_rules.md) | [Index](../README.md) | [Next: 3.6 Guided first lab: from Dockerfile to a scaled, self-healing, updated app →](../03_kubectl_yaml_api/06_guided_first_lab_from_dockerfile_to_a_scaled.md)
