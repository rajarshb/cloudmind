[← Back to index](../README.md)

# 12.4 GitOps & delivery

**Diagram: GitOps as a git history**

```mermaid
gitGraph
    commit id: "app v1 deployed"
    branch feature
    checkout feature
    commit id: "change image to v2"
    checkout main
    merge feature id: "PR merged after review"
    commit id: "Argo CD syncs prod" tag: "synced"
    branch revert
    checkout revert
    commit id: "git revert is the rollback"
    checkout main
    merge revert
```


## Understanding GitOps (plain English)

**The idea:** the **desired state of the cluster lives in a Git repository**. A controller **inside the cluster** (Argo CD or Flux) continuously compares what's in Git with what's running and **makes the cluster match Git**.

> **Analogy:** instead of the builder (CI server) walking into your house to rearrange furniture, you keep a floor plan in a safe place and a robot inside the house constantly rearranges to match it. If a guest moves a chair, the robot puts it back.

**Benefits:** every change is a reviewed **pull request** with history (an audit trail); **rollback is `git revert`**; **drift** (manual changes) is detected and corrected; CI doesn't need cluster credentials (the cluster *pulls*), which is more secure.

**Typical flow:** developer opens PR → merged → CI builds, tests, scans, signs the image and updates the image **digest** in the config repo → the GitOps controller applies it → progressive delivery (canary) with automatic rollback on bad metrics.

**Gotchas:** secrets must not go into Git in plain text (use SOPS/Sealed Secrets/External Secrets); fields owned by other controllers (like HPA's `replicas`) must be ignored in the diff.


**Diagram: GitOps loop**

```mermaid
flowchart LR
  DEV["Developer PR"] -->|"review and merge"| GIT["Git repo"]
  CI["CI: build, test, scan, sign"] -->|"update image digest"| GIT
  AG["Argo CD or Flux in cluster"] -->|"pull and compare"| GIT
  AG -->|"apply, detect drift, self-heal"| CL["Cluster"]
  CL -->|"health status"| AG
```

```
 Git (desired state) ◄─PR/review─ developers
       │  pull-based sync
       ▼
 Argo CD / Flux controller (in cluster) ── diff → apply → health → drift detect/self-heal ──► Cluster
```
- Benefits: audit trail, rollback = git revert, drift correction, least-privilege (cluster pulls; CI needs no cluster creds).
- Argo CD concepts: Application, AppProject (RBAC/boundaries), ApplicationSet (generators: list/cluster/git/matrix), sync waves & hooks, ignoreDifferences (HPA replicas), health checks, SSO, notifications, Image Updater. Flux: GitRepository/Kustomization/HelmRelease, image automation, notification controller.
- Repo strategies: mono-repo vs per-team; env-per-directory (Kustomize overlays) vs env-per-branch (avoid); app repo vs config repo; promotion via PR.
- Secrets in GitOps: SOPS/Sealed Secrets/External Secrets (§5.2).
- CI → build/test/scan/sign image → update manifest (image digest) → GitOps sync → progressive delivery (Argo Rollouts/Flagger with SLO-based analysis & auto-rollback).

---

[← Previous: 12.3 Multi-cluster and multi-region](../12_operations/03_multi_cluster_and_multi_region.md) | [Index](../README.md) | [Next: 12.5 CRDs, Operators, controller-runtime →](../12_operations/05_crds_operators_controller_runtime.md)
