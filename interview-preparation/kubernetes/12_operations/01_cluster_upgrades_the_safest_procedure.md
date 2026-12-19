[← Back to index](../README.md)

# 12.1 Cluster upgrades (the safest procedure)

**Diagram: Version skew and upgrade order**

```mermaid
flowchart LR
  KC["kubectl<br/>within 1 minor of the apiserver"] --> API["kube-apiserver 1.N"]
  API --> KL["kubelet<br/>up to 3 minors older, never newer"]
  KL --> KP["kube-proxy<br/>same rule as kubelet"]
  O1["1 Control plane<br/>one minor at a time"] --> O2["2 Nodes"] --> O3["3 Add-ons"]
```


**Why upgrades are a big deal:** Kubernetes ships a new minor version about **three times a year** and supports only the latest **three**. Staying current is necessary for security fixes, but each upgrade can remove old APIs or change behavior.

**Rules to remember:** upgrade **one minor version at a time** (never skip), **control plane first, then nodes**, and keep the **version skew** within the supported limits (nodes may lag the control plane by a few minors, but never be newer).

**The safe routine in plain words:** read the release notes → scan your manifests for deprecated/removed APIs → check that your add-ons (CNI, CSI, ingress, CoreDNS) support the new version → take an etcd backup → upgrade a **non-production** cluster first → upgrade the control plane → replace/upgrade nodes gradually (drain each node so Pods move away safely) → verify → upgrade add-ons.

**Why drains get stuck:** a **PodDisruptionBudget** that doesn't allow any Pod to be taken down, a Pod with no controller, local storage, or stuck finalizers. A drain that never finishes is a symptom; fix the underlying rule.

**Strategies:** *in-place* (update software on existing nodes), *replace* (create fresh nodes with the new version and retire old; preferred), *blue/green node pools*, or *blue/green clusters* (safest, most expensive).


**Diagram: Upgrade flow**

```mermaid
flowchart TD
  PRE["Pre-flight: release notes, deprecated APIs, add-on compatibility, PDBs, capacity, staging test"] --> BK["etcd snapshot"] --> CP["Upgrade control plane one minor"] --> ND["Upgrade nodes: surge or replace, per AZ or pool"] --> AD["Upgrade add-ons: CNI, CoreDNS, CSI, ingress"] --> POST["Verify SLOs, clean deprecated APIs, update GitOps"]
  ND --> DR{"Drain stuck?"}
  DR -->|"yes"| FIX["PDB too strict, bare pod, local storage, finalizer"]
```

**Version skew policy** (verify against docs for your version): kube-apiserver instances in HA may differ by 1 minor; kubelet may be up to **3 minors older** than the apiserver (as of recent releases; was 2); kube-proxy same as kubelet; kubectl ±1 minor of apiserver. **Never skip minors on the control plane** (1.33 → 1.34 → 1.35, one at a time). Order: **control plane first, then nodes**.

```
 Pre-flight                               Upgrade                              Post
 ─ read release notes + deprecations      ─ etcd backup (snapshot)             ─ verify node/pod health, SLOs
 ─ scan removed APIs (pluto/kubent)       ─ control plane (managed: one click;  ─ upgrade add-ons (CNI, CoreDNS, CSI,
 ─ check add-on compatibility matrix        kubeadm: upgrade plan/apply)          kube-proxy, metrics-server, ingress)
 ─ PDBs sane (not blocking drains)        ─ nodes: surge/rolling:              ─ remove deprecated API usage
 ─ capacity headroom for drains             cordon → drain → replace/upgrade   ─ update GitOps manifests
 ─ test in staging w/ prod-like workload    → uncordon (one AZ/pool at a time)
```
Node upgrade strategies: **in-place** (drain, upgrade kubelet, uncordon), **replace** (immutable nodes; preferred; new AMI/image; Karpenter drift, managed node group rolling update with `maxUnavailable`), **blue/green node pools** (create new pool, cordon+drain old), **blue/green clusters** (build new cluster, shift traffic at DNS/LB level; safest for big jumps, costs more).
```bash
# kubeadm control plane
kubeadm upgrade plan ; kubeadm upgrade apply v1.xx.y
# each node
kubectl drain NODE --ignore-daemonsets --delete-emptydir-data --timeout=10m
# upgrade kubeadm/kubelet/kubectl packages, then:
kubeadm upgrade node ; systemctl daemon-reload ; systemctl restart kubelet
kubectl uncordon NODE
```
Drain stuck? → PDB `minAvailable` too high, pod without controller (needs `--force`), local storage (`--delete-emptydir-data`), pods with finalizers, preStop hangs, DaemonSet.

---

[← Previous: Part 12 Overview](../12_operations/00_overview.md) | [Index](../README.md) | [Next: 12.2 etcd operations & disaster recovery →](../12_operations/02_etcd_operations_and_disaster_recovery.md)
