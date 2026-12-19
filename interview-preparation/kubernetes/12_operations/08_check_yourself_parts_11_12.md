[← Back to index](../README.md)

# Check yourself (Parts 11-12)

1. *Metrics vs logs vs traces?* → Numbers over time / event text / request journeys across services.
2. *What is an error budget?* → The allowed unreliability (100% minus SLO); governs release pace.
3. *Why upgrade one minor at a time, control plane first?* → Skew and API removal safety; supported policy.
4. *What is GitOps?* → Git as desired state; an in-cluster controller reconciles to it.
5. *What is an operator?* → A CRD plus a controller encoding operational knowledge for an application.
6. *How do you recover from etcd NOSPACE?* → Compact, defrag, disarm alarm, find the bloat source.

---

[← Previous: 12.7 Managed Kubernetes quick facts (EKS / GKE / AKS)](../12_operations/07_managed_kubernetes_quick_facts_eks_gke_aks.md) | [Index](../README.md) | [Next: Part 13 Overview →](../13_interview_prep/00_overview.md)
