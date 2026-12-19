[← Back to index](../README.md)

# 12.7 Managed Kubernetes quick facts (EKS / GKE / AKS)

**In plain English:** with EKS/GKE/AKS the provider runs and patches the **control plane** (API server, etcd, scheduler). You still own: **worker nodes** (unless using serverless modes), **add-ons** (CNI/CoreDNS/CSI versions), **upgrades timing**, **workload security**, **networking design (IP ranges)**, and **cost**. Learn your provider's version-support calendar, per-node Pod limits, and how its load balancers and IAM integrate.

| Topic | EKS | GKE | AKS |
|---|---|---|---|
| Control plane | AWS-managed, multi-AZ | Google-managed (zonal/regional) | Azure-managed |
| Node options | Managed node groups, self-managed, Fargate, Karpenter, **EKS Auto Mode** | Standard, **Autopilot** | Node pools, VMSS, **AKS Automatic** |
| CNI default | VPC CNI | VPC-native (alias IP), Dataplane V2 (Cilium) | Azure CNI / Overlay / Cilium |
| Pod identity | IRSA, **EKS Pod Identity** | Workload Identity Federation | Entra Workload Identity |
| LB | AWS Load Balancer Controller (ALB/NLB) | GCLB via Ingress/Gateway | Azure LB / App Gateway |
| Auth | IAM + access entries / aws-auth (legacy) | IAM + RBAC | Entra ID + Azure RBAC |
Know your provider's **upgrade/support windows**, **max pods/IP limits**, **LB/ingress integration**, and **what is NOT managed** (add-ons, nodes, CNI versions, quotas).

---

[← Previous: 12.6 Cost & capacity (FinOps)](../12_operations/06_cost_and_capacity_finops.md) | [Index](../README.md) | [Next: Check yourself (Parts 11-12) →](../12_operations/08_check_yourself_parts_11_12.md)
