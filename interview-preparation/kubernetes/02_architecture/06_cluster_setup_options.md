[← Back to index](../README.md)

# 2.6 Cluster setup options

**Which should a beginner choose?** Use **kind** (Kubernetes in Docker) or **minikube** on your laptop for learning: free, fast, disposable. In a company you will almost certainly use a **managed service** (EKS, GKE, AKS): the cloud provider runs and patches the control plane, and you manage worker nodes and workloads. **kubeadm** and "Kubernetes the Hard Way" are for understanding what managed services hide; doing "the Hard Way" once is one of the best learning exercises.

| Option | Notes |
|---|---|
| **kind** / **minikube** / **k3d** / Docker Desktop | Local labs. kind = K8s nodes as Docker containers |
| **kubeadm** | Reference bootstrap tool (`kubeadm init`, `join`, `upgrade`) |
| **Managed**: EKS, GKE, AKS, (OKE, DOKS, LKE) | Provider runs control plane; you manage nodes (or use Autopilot/Fargate/Karpenter/Auto Mode) |
| **Rancher/RKE2, k3s, OpenShift, Talos, Cluster API** | Distros / lifecycle tools |
| **Kubernetes the Hard Way** | Learn every cert and flag. Strongly recommended once. |

Quick lab:
```bash
kind create cluster --name lab --config - <<YAML
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
nodes:
- role: control-plane
- role: worker
- role: worker
YAML
kubectl cluster-info --context kind-lab
```

---

[← Previous: 2.5 Extension interfaces: the three "I"s](../02_architecture/05_extension_interfaces_the_three_i_s.md) | [Index](../README.md) | [Next: 2.7 PKI & certificates (kubeadm layout) →](../02_architecture/07_pki_and_certificates_kubeadm_layout.md)
