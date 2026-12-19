[← Back to index](../README.md)

# 2.5 Extension interfaces: the three "I"s

**In plain English:** Kubernetes deliberately **does not hard-code** how to run containers, how to build the network, or how to attach storage. Instead it defines **standard plug-in interfaces** (like a USB port: any compliant device works).

| Interface | Question it answers | Examples of plug-ins |
|---|---|---|
| **CRI** | "How do I run containers?" | containerd, CRI-O |
| **CNI** | "How do Pods get network connectivity?" | Cilium, Calico, Flannel, AWS VPC CNI |
| **CSI** | "How do I create/attach storage?" | AWS EBS, GCE PD, Ceph, NFS drivers |

**Why this matters:** it explains why "Kubernetes networking" varies between clusters (it depends on the CNI) and why you must know which plug-ins your platform uses.

| Interface | Purpose | Examples |
|---|---|---|
| **CRI** | Runtime | containerd, CRI-O |
| **CNI** | Pod networking | Cilium, Calico, Flannel, AWS VPC CNI, Azure CNI, Weave(EOL) |
| **CSI** | Storage | EBS CSI, GCE PD, Ceph-CSI, Longhorn, NFS |
Others: **Device plugins** (GPUs), **DRA** (Dynamic Resource Allocation), **Admission webhooks**, **CRDs/Operators**, **Cloud provider interface**, **KMS provider** (secret encryption).

---

[← Previous: 2.4 Node components](../02_architecture/04_node_components.md) | [Index](../README.md) | [Next: 2.6 Cluster setup options →](../02_architecture/06_cluster_setup_options.md)
