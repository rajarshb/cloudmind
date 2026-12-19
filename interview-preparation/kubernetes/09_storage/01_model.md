[← Back to index](../README.md)

# 9.1 Model

<p align="center">
  <img src="../assets/pv_pvc_sc.svg" alt="Animated dynamic storage provisioning from PVC to cloud disk" width="900">
</p>
<p align="center"><sub><b>Animated:</b> Dynamic storage: from a claim to a real disk</sub></p>


## Understanding PV, PVC and StorageClass (plain English)

Three objects, three roles:
- **PersistentVolume (PV):** a piece of **actual storage** in the cluster (a cloud disk, an NFS export). *Cluster-scoped.*
- **PersistentVolumeClaim (PVC):** an app's **request** for storage: "I need 50 Gi, ReadWriteOnce, fast class." *Namespaced.* A Pod then mounts the **PVC**, never the PV directly.
- **StorageClass:** a **template** describing *how to create* storage on demand ("type gp3, encrypted, in the Pod's zone"). With a StorageClass, creating a PVC **automatically creates a PV**: *dynamic provisioning*.

> **Analogy: renting warehouse space.** The PV is a physical storage unit. The PVC is your *rental request* ("I need 50 m², dry"). The StorageClass is the *rental agency's catalog* ("premium climate-controlled," "economy") that builds or finds a unit matching your request.

**Access modes:**
| Mode | Meaning | Typical backend |
|---|---|---|
| `ReadWriteOnce` (RWO) | Mounted read-write by **one node** at a time | Block disks (EBS, PD) |
| `ReadWriteOncePod` (RWOP) | Read-write by exactly **one Pod** | Block disks, CSI |
| `ReadOnlyMany` (ROX) | Read-only by many nodes | NFS, some others |
| `ReadWriteMany` (RWX) | Read-write by many nodes at once | NFS, EFS, CephFS, Azure Files |

**Reclaim policy:** what happens to the disk when the PVC is deleted. `Delete` (default for dynamic): **the disk and data are destroyed.** `Retain`: the disk is kept for manual recovery. Know this before deleting PVCs.

**`WaitForFirstConsumer`:** many disks are tied to one availability zone. If the disk is created *before* the Pod is scheduled, it might land in a different zone than the node the scheduler chooses ("volume node affinity conflict"). This binding mode delays creation until the Pod is placed, then creates the disk in that zone.

**Other volume types you will see:** `emptyDir` (scratch space that lives as long as the Pod; `medium: Memory` uses RAM and counts toward the memory limit), `hostPath` (a folder on the node: risky), `configMap`/`secret`/`projected` (files from config), `nfs`, and ephemeral volumes.


**Diagram: PVC, PV and StorageClass**

```mermaid
flowchart LR
  POD["Pod"] --> PVC["PVC: namespaced request"] -->|"binds 1:1"| PV["PV: cluster-scoped supply"]
  SC["StorageClass"] --> PROV["CSI provisioner"] -->|"creates disk via cloud API"| PV
  PV --> DISK[("Cloud disk, NFS or Ceph")]
```

```
 Pod ──mounts──► PersistentVolumeClaim (PVC; namespaced "request": size, accessMode, class)
                        │ binds 1:1
                        ▼
                 PersistentVolume (PV; cluster-scoped "supply": the actual disk)
                        ▲ created statically by admin  OR dynamically by:
                 StorageClass ──► CSI external-provisioner ──► cloud API creates disk
```
Volume types: `emptyDir` (node-local scratch, lives with pod; `medium: Memory` = tmpfs counts to memory limit), `hostPath` (node path; security risk), `configMap/secret/projected/downwardAPI`, `persistentVolumeClaim`, `nfs`, `csi` (inline ephemeral), generic **ephemeral volumes** (per-pod PVC lifecycle), `image` volumes (OCI artifact as volume, newer **[verify]**).

**Access modes**: `ReadWriteOnce` (RWO, one **node**), `ReadOnlyMany`, `ReadWriteMany` (RWX: NFS/EFS/CephFS/Filestore/Azure Files), `ReadWriteOncePod` (RWOP, exactly one pod; GA 1.29).
**Reclaim policy**: `Delete` (default for dynamic: disk is destroyed with PVC!) vs `Retain`.
```yaml
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata: {name: fast-ssd}
provisioner: ebs.csi.aws.com
parameters: {type: gp3, iops: "6000", throughput: "250", encrypted: "true"}
volumeBindingMode: WaitForFirstConsumer     # topology-aware
allowVolumeExpansion: true
reclaimPolicy: Delete
mountOptions: [noatime]
---
apiVersion: v1
kind: PersistentVolumeClaim
metadata: {name: data}
spec:
  accessModes: [ReadWriteOnce]
  storageClassName: fast-ssd
  resources: {requests: {storage: 50Gi}}
```

---

[← Previous: Part 9 Overview](../09_storage/00_overview.md) | [Index](../README.md) | [Next: 9.2 CSI architecture →](../09_storage/02_csi_architecture.md)
