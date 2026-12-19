[← Back to index](../README.md)

# 9.2 CSI architecture

**In plain English:** CSI (Container Storage Interface) is the standard that lets any storage vendor write a driver that works with Kubernetes. A driver has two halves: a **controller part** that talks to the storage system's API (create/delete/attach disks, snapshots, resize) and a **node part** (a DaemonSet) that formats and mounts the disk on the machine and bind-mounts it into the Pod's directory.

**The life of a volume, simply:** PVC created → provisioner asks the driver to create a disk → PV created and bound to the PVC → Pod scheduled to a node → disk **attached** to that node (cloud API call) → kubelet **mounts** it on the node → it is **bind-mounted** into the container. Features: online **expansion** (grow only, never shrink), **snapshots** (point-in-time copies you can restore from), **cloning**.


**Diagram: Dynamic provisioning with WaitForFirstConsumer**

```mermaid
sequenceDiagram
  participant U as User
  participant S as Scheduler
  participant P as external-provisioner
  participant D as CSI controller driver
  participant A as external-attacher
  participant K as kubelet and CSI node driver
  U->>U: create PVC and pod
  S->>S: schedule pod, node and zone chosen
  P->>D: CreateVolume in that zone
  D-->>P: volume id, PV created and bound
  A->>D: ControllerPublishVolume, attach to node
  K->>K: NodeStageVolume, format and mount global dir
  K->>K: NodePublishVolume, bind-mount into pod
  K->>K: start containers
```

```
 Controller side (Deployment/StatefulSet): external-provisioner, external-attacher, external-resizer, external-snapshotter
    + CSI driver controller service  → CreateVolume, DeleteVolume, ControllerPublishVolume (attach to node), snapshots, expand
 Node side (DaemonSet): node-driver-registrar + CSI driver node service → NodeStageVolume (format/mount to global dir),
    NodePublishVolume (bind-mount into pod dir)
 Flow: PVC created → provisioner creates PV → pod scheduled → attach-detach controller/attacher (VolumeAttachment) attaches disk to node
       → kubelet stage+publish → bind-mount into container
```
Features: **expansion** (online for most; PVC edit `requests.storage` upward only, shrink impossible), **snapshots** (`VolumeSnapshot`/`VolumeSnapshotClass`; restore by `dataSource` on new PVC), **cloning**, **topology awareness**, **volume health**, **VolumeAttributesClass** (modify IOPS/throughput online; GA in 1.34 **[verify]**).

---

[← Previous: 9.1 Model](../09_storage/01_model.md) | [Index](../README.md) | [Next: 9.3 Storage failure scenarios →](../09_storage/03_storage_failure_scenarios.md)
