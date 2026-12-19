[← Back to index](../README.md)

# 9.3 Storage failure scenarios

**Reading the table:** most storage problems are about *where* (zones/nodes), *who else holds it* (a block disk can attach to only one node; a node that died may still "hold" it for several minutes: "Multi-Attach error"), or *how much* (space or inodes). Always take **backups** and *test restoring them*; a backup that has never been restored is only a hope.

| Symptom | Cause / fix |
|---|---|
| PVC `Pending` | No default StorageClass, wrong class name, provisioner down, quota exceeded, `WaitForFirstConsumer` waiting for a pod |
| Pod `ContainerCreating` "Multi-Attach error for volume" | RWO disk still attached to old node (node died, or force-deleted pod); wait for detach (≈6 min timeout), fix attach-detach controller, non-graceful shutdown taint |
| Pod stuck Pending "volume node affinity conflict" | Zonal PV (e.g., EBS in us-east-1a) but pod can only schedule elsewhere; use WaitForFirstConsumer; spread statefulsets via zone-aware pools |
| "no space left on device" with free GBs | **inodes** exhausted, or ephemeral-storage, or sparse files; `df -i` |
| Data lost after deleting StatefulSet/PVC | reclaimPolicy Delete; mitigate with `Retain`, backups (Velero + CSI snapshots, native snapshots), `persistentVolumeClaimRetentionPolicy: Retain` |
| fsGroup slow startup on huge volumes | recursive chown; use `fsGroupChangePolicy: OnRootMismatch` |

Backup/DR: **Velero** (resources + PV snapshots/file-level via restic/kopia), CSI snapshots, DB-native backups (PITR), cross-region replication, regularly **test restores**.

---

[← Previous: 9.2 CSI architecture](../09_storage/02_csi_architecture.md) | [Index](../README.md) | [Next: Part 10 Overview →](../10_security/00_overview.md)
