# 16 · NetApp Provisioning Recipes: SAN, NAS, VMware, Databases, Kubernetes

> **Level:** Intermediate → Advanced
> **Goal:** Hands-on, end-to-end recipes for the common ways ONTAP is consumed, with the *why* and the best practices.

---

## 0. Start from zero: the pattern behind every "give me storage" request

Whether you're asked for a database disk, a shared folder or Kubernetes storage, the steps are the same five. Learn the pattern once and every recipe below is just the pattern with protocol-specific details.

### 0.1 The five-step provisioning pattern

```
① CONTAINER   Create the storage object          (volume → LUN / namespace / share / export)
② ACCESS      Say who may use it                  (igroup / export policy / share ACL)
③ PATH        Make sure a network route exists    (LIFs, zoning, VLANs, correct IP/MTU)
④ HOST SETUP  Make the client discover and use it (rescan, multipath, mount, format)
⑤ PROTECT     Snapshots, replication, QoS, monitoring
```
Most "I can't see my disk/share" problems are a missing or wrong step ②, ③ or ④. When troubleshooting, **walk the five steps in order.**

### 0.2 Block provisioning (a database server needs a disk), explained

**What the DBA asks:** "I need 800 GB of fast disk for Oracle."

1. **Container:** create a **volume** (the ONTAP unit that carries snapshots/replication), then a **LUN** inside it. *Why both?* The volume is the policy boundary (snapshot schedule, QoS); the LUN is the block device the server sees. Typically 1 LUN per volume, and **separate volumes for data and redo logs** because they need different snapshot and replication treatment.
2. **Access:** create an **igroup** (initiator group), a list of the server's FC WWPNs or iSCSI IQN/NVMe NQN, and **map** the LUN to it with a LUN ID. *Why?* Without it, the LUN is invisible to everyone (LUN masking, chapter 06).
3. **Path:** for FC the server's HBA ports and the array's FC LIF ports must be in the same **zone** on both fabrics; for iSCSI there must be reachable iSCSI LIFs on a VLAN with matching MTU.
4. **Host setup:** rescan the SCSI bus; confirm `multipath -ll` shows the expected paths (2 optimised + 2 non-optimised on a 2-node HA pair); create a filesystem (or give it to ASM/LVM).
5. **Protect:** snapshot policy (app-consistent via SnapCenter for databases), SnapMirror to DR, QoS ceiling so a runaway job can't starve neighbours.

**Check your understanding:** why 2 optimised + 2 non-optimised paths? Two fabrics × (owning node paths = optimised) and (partner node paths = non-optimised, via ALUA, chapter 06).

### 0.3 NAS provisioning (a team needs a shared folder)

1. **Container:** a volume with a **junction path** (where it appears in the SVM's namespace) and the right **security style** (UNIX for NFS, NTFS for SMB).
2. **Access:** NFS → an **export policy** with client IP rules (read-only / read-write / root squash). SMB → a **share** plus NTFS permissions and an AD-joined CIFS server.
3. **Path:** a NAS **LIF** (IP) on the right VLAN; DNS name; SMB needs time sync and AD reachability for Kerberos.
4. **Host setup:** `mount -t nfs ...` or map a network drive; check mount options.
5. **Protect:** snapshots exposed to users (`.snapshot`, "Previous Versions"), quotas, replication.

### 0.4 VMware, databases, Kubernetes: same pattern, different wrappers

- **VMware:** a datastore is just ③ block (VMFS on a LUN) or ④ NFS export mounted by every ESXi host. The vSphere plugin ("ONTAP tools") automates steps ①-④. VM-level snapshots/clones use the array's features.
- **Databases:** the *layout* is the design: separate volumes for **data**, **logs**, **archive**, because logs are small, latency-critical and written sequentially, data is large and random, archive is write-once. That layout also lets you snapshot/replicate them differently.
- **Kubernetes:** an application asks for a **PersistentVolumeClaim**; **Trident** (a CSI driver) performs steps ①-④ automatically against ONTAP. A **StorageClass** is the menu ("gold = NVMe block, silver = NFS"). Snapshots and clones map to ONTAP's.

### 0.5 Why QoS exists (the noisy-neighbour problem)

On shared storage, one team's runaway job (a copy, a backup, an analytics query) can consume all IOPS and hurt everybody. **QoS (Quality of Service)** puts a **ceiling** on a volume's IOPS or MB/s (or a **floor** to guarantee a minimum). **Adaptive QoS** scales the limits with volume size (e.g. 5,000 IOPS per TB), so a growing volume keeps proportionate performance.

### 0.6 Good habits you should adopt immediately

- Use the vendor's **host utilities** and the **Interoperability Matrix** (IMT): wrong HBA firmware, multipath settings or OS versions cause "storage" incidents.
- **Thin-provision at one layer only** (usually the array).
- **Name things consistently** (`vol_<app>_<role>`), so a tired operator at 3 a.m. can tell data from logs.
- **Test failover** (pull a cable on a test host) *before* go-live: you want to know that multipath works while it is calm.

---

## 1. Recipe: FC LUN for a Linux database host (reference section)


**Pre-reqs:** dual FC fabrics zoned (host WWPN ↔ **ONTAP FC LIF WWPNs** via NPIV), Host Utilities installed (`netapp_linux_unified_host_utilities`), multipath configured, IMT verified.

```
# --- ONTAP ---
vserver fcp create -vserver svm_db   (or "vserver fcp show")
network interface create -vserver svm_db -lif fc_n1_1a -data-protocol fcp -home-node node1 -home-port 1a
network interface create -vserver svm_db -lif fc_n1_1b -data-protocol fcp -home-node node1 -home-port 1b
network interface create -vserver svm_db -lif fc_n2_1a -data-protocol fcp -home-node node2 -home-port 1a
network interface create -vserver svm_db -lif fc_n2_1b -data-protocol fcp -home-node node2 -home-port 1b
volume create -vserver svm_db -volume vol_ora_data -aggregate aggr1_n1 -size 1TB -space-guarantee none -snapshot-policy none -percent-snapshot-space 0
lun create -vserver svm_db -path /vol/vol_ora_data/lun_data1 -size 800GB -ostype linux -space-reserve disabled
igroup create -vserver svm_db -igroup ig_ora01 -protocol fcp -ostype linux -initiator 10:00:00:90:fa:aa:bb:01,10:00:00:90:fa:aa:bb:02
lun mapping create -vserver svm_db -path /vol/vol_ora_data/lun_data1 -igroup ig_ora01 -lun-id 10
lun mapping add-reporting-nodes -vserver svm_db -path /vol/vol_ora_data/lun_data1 -igroup ig_ora01 -destination-aggregate aggr1_n2  # SLM: adds HA partner paths when moving volumes
# --- Host ---
rescan-scsi-bus.sh -a ; multipath -ll        # expect 2 optimised + 2 non-optimised paths
sanlun lun show -p                           # NetApp Host Utilities view (ALUA state)
```
**Best practices:** one LUN per volume (or few) for simpler snapshots/QoS; put DB **data, redo/logs, archive** on separate volumes for different snapshot/replication policies (**use a consistency group** if you need atomic multi-volume snapshots); `space-reserve disabled` + thin volume; set **ostype** correctly (alignment/behaviour); **SLM** (Selective LUN Map) is default: only owning node + HA partner report paths.

## 2. Recipe: iSCSI LUN (with CHAP)

```
vserver iscsi create -vserver svm_app -target-alias svm_app
network interface create -vserver svm_app -lif iscsi_n1_a -data-protocol iscsi -home-node node1 -home-port a0a-200 -address 10.20.0.11 -netmask 255.255.255.0
network interface create -vserver svm_app -lif iscsi_n2_a ... (one per node, per VLAN/fabric)
igroup create -vserver svm_app -igroup ig_k8s01 -protocol iscsi -ostype linux -initiator iqn.1994-05.com.redhat:node01
vserver iscsi security create -vserver svm_app -initiator-name iqn.1994-05.com.redhat:node01 -auth-type CHAP -user-name u -outbound-user-name ...
vserver iscsi interface show ; vserver iscsi session show
```
Host: configure `/etc/iscsi/iscsid.conf` (CHAP, `replacement_timeout=5`), discover/login to **all LIFs on both nodes**, multipath with `prio ontap`.
Network: dedicated VLANs/IPspace, MTU 9000, no LACP on host NICs for storage, two independent switches.

## 3. Recipe: NVMe/TCP or NVMe/FC namespace
```
vserver nvme create -vserver svm_ai
vserver nvme subsystem create -vserver svm_ai -subsystem ss_gpu01 -ostype linux
vserver nvme namespace create -vserver svm_ai -path /vol/vol_nvme/ns1 -size 2TB -ostype linux
vserver nvme subsystem host add -vserver svm_ai -subsystem ss_gpu01 -host-nqn nqn.2014-08.org.nvmexpress:uuid:xxxx
vserver nvme subsystem map add -vserver svm_ai -subsystem ss_gpu01 -path /vol/vol_nvme/ns1
network interface create -vserver svm_ai -lif nvme_tcp_n1 -data-protocol nvme-tcp -home-node node1 -home-port e4a ...
```
Host: `nvme discover/connect-all`, check `nvme list-subsys` for **ANA states**, `modprobe nvme_tcp`, set `nvme_core multipath=Y`, queue/iopolicy.

## 4. Recipe: NFS export for Linux clients (home dirs/ shared data)

```
vserver nfs create -vserver svm_nas -v3 enabled -v4.1 enabled
volume create -vserver svm_nas -volume vol_home -aggregate aggr1_n1 -size 5TB -junction-path /home -security-style unix -unix-permissions ---rwxr-xr-x
vserver export-policy create -vserver svm_nas -policyname linux_clients
vserver export-policy rule create -vserver svm_nas -policyname linux_clients -clientmatch 10.0.0.0/8 -rorule sys -rwrule sys -superuser none -allow-suid false
volume modify -vserver svm_nas -volume vol_home -policy linux_clients
# Client
mount -t nfs -o vers=4.1,hard,nconnect=8,rsize=1048576,wsize=1048576,noatime svm-nas-lif:/home /home
```
**Best practice:** one LIF per node, round-robin DNS or **SVM-wide DNS load balancing** (`-dns-zone`), directory services via LDAP (`vserver services name-service ldap`), set **NFSv4 ID domain** equal on client/server, enable **pNFS** for large streaming workloads, **FlexGroup** for single-namespace scale.

## 5. Recipe: SMB share for Windows

```
vserver cifs create -vserver svm_nas -cifs-server FS01 -domain corp.example.com -ou "OU=Storage"
volume create -vserver svm_nas -volume vol_dept -aggregate aggr1_n1 -size 2TB -junction-path /dept -security-style ntfs
vserver cifs share create -share-name dept$ ... -share-properties oplocks,browsable,changenotify,access-based-enumeration,continuously-available
vserver cifs options modify -smb2-enabled true -smb3-enabled true -is-signing-required true
vserver cifs share access-control modify -share dept$ -user-or-group Everyone -permission Full_Control   # share-level wide, NTFS ACLs do real work
```
Add **BranchCache/ODX/offloads** if needed; for Hyper-V/SQL, use **SMB3 Continuously Available** + `vserver cifs options modify -is-multichannel-enabled true`; use **volume-level SMB encryption** where required.

## 6. Recipe: VMware vSphere

| Option | When | Notes |
|---|---|---|
| **NFS datastore** | Simplicity, large thin datastores | NFS v3 (or 4.1 with Kerberos), VAAI-NAS plugin, `-superuser sys`, export policy per ESXi vmkernel IPs, one LIF per node |
| **FC/iSCSI VMFS datastore** | Standard block | `ostype vmware`, `igroup` per ESXi cluster (all hosts), ALUA with **VMW_SATP_ALUA** and the Round Robin path policy (**VMW_PSP_RR**); apply the ONTAP tools/NetApp recommended host settings |
| **vVols** | Per-VM storage policies | ONTAP tools provider (VASA); snapshots/cloning per VM |
| **NVMe/FC / NVMe/TCP (vSphere 8)** | Lower latency | HPP, namespace-based datastores |
| **ONTAP tools for VMware (OTV)** | Provision, apply best-practice host settings | Includes VASA, SRA for SRM |
| **VAAI primitives:** XCOPY (offloaded clones), ATS (atomic locking), Write Same (zero), UNMAP (reclaim) | | Verify with `esxcli storage core device vaai status get` |
| **SCV (SnapCenter Plug-in for VMware)** | VM-consistent snapshots, backup/restore | |

Design hints: separate datastores for different snapshot/replication/QoS policies, thin-provision at one layer (usually array), keep **datastore latency < 1–2 ms (flash)**, balance with SIOC/Storage DRS carefully (not always useful with all-flash).

## 7. Recipe: Databases (Oracle / SQL Server / PostgreSQL)
- **Layout:** separate volumes for data, redo logs, archive logs, temp (optional), and OS/binaries. Different snapshot/SnapMirror schedules per role.
- **Oracle:** **dNFS** over NFSv3/4.1 (multiple paths) or ASM on FC LUNs; `filesystemio_options=setall`; block size 8 K; **hot backup mode** + SnapCenter; redo on low-latency volume.
- **SQL Server:** NTFS 64 KiB allocation unit, LUN alignment (`ostype windows_2008`), VSS via **SnapCenter**, SMB3 CA shares as an alternative.
- **PostgreSQL:** XFS, separate WAL, `pg_start_backup/pg_backup_start` + snapshot, replication for HA.
- **Sizing:** latency target (log writes < 1 ms), IOPS at p95, QoS ceilings for non-prod clones.
- **Cloning for dev/test:** FlexClone from snapshot (TB in seconds); mask data; QoS-cap clone workloads.

## 8. Recipe: Kubernetes with Trident (CSI)

```yaml
# StorageClass using ontap-nas (or ontap-san, ontap-nas-flexgroup)
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata: { name: ontap-nas-gold }
provisioner: csi.trident.netapp.io
parameters: { backendType: "ontap-nas", snapshots: "true", provisioningType: "thin", fsType: "nfs" }
allowVolumeExpansion: true
---
kind: PersistentVolumeClaim
apiVersion: v1
metadata: { name: pvc-app }
spec: { accessModes: [ReadWriteMany], resources: { requests: { storage: 100Gi } }, storageClassName: ontap-nas-gold }
```
- **Trident backends** (`TridentBackendConfig`) point to an SVM with credentials, LIF data protocol, aggregate/ labels, QoS policy, export policy.
- Features: **PVC cloning (FlexClone)**, **VolumeSnapshots**, expansion, RWX (NFS), RWO block (iSCSI/NVMe), **Trident protect** (backup/DR for apps), import existing volumes.
- Gotchas: export policy per node IPs (Trident manages rules), multipath config on nodes for iSCSI, snapshot reserve, volume name collisions, orphaned PVs after namespace deletion.

## 9. Recipe: Quality of Service
```
qos policy-group create -policy-group pg_dev -vserver svm_app -max-throughput 5000iops,200MB/s
volume modify -vserver svm_app -volume vol_dev01 -qos-policy-group pg_dev
qos adaptive-policy-group create -policy-group apg_gold -vserver svm_app -expected-iops 5000iops/TB -peak-iops 20000iops/TB -absolute-min-iops 500iops -peak-iops-allocation used-space
qos statistics workload latency show -iterations 5   (what part of latency is in the QoS/“delay center”?)
```
Latency "centers" shown: Network, Cluster Interconnect, Data (WAFL), Disk, **QoS Policy/QoS Min**, NVRAM transfer, cloud, etc. – a unique ONTAP strength for pinpointing where time is spent.

## 10. Interview Q&A chain

1. **"Why separate data and log LUNs/volumes for a DB?"** → Different I/O patterns, snapshot/replication needs, QoS, restore granularity, consistency group for atomic snapshots.
2. **"What is SLM and why does it matter when moving a volume?"** → LUN reports paths only from owning/partner nodes; after moving to another HA pair, add reporting nodes before the move to avoid path loss.
3. **"NFS or block datastore for VMware on ONTAP?"** → Operational simplicity vs multipath/VMFS; both solid; consider features (vVols, VAAI, NVMe), skill set, scale, per-VM restore.
4. **"A PVC is stuck ContainerCreating with mount errors."** → Export policy/IP, firewall, NFS version, multipath/iSCSI sessions, Trident backend credentials/events (`tridentctl logs`, `kubectl describe pvc/pod`).

## Key takeaways

- Every provisioning path = **volume → LUN/namespace/share → access control (igroup/export/ACL) → network path → host config**. Learn the pattern, then the protocol specifics.
- Align layouts to **protection and performance policies** (separate data/log/archive volumes).
- Use vendor host utilities and IMT; wrong host settings are a leading cause of "storage" incidents.
