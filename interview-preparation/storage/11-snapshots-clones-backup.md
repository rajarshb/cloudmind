# 11 · Snapshots, Clones and Backup

> **Level:** Intermediate → IC6
> **Goal:** Understand how snapshots work internally, how they differ from backup, and how to design a recovery strategy (including ransomware).

---

## 0. Start from zero: what is a snapshot, how can it be instant, and why isn't it a backup?

### 0.1 The problem

You want to be able to say "give me my data as it was at 9:00 this morning", before a bad deployment, an accidental `rm -rf`, or a ransomware infection. Copying 10 TB each hour is impossible. A **snapshot** gives you that point-in-time view **instantly and almost for free**. To see how, you need one picture of how a copy-on-write filesystem is laid out.

### 0.2 A filesystem is a tree of pointers

(See chapter 04.) A volume is a tree: a **root pointer** points to directory/indirect blocks, which point to data blocks.

```
root ──► [dir block] ──► [inode A] ──► data block A1, A2
                    └──► [inode B] ──► data block B1
```

### 0.3 The trick: never overwrite, always write elsewhere

In a **redirect-on-write** filesystem (NetApp WAFL, ZFS), when you change block B1 the system does **not** edit B1 in place. It:

1. Writes the new contents to a **new free block, B1′**.
2. Writes new copies of the blocks above it that must point to B1′ (the inode, the directory), each in free space.
3. Finally writes a **new root pointer** that references this new tree.

The old tree still exists, untouched, in the old blocks. **A snapshot is just "keep the old root pointer and don't free the blocks it references".**

```
Before change:           After changing B1 (and taking a snapshot before):

 root ─► I ─► B1          Snapshot root ─► I  ─► B1   (old, kept)
                          Active root   ─► I′ ─► B1′  (new)
                                          └─────► (A1, A2 shared by both trees)
```
- Taking the snapshot: copy one root pointer (a few KB): **instant, regardless of volume size**, and consumes **zero** extra space at that moment.
- Afterwards, only **changed** blocks consume extra space (the old B1 held by the snapshot plus the new B1′). Unchanged blocks (A1, A2) are shared.

### 0.4 The older way: copy-on-write (COW), and why it's slower

Some systems (e.g. Linux LVM snapshots) do the opposite: they let the new data **overwrite in place**, but first **copy the old block** to a side area for the snapshot. Each first write after a snapshot costs an extra read and an extra write. That's why heavy LVM snapshots slow a system down, and why redirect-on-write (no extra I/O) is preferred by modern arrays.

### 0.5 Worked example: space used by snapshots

A 1 TB volume, 20% of it (200 GB) changes daily. You keep 7 daily snapshots. A snapshot holds the old versions of blocks changed *since* it was taken. Roughly: day 1's snapshot holds 200 GB of replaced blocks, day 2's another (up to) 200 GB, and so on, so ~1.4 TB worst case (some blocks get changed repeatedly and are counted once). Takeaway: **snapshot space ≈ change rate × retention**, and a volume with churn (databases rewriting, VM swap, backups landing on it) can fill up from snapshots alone.

Also: deleting a 100 GB file that is held by a snapshot **frees nothing**, because the snapshot still references the blocks.

### 0.6 Restoring from a snapshot

- **Single file:** copy the old version out of the snapshot (it appears as a read-only hidden folder, e.g. `.snapshot/hourly.1/`).
- **Whole volume:** "revert/restore": the volume's active root pointer is set back to the snapshot root. Seconds for any size, because **no data is copied**, only a pointer is changed (everything written after the snapshot is discarded).

### 0.7 Why a snapshot is NOT a backup

![Failure domains](assets/25-failure-domains.svg)

A snapshot lives **in the same system**, using the same disks and the same admin credentials. So it does *not* protect against:

| Disaster | Does a snapshot help? |
|---|---|
| Accidentally deleted a file | ✅ Yes |
| Bad software update, corrupted data | ✅ Yes (roll back) |
| Whole storage array destroyed (fire, firmware bug, multiple disk failure) | ❌ No: snapshots die with the array |
| Attacker with admin rights deletes snapshots | ❌ Unless snapshots are *locked* (tamperproof) |
| Ransomware that encrypts files | ✅ Only if snapshots are intact / immutable |

A **backup** is a copy in a **different failure domain**: a different array, building, set of credentials, ideally immutable. Rule of thumb: the **3-2-1-1-0 rule**: 3 copies, 2 different media/systems, 1 off-site, 1 immutable/offline, 0 errors after *tested* restores.

### 0.8 Consistency: "which moment" matters

A snapshot freezes the disk at one instant, like cutting the power. For many programs that's fine (they recover from a crash). For databases it might catch a half-written transaction. So we distinguish:

- **Crash-consistent:** as if the power failed at that instant (the database replays its log).
- **Application-consistent:** the application is told to flush and pause for a second so the snapshot is clean (databases' backup mode, Windows VSS, NetApp SnapCenter).
- **Consistency group:** if a database uses several volumes (data + log), take the snapshot of **all** at the *same* instant so they match.

### 0.9 Snapshot + replication = efficient backup

Because a snapshot knows exactly which blocks changed since the previous one, you can send **only those changed blocks** to a second system. That is the idea behind NetApp **SnapMirror/SnapVault** (chapter 15): a full copy once, then small increments forever, each leaving a point-in-time copy at the other end.

### 0.10 The recovery vocabulary

- **RPO (Recovery Point Objective):** how much data you can afford to lose, measured in time. "Hourly snapshots" means RPO ≈ 1 hour.
- **RTO (Recovery Time Objective):** how long you can be down. Restoring 100 TB by copying may take days; reverting a snapshot takes seconds.
- Design backups from the **restore** side: "how fast can I get back?" is the question that matters, and it's the one most people never test.

---

## 1. Snapshot mechanisms (reference section)


| Technique | How | Write cost | Examples |
|---|---|---|---|
| **Copy-on-write (COW) snapshot** | On first overwrite, copy the *old* block to a snapshot area, then overwrite in place | **Extra read + write** per first overwrite | LVM snapshots, older arrays, VMware redo logs |
| **Redirect-on-write (ROW)** | New writes go to *new* locations; old blocks remain referenced by the snapshot | **None** (metadata only) | **NetApp WAFL**, ZFS, Btrfs, Pure |
| **Split mirror / clone** | Full physical copy then detach | Capacity ×2, slow | Legacy BCV/clone |
| **Continuous data protection (CDP)** | Journal of every write; roll back to any point in time | Journal overhead | Zerto, RecoverPoint |

### 1.1 How WAFL snapshots work (the canonical ROW design)

![Redirect-on-write snapshot](assets/06-row-snapshot.svg)
WAFL is a tree of blocks rooted at the **root inode / fsinfo block**. A snapshot is **a copy of the root inode** (a few KB) plus a mark that its blocks must not be freed. New writes allocate new blocks and update pointers up the tree to a **new root** at the next **consistency point (CP)**. Old tree = snapshot. Creation is instant, space initially zero.

```
Active FS root ─┐
                ├─ indirect → data A'  (new)
Snapshot root ──┘     └────── data A   (old, retained)
```
Up to **1023 snapshots per volume** in ONTAP.

## 2. Snapshots vs clones vs backups

| | Snapshot | Clone | Backup |
|---|---|---|---|
| Location | Same system/failure domain | Same system | **Separate** system/media (ideally different site, credentials, immutable) |
| Writable | No | Yes | Depends |
| Survives array loss | **No** | No | **Yes** |
| Survives admin error/ransomware | Partially (if admin account compromised, snapshots can be deleted) | No | Yes if immutable/air-gapped |
| Speed to recover | Seconds | Seconds | Minutes–days |

> **Golden rule:** *A snapshot on the same array is not a backup.* A real backup is a copy on a different failure domain.

## 3. 3-2-1-1-0 rule
- **3** copies of data; **2** different media/systems; **1** off-site; **1** immutable/air-gapped; **0** errors after **verified restore tests**.

## 4. Consistency levels
- **Crash-consistent:** like a power loss; DBs recover from logs.
- **Application-consistent:** app is quiesced (VSS on Windows, pre/post scripts, DB hot-backup mode, VMware quiesce, **NetApp SnapCenter**) before snapshot.
- **Filesystem-consistent:** `fsfreeze`.
- Multi-volume apps (DB data + logs on separate LUNs) need a **consistency group** (ONTAP CG) so snapshots are atomic across volumes.

## 5. NetApp snapshot management
```
cluster1::> volume snapshot create -vserver svm1 -volume vol1 -snapshot hourly.manual
cluster1::> volume snapshot show -vserver svm1 -volume vol1
cluster1::> volume snapshot policy show
cluster1::> volume modify -vserver svm1 -volume vol1 -snapshot-policy default-1weekly
cluster1::> volume snapshot restore -vserver svm1 -volume vol1 -snapshot hourly.2026-12-18_1305    # revert entire volume (destructive to later changes)
cluster1::> volume snapshot restore-file -vserver svm1 -volume vol1 -snapshot <snap> -path /dir/file
cluster1::> volume snapshot autodelete modify -volume vol1 -enabled true -trigger volume -target-free-space 15 -delete-order oldest_first
cluster1::> volume snapshot compute-reclaimable -volume vol1 -snapshots snap1,snap2
```
- **Client self-service:** NFS `.snapshot` directory; Windows **Previous Versions** (`~snapshot`). Control with `-snapdir-access`.
- **Snapshot reserve:** percentage (default 5%) of volume carved for snapshots (can be 0 for some use-cases).
- **Tamperproof snapshots (ONTAP ≥ 9.12):** snapshot **locking** with `-snaplock-expiry-time` prevents deletion even by admins (compliance clock).
- **Autonomous Ransomware Protection (ARP):** ML-based entropy/extension/file-activity detection; automatically takes snapshot when an attack pattern is detected.

## 6. Backup architectures

| Model | Description | Use |
|---|---|---|
| **Host/agent-based** | Backup agent reads data | Legacy, heavy |
| **Array-integrated (snapshot-based)** | Application-consistent snapshot, then **SnapVault/SnapMirror vault** to secondary | Fast, space-efficient (block-level incremental forever) |
| **NDMP** | Backup server instructs filer to stream to tape/target | NAS legacy |
| **Image-level for VMs** | Hypervisor APIs + CBT (changed block tracking) | VMware/Hyper-V |
| **Cloud/object backup** | Backup software → S3 with immutability | Veeam, Commvault, Rubrik, Cohesity, **NetApp BlueXP backup & recovery** |

**Backup metrics:** backup window, **change rate** (daily churn %), retention (GFS: daily/weekly/monthly/yearly), dedupe ratio, **restore throughput** (often the neglected number), **RPO/RTO per tier**.

## 7. Ransomware resilience (modern IC6 topic)
Layers:
1. **Prevent:** least privilege, MFA on admin consoles, separate admin identity for storage, disable SMBv1, patch.
2. **Detect:** ARP on volumes, entropy anomaly alerts, audit logging, Active IQ Unified Manager/Cloud Insights.
3. **Protect:** immutable snapshots (tamperproof/SnapLock), **vault** copy in a different security domain (SnapMirror/SnapVault to isolated cluster, possibly with air-gap schedule), multi-admin verification (**MAV** in ONTAP: destructive commands need second approver), retention locks.
4. **Recover:** tested playbook; restore priority list; **clean room** validation; restore throughput measured; offline copies of keys/runbooks.

## 8. Backup/restore verification
- Automated **restore tests** (random sample monthly, full DR-drill yearly).
- Checksums, catalog consistency; DB **DBCC CHECKDB / RMAN validate**.
- Document recovery steps; measure actual RTO vs target.

## 9. Interview Q&A chain

1. **"How do snapshots work on WAFL vs LVM?"** → ROW vs COW write cost; pointer tree; consistency point; limit 1023.
2. **"Is a snapshot a backup?"** → No (same failure domain); when is it enough (operational recovery) and when not.
3. **"Design backups for a 200 TB Oracle DB, RPO 15 min, RTO 1 h."** → App-consistent array snapshots (hourly) + archive log shipping every 5–15 min + SnapMirror/vault to secondary (async), test restores/clones, consider SnapMirror Synchronous or Active Sync if RPO ≈ 0, maintain separate immutable copy, size restore bandwidth (200 TB in 1 h is impossible by copy → use **clone/mount from snapshot**).
4. **"Ransomware hit; shares encrypted."** → Isolate, stop replication of encrypted data, identify blast radius & patient zero, restore from last clean immutable snapshot (`restore-file` or volume restore vs clone to inspect), rotate credentials, root-cause.

## Key takeaways

- **ROW snapshots (WAFL)** are instant and space-efficient; COW snapshots cost writes.
- Snapshots protect from logical errors, **not** from loss of the array or compromised admin credentials.
- Plan for **restore speed** and **immutability**; test restores regularly.
