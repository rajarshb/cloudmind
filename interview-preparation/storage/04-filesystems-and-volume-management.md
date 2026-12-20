# 04 · Filesystems, Volume Management and Multipathing

> **Level:** Beginner → Advanced
> **Goal:** Understand what sits between an application and a LUN/export, and how to manage it on a host. (Pairs with the Linux guide chapters 03 and 11.)

---

## 0. Start from zero: what is a filesystem, why do we need one, and how does an inode find your data?

### 0.1 What a disk gives you (and what it doesn't)

From chapter 01 you know a disk is a long list of numbered blocks: "read block 9,502,721", "write block 12". That is all it understands. It has **no idea** what a file, a folder or a filename is.

Imagine a library where the books have been thrown on shelves with only shelf numbers, and there is no catalogue. To find "Moby Dick" you'd read every book. Humans and programs need **names, folders, permissions and "where is it?"** and the disk offers none. The **filesystem** is that catalogue: software that sits between programs and the raw numbered blocks.

### 0.2 The six jobs of a filesystem

| # | Problem without a filesystem | What the filesystem provides |
|---|---|---|
| 1 | "Which block holds my report?" | **Names → blocks** mapping |
| 2 | Thousands of files; need organisation | **Directories** (folders) |
| 3 | Which blocks are free? | **Free-space tracking** |
| 4 | Who may read or change this? | **Permissions, owner, timestamps** (metadata) |
| 5 | Power fails halfway through a write | **Crash consistency** (journal or copy-on-write) |
| 6 | Reading the disk each time is slow | **Caching in RAM** (the "page cache") |

### 0.3 The inode: a file's ID card

For every file, the filesystem keeps one small fixed-size record called an **inode** (index node). It holds *everything about the file except its name*:

```
INODE #1835021
  type:        regular file
  owner/group: root / root        permissions: rw-r--r--
  size:        221 bytes
  timestamps:  created, modified, accessed
  link count:  1
  data location:  → extent: start block 9,502,721, length 1 block
```

Key insight: **the file's name is NOT in the inode.** Names live in **directories**. A directory is just a special file containing a table of `name → inode number`:

```
Directory /etc  (itself an inode with data blocks):
   name          inode number
   passwd   →    1835010
   hosts    →    1835021      ← "hosts" is just a label pointing at inode 1835021
   fstab    →    1835033
```

That separation is why you can have **two names for one file** (hard links: two directory entries, same inode) and why **renaming** is instant (only a directory entry changes, no data moves).

### 0.4 How the inode locates the data blocks

The inode holds a **map from file position to disk blocks**. There are two main designs:

**(a) Block pointers (older: ext2/ext3).** The inode has ~12 direct pointers to data blocks, then a pointer to an *indirect block* (a block full of pointers), then double and triple indirect, for bigger files.

```
inode → [ptr1][ptr2]...[ptr12] ──► 12 data blocks directly   (12 × 4 KB = 48 KB)
        [indirect ptr]  ──► block of 1024 pointers ──► 1024 data blocks  (+4 MB)
        [double indirect] ─► ... (+4 GB) ;  [triple indirect] ─► ... (+4 TB)
```
Small files need no extra reads; huge files need extra pointer-block reads.

**(b) Extents (modern: ext4, XFS, NTFS).** Instead of listing every block, store "starting at block X, the next N blocks": `(start = 9,502,721, length = 256)` describes 1 MB with one entry. Compact and fast, and it works great because filesystems try to keep files contiguous.

### 0.5 Worked example: `cat /etc/hosts`, from name to spinning/flash media

```
Step 1  Start at the root directory "/". Its inode number is always known (2 on ext4).
Step 2  Read inode 2 → find where the data blocks of "/" are → read them →
        directory table says:  etc → inode 1835009.
Step 3  Read inode 1835009 (directory "etc") → read its blocks →
        table says:  hosts → inode 1835021.
Step 4  Read inode 1835021 → check permission (am I allowed?), size = 221 bytes,
        data = extent (start block 9,502,721, length 1).
Step 5  Read block 9,502,721 from the device → 4,096 bytes, first 221 are the file.
Step 6  Block 9,502,721 × 8 sectors/block = sector 76,021,768 on the device
        → the disk translates this into the physical location (HDD: platter/track/sector;
        SSD: FTL map → flash page).
Step 7  Data is copied to the page cache (RAM) and handed to cat.
```
**Three or four small reads** (directory blocks and inodes) happen *before* any file data is read, which is why **metadata operations dominate small-file workloads**. Caching makes repeats nearly free: that's why the second `cat` is instant.

Where is inode 1835021 itself on disk? The filesystem divides the disk into **block groups** (ext4) or **allocation groups** (XFS), each with its own inode table. A formula `group = (inode − 1) ÷ inodes_per_group` and `index = (inode − 1) mod inodes_per_group` finds its slot with no searching. If a group holds 8,192 inodes: (1,835,021 − 1) ÷ 8,192 = 224 remainder 12, so **group 224, slot 12**.

![Path to disk blocks](assets/11-inode-to-block.svg)

### 0.6 Creating and deleting: what really happens

- **Create a file:** allocate a free inode, find free blocks (from a **bitmap**: 1 bit per block, 0 = free), write the data, add `name → inode` to the directory.
- **Delete a file:** remove the directory entry, decrement the link count; if it reaches 0 and no process has the file open, mark the inode and blocks free in the bitmaps. **The data is not erased**, only forgotten: that's why undelete tools sometimes work and why secure erase is a separate job.
- **"No space left on device" with free GBs?** You can run out of **inodes** (the fixed-size inode table) before you run out of blocks, typically with millions of tiny files. Check with `df -i`.

### 0.7 Why the power cut must not corrupt things: journaling vs copy-on-write

Creating a file touches several places (bitmap, inode, directory, data). If power dies midway you have a mess: a name pointing at nothing, or blocks marked used but owned by no one.

- **Journaling (ext4, XFS, NTFS):** first write a note in a small log: "I'm about to: allocate block 77, create inode 99, add entry". Then do it. After a crash, replay or discard the note. Like a surgeon's checklist.
- **Copy-on-write (WAFL, ZFS, Btrfs):** *never overwrite anything.* Write new versions in free space and, as the **last step**, flip one pointer to the new version. Until that flip, the old consistent version is intact. Crash-safe by design, and snapshots become nearly free (just keep the old pointer). This is the idea at the heart of NetApp (chapters 11 and 13).

### 0.8 Where a filesystem sits in the stack, and why we add layers beneath it

```
Applications
Filesystem (ext4/XFS)         ← names, inodes, free space      (this chapter)
Volume manager (LVM)          ← joins/slices disks into flexible "logical volumes"
Multipath                     ← several cables/paths → one device
Block device (disk or LUN)    ← the numbered blocks
```
- **LVM** solves "I filled my 1 TB disk and cannot extend a filesystem across two disks". It pools disks (PVs) into a **volume group** and cuts **logical volumes** you can grow online.
- **Multipath** solves "my SAN LUN is reachable by 4 cables; the OS sees it as 4 disks". It merges them into one device and handles cable failure.
- **A LUN from a SAN** looks to the server exactly like a local disk; the server formats it with a filesystem as normal.

### 0.9 A shared filesystem is a different animal

With **NAS** (NFS/SMB, chapter 07) the filesystem lives on the *storage server*, not the client. The client sends requests like "read file X offset Y" rather than "read block N", so many clients can share one coherent set of files.

---

## 1. What a filesystem does (reference section)


Maps **names → files → blocks**, manages **free space**, **metadata** (permissions, timestamps), **caching**, and **consistency after crashes**.

Key structures: superblock, inodes, directories, block/extent maps, free-space bitmap/B-tree, journal.

### 1.1 Crash consistency approaches

| Approach | How | Examples |
|---|---|---|
| **Journaling** | Write intent to a log first, then apply | ext4, XFS, NTFS |
| **Copy-on-write (COW)** | Never overwrite in place; write new blocks, flip a pointer atomically | **WAFL (NetApp)**, ZFS, Btrfs, APFS |
| **Log-structured** | All writes appended to a log, garbage collected | LFS, many flash arrays |

> **Why COW matters for storage:** snapshots become nearly free (keep the old pointer tree), full-stripe writes avoid the RAID penalty, and consistency is automatic. The cost is **fragmentation** and a need for free space/garbage collection.

### 1.2 Common filesystems

| FS | Strengths | Notes |
|---|---|---|
| **ext4** | Mature, simple | Extents, journaling, ≤1 EiB volumes; max file 16 TiB |
| **XFS** | Large files, parallel I/O, allocation groups | Default on RHEL; cannot shrink |
| **Btrfs / ZFS** | COW, checksums, snapshots, pooled | ZFS = RAID + volume manager + FS |
| **VMFS** | Clustered FS for ESXi datastores on block | SCSI reservations / ATS locking |
| **NTFS / ReFS** | Windows | ReFS integrity streams |
| **GPFS/Spectrum Scale, Lustre, BeeGFS, WekaFS** | Parallel/clustered | Chapter 18 |

## 2. Partition → LVM → Filesystem on a LUN

```bash
# 1. Find the new LUN
rescan-scsi-bus.sh                         # or: echo "- - -" > /sys/class/scsi_host/hostX/scan
lsblk; multipath -ll

# 2. Create LVM stack on the multipath device
pvcreate /dev/mapper/mpatha
vgcreate vg_data /dev/mapper/mpatha
lvcreate -n lv_db -L 500G vg_data
mkfs.xfs /dev/vg_data/lv_db                # or mkfs.ext4

# 3. Mount with sensible options
mkdir /data && mount -o noatime,nodiscard /dev/vg_data/lv_db /data
echo '/dev/vg_data/lv_db /data xfs noatime,_netdev 0 0' >> /etc/fstab   # _netdev for iSCSI

# 4. Grow online after the array LUN was expanded
iscsiadm -m session --rescan               # or rescan FC hosts
multipathd resize map mpatha
pvresize /dev/mapper/mpatha
lvextend -r -L +200G /dev/vg_data/lv_db    # -r grows the FS too (xfs_growfs)
```

### LVM snapshots (host-level)
```bash
lvcreate -s -n snap1 -L 20G /dev/vg_data/lv_db     # COW snapshot, fills as origin changes!
lvs                                                 # watch Snap% — at 100% the snapshot is invalidated
```
Host LVM snapshots degrade write performance (each first write copies the old block). Array snapshots do not; prefer them.

## 3. Multipathing (critical for SAN)

A LUN is reachable over **multiple paths** (HBA → switch → controller port). Multipath software presents **one device** and handles failover/load balancing.

**Linux `dm-multipath`**:

```bash
multipath -ll
# mpatha (3600a098038...) dm-2 NETAPP,LUN C-Mode
# size=500G features='3 queue_if_no_path pg_init_retries 50' hwhandler='1 alua' wp=rw
# |-+- policy='service-time 0' prio=50 status=active      ← ALUA optimised paths
# | |- 3:0:0:1 sdb 8:16 active ready running
# | `- 4:0:0:1 sdc 8:32 active ready running
# `-+- policy='service-time 0' prio=10 status=enabled     ← non-optimised (partner node)
#   |- 3:0:1:1 sdd 8:48 active ready running
```

**ALUA (Asymmetric Logical Unit Access):** the array tells the host which paths are **active/optimised** (direct to the owning controller) vs **active/non-optimised** (through the partner/interconnect). Hosts must prefer optimised paths. Misconfigured ALUA → latency doubles silently.

**Key `/etc/multipath.conf` ideas**
```conf
defaults { user_friendly_names yes  find_multipaths yes }
devices {
  device {
    vendor "NETAPP"  product "LUN.*"
    path_grouping_policy group_by_prio
    prio ontap
    hardware_handler "1 alua"
    path_checker tur
    failback immediate
    no_path_retry queue          # or fail after N retries – crucial design choice
    dev_loss_tmo 120  fast_io_fail_tmo 5
  }
}
```
- `no_path_retry queue` = I/O hangs forever if all paths die (protects DBs from corruption, but can freeze the host). `fail` = errors immediately.
- **Always use vendor-recommended settings** (NetApp Host Utilities / Interoperability Matrix Tool, "IMT").

**Windows MPIO / VMware NMP:** same idea (round-robin/MRU/fixed policies; VMware PSP Round Robin with IOPS=1 tuned).

## 4. Protecting data at the host

- **fsck / xfs_repair** – offline consistency repair.
- **Mount options:** `noatime` (avoid read→write), `discard` vs scheduled `fstrim` (prefer periodic `fstrim.timer`).
- **I/O scheduler:** `none`/`mq-deadline` for flash/SAN LUNs, `bfq` for desktops.
- **Read-ahead:** `blockdev --getra /dev/sdX` tune for sequential workloads.
- **Quiescing for consistent snapshots:** `fsfreeze -f /data` before an array snapshot of a LUN with a plain filesystem; databases need application-consistent hooks (e.g. NetApp SnapCenter plugins, `pg_start_backup`, Oracle hot backup mode).

## 5. Interview Q&A chain

1. **"What is multipathing and why do we need ALUA?"** → "What happens if `no_path_retry` is `fail` and a switch reboots?" → "How do you verify path health during a storage failover test?"
2. **"Journaling vs COW filesystem?"** → "Why do snapshots come almost free on WAFL/ZFS?" → "What is the downside?" (Fragmentation, free-space dependency, write amplification for random overwrites).
3. **"A LUN was grown on the array but the host doesn't see the new size. Steps?"** → rescan, multipath resize, pvresize, lvextend/xfs_growfs; VMware: rescan + extend datastore; Windows: Disk Management rescan, extend volume.
4. **"Can you shrink XFS?"** No. Create a new smaller volume and migrate, or use ext4/LVM shrink (offline).

## Key takeaways

- A filesystem is a **mapping + consistency + cache** layer; COW filesystems underpin modern arrays.
- Multipath/ALUA configuration is a top source of *silent* performance and outage problems.
- Resize flow: **array → rescan → multipath → PV → LV → FS**. Know it by heart.
