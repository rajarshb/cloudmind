# 22 · Deep dive: filesystem and block internals

[← Previous](21-concurrency-internals.md) · [Index](README.md) · [Next →](23-firewall-nat-conntrack.md)

## Start from zero: why these storage layers exist

Chapter 3 explained what a filesystem is and how ext4 finds a file's blocks. Production servers add layers between the filesystem and the physical disks, each solving a specific problem:

| Layer | Problem it solves |
|---|---|
| **RAID** (mdadm) | Disks fail — a few percent per year each, so in a fleet of thousands, every day. RAID keeps copies or parity across disks so one failure loses no data and causes no downtime. |
| **LVM** | Partitions are fixed in size and tied to one disk. LVM pools disks and carves flexible volumes that can grow online, span disks and take snapshots. |
| **LUKS / dm-crypt** | A stolen or decommissioned disk exposes all its data. Encryption makes the raw sectors useless without the key. |
| **NFS** | Many servers need the same files. A network filesystem shares one filesystem across machines, at the cost of new failure modes. |

They stack: a typical layout is disks → RAID → LUKS → LVM → ext4/XFS. Each layer appears to the one above it as a plain block device (`lsblk` shows the whole tree), which is why they combine freely. This chapter goes inside each layer.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## ext4 on disk

<p align="center"><img src="assets/20-ext4-layout-and-extents.svg" alt="ext4 block group layout and extents" width="760"></p>

*Figure: ext4 keeps metadata near the data it describes (block groups; flex_bg packs several groups' metadata together). Files are described by extents — "N contiguous blocks starting at X" — instead of one pointer per block as in ext2/3.*

> **Animation:** Dashed links flow from the inode through its chain of extents. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

- **Delayed allocation**: blocks are chosen at writeback time, not at `write()`, so the allocator sees the whole file and makes big contiguous extents.
- **Journal modes** (`data=`): `ordered` (default: data written before the metadata that points to it commits), `writeback` (metadata only, fastest, stale data possible after crash), `journal` (everything twice, safest, slowest).
- **Inode count is fixed at mkfs** (`-i` bytes-per-inode, `-N` count). That's the root cause of inode exhaustion on ext4.

**sudo dumpe2fs -h /dev/vg0/root 2>/dev/null \| egrep 'features\|Inode count\|Block count\|Reserved block\|Free\|Block size\|per group\|Journal size'**

```text
Filesystem features: has_journal ext_attr resize_inode dir_index filetype ①extent 64bit flex_bg sparse_super large_file huge_file dir_nlink extra_isize metadata_csum
Inode count:              3276800     ②
Block count:              13107200
Reserved block count:     655360      ③
Free blocks:              9012231
Free inodes:              3101442
Block size:               4096
Blocks per group:         32768       ④
Inodes per group:         8192
Journal size:             256M        ⑤
```

**What each numbered field means:**

- **①** **Features**: `extent` (extent trees), `flex_bg` (grouped metadata), `dir_index` (hashed B-tree directories, so a 1-million-file directory is still fast to look up), `metadata_csum` (checksums detect corruption).
- **②** **Inode count**: fixed forever for this filesystem. Compare to `df -i`.
- **③** **Reserved blocks**: 5% kept for root. Lower on big data disks with `tune2fs -m 1`.
- **④** **32768 blocks × 4 KiB = 128 MiB** per group, and also the maximum length of one extent.
- **⑤** **Journal size**: too small for metadata-heavy workloads causes journal-full stalls (`jbd2` threads busy in iotop).

**sudo filefrag -v /data/db.ibd \| head -6**

```text
File size of /data/db.ibd is 1073741824 (262144 blocks of 4096 bytes)
 ext:     logical_offset:        physical_offset: length:   expected: flags:
   0:        0..   32767:    1081344..   1114111:  32768:
   1:    32768..   65535:    1146880..   1179647:  32768:    ①1114112:
   2:    65536..   98303:    1179648..   1212415:  32768:
/data/db.ibd: 8 extents found ②
```

**What each numbered field means:**

- **①** **expected**: where this extent would have started if the file were contiguous. A value here marks a real fragmentation break (a seek on spinning disks).
- **②** A 1 GiB file needs at least 8 extents (128 MiB max each), so 8 is perfect. Thousands of extents = badly fragmented (often from many small appends on a nearly full FS). `e4defrag` can fix it.

## XFS: allocation groups

XFS divides the filesystem into **allocation groups** (AGs), each a mini-filesystem with its own free-space B+trees (indexed by block number and by size) and inode B+trees. Different threads can allocate in different AGs at the same time, which is why XFS scales well on large, parallel workloads. Inodes are allocated dynamically (no fixed count). Metadata changes go to a log; **delayed logging** batches them in memory. XFS can grow online (`xfs_growfs`) but cannot shrink.

**xfs_info /data**

```text
meta-data=/dev/mapper/vg0-data isize=512    ①agcount=16, agsize=6553600 blks
         =                       sectsz=4096  attr=2, projid32bit=1
         =                       ②crc=1        finobt=1, sparse=1, rmapbt=1
         =                       ③reflink=1    bigtime=1 inobtcount=1
data     =                       bsize=4096   blocks=104857600, imaxpct=25
         =                       ④sunit=0      swidth=0 blks
naming   =version 2              bsize=4096   ascii-ci=0, ⑤ftype=1
log      =internal log           bsize=4096   ⑥blocks=51200, version=2
```

**What each numbered field means:**

- **①** **16 AGs of 6553600 blocks** (25 GiB each, 400 GiB total). More AGs = more allocation parallelism. Growing a filesystem a lot adds AGs of the original size.
- **②** **crc=1**: metadata checksums (v5 format).
- **③** **reflink=1**: copy-on-write file clones (`cp --reflink`) — instant copies sharing blocks.
- **④** **sunit/swidth**: stripe alignment for RAID. 0 on a RAID volume can mean misaligned writes and read-modify-write penalties; set them at mkfs to the chunk size and data-disk count.
- **⑤** **ftype=1**: file type stored in directory entries. Required for Docker/containerd overlayfs on XFS.
- **⑥** **Log size** (200 MiB here). Metadata-heavy workloads benefit from a larger log or an external log device.

## Software RAID with mdadm

**Build and manage arrays**

```bash
$ sudo mdadm --create /dev/md0 --level=1 --raid-devices=2 /dev/nvme0n1 /dev/nvme1n1
$ sudo mdadm --create /dev/md1 --level=10 --raid-devices=4 /dev/sd[abcd]
$ sudo mdadm --detail /dev/md1          # state, devices, rebuild status, UUID
$ sudo mdadm /dev/md1 --fail /dev/sdd --remove /dev/sdd   # retire a bad disk
$ sudo mdadm /dev/md1 --add /dev/sde    # new disk: rebuild starts automatically
$ sudo mdadm --detail --scan | sudo tee -a /etc/mdadm/mdadm.conf && sudo update-initramfs -u   # assemble at boot
$ sudo sysctl -w dev.raid.speed_limit_min=200000   # KB/s: speed up rebuild (at the cost of app I/O)
```

**cat /proc/mdstat**

```text
Personalities : [raid1] [raid10]
md0 : active raid1 nvme1n1[1] nvme0n1[0]
      1875242304 blocks super 1.2 ①[2/2] [UU]
      ②bitmap: 2/14 pages [8KB], 65536KB chunk

md1 : active raid10 sde[4] sdc[2] sdb[1] sda[0]
      3906764800 blocks super 1.2 512K chunks 2 near-copies ③[4/3] [UUU_]
      ④[=====>...............]  recovery = 27.4% (535123456/1953382400) finish=118.2min speed=199840K/sec
```

**What each numbered field means:**

- **①** **[configured/working]** and one letter per slot: `U` up, `_` missing. `[UU]` = healthy.
- **②** **Write-intent bitmap**: after a crash or a briefly removed disk, only regions marked dirty are resynced, not the whole array.
- **③** **Degraded**: 3 of 4 working. One more failure in the same mirror pair loses data. Alert on any `_`.
- **④** **Rebuild progress** onto the new disk sde. Rebuilds stress the remaining disks — the riskiest time for a second failure, especially with large RAID 5 arrays.

## LVM snapshots

<p align="center"><img src="assets/21-lvm-cow-snapshot.svg" alt="Copy-on-write LVM snapshot" width="760"></p>

*Figure: A classic (thick) LVM snapshot stores only the original version of blocks changed after it was taken. When the COW area fills to 100%, the snapshot becomes invalid and is useless.*

> **Animation:** The red dashed line shows the old version of block B being copied into the snapshot area on the first write after the snapshot. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

**Snapshot for a consistent backup, then remove it**

```bash
$ sudo fsfreeze -f /data              # flush and pause writes (XFS: xfs_freeze), keep it brief
$ sudo lvcreate -s -L 20G -n data_snap /dev/vg0/data
$ sudo fsfreeze -u /data
$ sudo mount -o ro,nouuid /dev/vg0/data_snap /mnt/snap    # nouuid needed for XFS (duplicate UUID)
$ sudo lvs
# ... back up /mnt/snap ...
$ sudo umount /mnt/snap && sudo lvremove -y /dev/vg0/data_snap
# Roll back instead: sudo lvconvert --merge /dev/vg0/data_snap  (applies at next activation if origin is in use)
```

**sudo lvs**

```text
  LV        VG  Attr       LSize   Pool Origin Data%
  data      vg0 ①owi-aos--- 500.00g
  data_snap vg0 ②swi-a-s---  20.00g      data   ③37.42
```

**What each numbered field means:**

- **①** First Attr letter `o` = origin of a snapshot (now paying the COW write penalty).
- **②** `s` = snapshot.
- **③** **Data%**: how full the COW area is. Monitor it; at 100% the snapshot is invalidated. Thin-provisioned LVs (`lvcreate --thin`) have cheaper snapshots that share a pool — then watch the pool's Data% and Meta% instead, since a full thin pool stops writes to every LV in it.

## LUKS disk encryption

LUKS is a standard on-disk format for dm-crypt. The disk is encrypted with a random **master key**. That key is stored in up to 32 **keyslots** (LUKS2), each one encrypted by a key derived from a passphrase, keyfile, TPM2 or FIDO2 token using a deliberately slow function (argon2id). Changing a passphrase rewrites one keyslot, never the data. Lose the header and the data is gone, so back it up.

**Encrypt a data disk**

```bash
$ sudo cryptsetup luksFormat --type luks2 /dev/nvme2n1      # DESTROYS existing data
$ sudo cryptsetup open /dev/nvme2n1 securedata              # creates /dev/mapper/securedata
$ sudo mkfs.xfs /dev/mapper/securedata && sudo mount /dev/mapper/securedata /secure
$ sudo cryptsetup luksDump /dev/nvme2n1                     # version, cipher, keyslots, tokens
$ sudo cryptsetup luksHeaderBackup /dev/nvme2n1 --header-backup-file hdr.img
$ sudo systemd-cryptenroll --tpm2-device=auto /dev/nvme2n1  # unattended unlock at boot via TPM
$ cryptsetup benchmark                                      # aes-xts throughput (AES-NI makes overhead small)
# Boot-time unlock: /etc/crypttab  ->  securedata  UUID=...  none  luks,discard
```

For servers, unattended unlock is the design question: TPM2 binding, or network-bound disk encryption (Clevis + Tang), which unlocks only while the server can reach a key server on the trusted network. Cloud volumes are usually encrypted by the provider (KMS) in addition.

## NFS failure modes

**findmnt -t nfs4 -o TARGET,SOURCE,OPTIONS**

```text
/mnt/data 10.0.5.9:/exports/data rw,relatime,①vers=4.2,rsize=1048576,wsize=1048576,②hard,proto=tcp,③timeo=600,retrans=2,sec=sys
```

**What each numbered field means:**

- **①** **Protocol version**. v4 has locking built in and uses one port (2049); v3 needs rpcbind, lockd and statd, a common source of lock problems through firewalls.
- **②** **hard** (default): retry forever when the server is unreachable. Processes wait in D state, unkillable, and load average climbs — but no data is silently lost. **soft**: give up after retries and return EIO, which many applications handle badly (corrupt or truncated writes). Use hard for writes you care about.
- **③** **timeo** in tenths of a second (600 = 60 s) and **retrans** before the client logs "server not responding".

| Symptom | Cause | What to do |
|---|---|---|
| `df`, `ls` hang; load climbs; D-state tasks | Server or network down with a hard mount | dmesg "nfs: server … not responding"; fix the path; `umount -f` / `umount -l` to detach; avoid putting NFS in shells' PATH or prompts |
| "Stale file handle" (ESTALE) | File or export was replaced on the server (restore, failover to a different FS, re-export) | Remount; on the server keep stable `fsid=` in exports |
| Clients see old data for seconds | Attribute caching (`actimeo`, default 3–60 s); NFS only guarantees close-to-open consistency | Design for it; `noac` or lower actimeo at a performance cost |
| Locks hang or are lost after a server reboot | NFSv3 lockd/statd blocked by firewall; grace period after reboot | Move to v4; open the ports; wait out the grace period |
| Slow throughput | Small rsize/wsize, sync exports, single TCP connection | `nconnect=8` (5.3+), larger sizes, check server disks |

Diagnose with `nfsstat -c` (client RPC counts and retransmissions), `mountstats /mnt/data` (per-operation latency) and `nfsiostat 5`.

> [!IMPORTANT]
> **Interview check — chapter 22**
>
> **Q: Why does XFS scale better than ext4 for parallel writes?** Allocation groups: each AG has independent free-space and inode B+trees and locks, so threads allocating in different AGs don't contend. ext4's block groups help locality, but allocation and journaling have more global serialization. XFS also allocates inodes dynamically and uses delayed logging.
>
> **Q: A RAID 1 is degraded on a production box. What's your sequence?** Confirm with `/proc/mdstat` and `mdadm --detail`; check the failing disk's SMART data and dmesg; take a backup or confirm one exists (you're one failure from loss); fail and remove the bad member, replace the disk, partition it identically, `mdadm --add`; watch the rebuild; reinstall the boot loader on the new disk if the array holds /boot; and make sure `mdadm --monitor` alerts are wired up so you find out next time.
>
> **Q: Hard or soft NFS mount for a build cache? For a database?** A build cache can tolerate soft with sensible timeouts (an EIO just means a cache miss). A database must not run on soft mounts (silent write failures), and ideally not on NFS at all unless the vendor supports it — then hard mounts with tuned timeouts.

---

[← Previous](21-concurrency-internals.md) · [Index](README.md) · [Next →](23-firewall-nat-conntrack.md)
