# 11 · Storage: disks, filesystems and I/O

[← Previous](10-cpu-scheduling-load.md) · [Index](README.md) · [Next →](12-networking.md)

## Start from zero: how storage devices work

Chapter 3 described a disk as numbered sectors. How fast those sectors can be read depends entirely on the technology underneath:

<p align="center"><img src="assets/10-hdd-vs-ssd.svg" alt="Hard disk versus SSD internals" width="760"></p>

*Figure: A hard disk spends milliseconds moving a head to the right track; an SSD answers in tens of microseconds and can serve many requests in parallel, but has its own rules about writing and erasing flash.*

|   | HDD | SATA SSD | NVMe SSD |
|---|---|---|---|
| Random 4 KiB read latency | 5–10 ms (seek + rotation) | ~100 µs | ~20–100 µs |
| Random IOPS | ~100–200 | tens of thousands | hundreds of thousands to millions |
| Sequential throughput | ~150–250 MB/s | ~550 MB/s (SATA limit) | 3–14 GB/s (PCIe 3/4/5) |
| Command queues | 1 queue, 32 deep (AHCI/NCQ) | same | up to 64K queues × 64K deep, one per CPU |
| Best at | Cheap capacity, sequential | General use | Databases, high-IOPS, low latency |

**Flash rules that leak into operations.** Flash can't overwrite in place: it writes fresh pages and erases whole blocks later. The drive's **flash translation layer** (FTL) keeps a map from LBAs to physical pages and runs **garbage collection** in the background. Telling the drive which blocks are no longer used (**TRIM**/discard, done weekly by `fstrim.timer`) keeps it fast. Cells wear out after a number of writes, so drives are rated in total terabytes written (TBW); `nvme smart-log` shows "percentage_used".

### Four words that describe any storage

- **Latency**: how long one I/O takes (ms or µs). What a single request feels.
- **IOPS**: how many I/Os per second the device completes.
- **Throughput**: bytes per second (MB/s) = IOPS × I/O size.
- **Queue depth**: how many I/Os are in flight at once. They're tied together by **Little's law**: IOPS ≈ queue depth ÷ latency. One thread doing synchronous 100 µs reads can only reach ~10,000 IOPS no matter how fast the drive is — you need parallelism to use an NVMe drive fully.

**Why the kernel has an I/O stack at all:** to cache (page cache), to merge and reorder small requests into fewer large ones, to share the device fairly between processes, and to present every kind of device — local, RAID, encrypted, network — through the same file API.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

<p align="center"><img src="assets/11-storage-io-stack.svg" alt="Linux storage stack" width="760"></p>

*Figure: A write normally stops at the page cache and returns immediately. Kernel flusher threads write dirty pages to disk later (default ≈ 30 s age or when dirty limits are hit). Power loss before then loses that data unless the app called fsync().*

> **Animation:** A yellow dot drops from the application through VFS and the page cache down to the disk, the path of a write that is eventually flushed. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Disks, partitions, filesystems, mounts

**lsblk -f**

```text
NAME          FSTYPE      LABEL  UUID                                 MOUNTPOINTS
nvme0n1 ①
├─nvme0n1p1 ② vfat               7C1A-2B3F                            /boot/efi
├─nvme0n1p2   ext4               9f1c…                                /boot
└─nvme0n1p3   LVM2_member ③       hW2c…
  ├─vg0-root  ext4               b3a1…                                /
  └─vg0-data ④xfs                e77d…                                /data
```

**What each numbered field means:**

- **①** Whole disk (NVMe namespace 1). SATA/SCSI look like `sda`, virtio like `vda`.
- **②** Partition (`p1`). EFI system partition is FAT for the firmware.
- **③** Partition used as an LVM **physical volume**.
- **④** **Logical volume** carved from volume group `vg0`, formatted XFS, mounted on /data.

**LVM** = PV (physical volumes: disks/partitions) → VG (pool) → LV (flexible "partitions"). You can grow LVs online and add disks to the pool.

**Add a disk and grow /data (a common practical task)**

```bash
$ lsblk                                  # new disk appears as nvme1n1
$ sudo pvcreate /dev/nvme1n1
$ sudo vgextend vg0 /dev/nvme1n1
$ sudo lvextend -r -L +100G /dev/vg0/data # -r also grows the filesystem
# Without LVM, after growing a cloud volume: growpart /dev/nvme0n1 3 ; resize2fs (ext4) or xfs_growfs /data (XFS)
# XFS can grow but never shrink. ext4 can shrink, offline only.
$ sudo mkfs.ext4 /dev/sdb1 ; sudo mount /dev/sdb1 /mnt ; findmnt /mnt
```

**/etc/fstab line**

```text
UUID=e77d…  /data  xfs  defaults,noatime,nofail  0  2
what (use UUID, device names can change) | where | type | options | dump | fsck order (0 none, 1 root, 2 others)
nofail: don't hang boot if missing. Test with: sudo mount -a  (a bad fstab can drop a box into emergency mode)
```

## df vs du, and the deleted-but-open file

**df -hT**

```text
Filesystem            Type   Size  Used Avail Use% Mounted on
/dev/mapper/vg0-root  ext4    50G   47G  ①0.5G  ②99% /
tmpfs                 tmpfs  7.8G  1.2G  6.6G  16% /dev/shm
```

**What each numbered field means:**

- **①** Size − Used ≠ Avail: ext4 reserves 5% for root by default (`tune2fs -m`), so normal users hit "full" before root does.
- **②** Use% on *this mount*. Always check which mount, and `df -i` for inodes.

**df** asks the filesystem how many blocks are allocated. **du** walks the directory tree and adds up the files it can see by name. They disagree when:

- **A deleted file is still open.** Someone ran `rm app.log` while the app still writes to it. The name is gone (du can't see it) but the inode and blocks stay until the last fd closes (df counts them). Find with `sudo lsof +L1` or `sudo lsof | grep '(deleted)'`. Fix by restarting/reloading the process, or truncating through its fd: `: > /proc/PID/fd/N`. Prevent with `logrotate copytruncate` or signal-based reopen.
- **Files hidden under a mount point** (written to /data before the volume was mounted). Check with a bind mount: `mount --bind / /mnt/root && du -sh /mnt/root/data`.
- Reserved blocks, filesystem metadata, sparse files, snapshots.

**sudo lsof +L1**

```text
COMMAND  PID USER  FD   TYPE DEVICE   SIZE/OFF NLINK   NODE NAME
java    2231 app   ①7w  REG  253,0 ②21474836480   ③0 131090 /var/log/api/app.log (deleted)
```

**What each numbered field means:**

- **①** fd 7, opened for writing (`w`; `r` read, `u` both).
- **②** 20 GiB still held.
- **③** NLINK 0: no names left. Only the open fd keeps it alive.

## Reading `iostat -x`

**iostat -xz 1 (sysstat; z hides idle devices)**

```text
Device  r/s   rkB/s  r_await  w/s    wkB/s  w_await  aqu-sz  %util
nvme0n1 ①850 98000  ②0.42   1200   64000   1.10   ③2.10   ④71.0
xvdf     12    480   38.20    95   12000   210.50   18.40  100.0
```

**What each numbered field means:**

- **①** **r/s, w/s** = IOPS; **rkB/s, wkB/s** = throughput. Compare against the device's limits (e.g. an EBS gp3 volume is provisioned for a set IOPS and MB/s; burst credits can run out).
- **②** **r_await / w_await** (ms): average time per I/O *including queueing*. This is the latency the app feels. NVMe: well under 1 ms. SSD: ~1 ms. Spinning disk: 5–15 ms. Network block storage: 1–3 ms typical. 210 ms on xvdf is very bad.
- **③** **aqu-sz**: average queue depth. Grows when requests arrive faster than served.
- **④** **%util**: % of time the device had at least one I/O in flight. On a single spinning disk, 100% = saturated. On SSD/NVMe/RAID that serve many I/Os in parallel, 100% does *not* mean saturated — judge by await and queue size instead. A classic senior nuance.

**Who is doing the I/O?**

```bash
$ sudo iotop -oPa            # only active, per process, accumulated
$ pidstat -d 1
$ cat /sys/block/nvme0n1/queue/scheduler   # [none] mq-deadline: NVMe usually 'none'
$ sudo smartctl -a /dev/sda ; sudo nvme smart-log /dev/nvme0   # disk health
$ fio --name=t --rw=randread --bs=4k --iodepth=32 --size=1G --direct=1 --runtime=30  # benchmark
```

## Filesystems and RAID in one table

| Choice | Strength | Watch for |
|---|---|---|
| ext4 | Default on Debian/Ubuntu, robust, can shrink offline | Inode count fixed at creation |
| XFS | Default on RHEL, great for large files and parallel I/O, dynamic inodes | Can't shrink |
| btrfs / ZFS | Snapshots, checksums, compression | More complexity; ZFS out-of-tree |
| RAID 0 | Striping: speed, no redundancy | One disk dies, all data lost |
| RAID 1 | Mirror | 50% capacity |
| RAID 5 / 6 | Parity; survives 1 / 2 failures | Slow writes, long risky rebuilds |
| RAID 10 | Mirror + stripe: fast and safe | 50% capacity; common for DBs |

**Journaling**: ext4/XFS write metadata changes to a journal first, so after a crash the filesystem replays it instead of a full fsck. It protects filesystem *consistency*, not your un-fsynced data.

### Deep dive: the life of a buffered write

```mermaid
sequenceDiagram
    participant App
    participant VFS as VFS + page cache
    participant FS as ext4/XFS + journal
    participant Blk as block layer
    participant Dev as disk
    App->>VFS: write(fd, buf, 4096)
    VFS->>VFS: copy into page cache page, mark DIRTY
    VFS-->>App: returns 4096 (data only in RAM!)
    Note over VFS: later: dirty_expire (30s) or dirty limits hit<br/>flusher threads start writeback
    VFS->>FS: writepages()
    FS->>Blk: bio requests (data), journal commit (metadata)
    Blk->>Dev: dispatched via I/O scheduler / NVMe queues
    Dev-->>Blk: completion interrupt
    App->>VFS: fsync(fd)
    VFS->>FS: flush dirty data + metadata, journal commit
    FS->>Dev: FLUSH / FUA (empty device volatile cache)
    Dev-->>App: fsync returns - now durable
```

> [!IMPORTANT]
> **Interview check — chapter 11**
>
> **Q: What does fsync do and why do databases care?** It blocks until the file's dirty pages and metadata reach stable storage (including flushing the device's volatile cache). Without it, a write() "succeeds" while data sits only in RAM. Databases fsync their WAL on commit for durability; that's why commit latency depends on disk flush latency.
>
> **Q: A filesystem went read-only by itself. Why?** The kernel remounts read-only (`errors=remount-ro`) when it detects I/O errors or corruption, to prevent further damage. Check `dmesg` for EXT4-fs/XFS or I/O errors, check disk health (SMART, cloud volume status), plan an fsck/xfs_repair on an unmounted FS, and fail over or restore if hardware is bad.

---

[← Previous](10-cpu-scheduling-load.md) · [Index](README.md) · [Next →](12-networking.md)
