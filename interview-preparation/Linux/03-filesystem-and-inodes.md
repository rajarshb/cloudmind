# 3 · The filesystem: where everything lives

[← Previous](02-the-shell.md) · [Index](README.md) · [Next →](04-permissions.md)

## Start from zero: what a disk really stores

Physically, a disk or SSD is just a very long row of numbered boxes called **sectors**. Each sector holds a fixed number of bytes — traditionally 512 bytes, on modern drives often 4096 bytes. The drive understands exactly two requests: "give me the contents of sector number N" and "write these bytes into sector number N". The sector number is called the **LBA** (Logical Block Address). A 1 TB drive with 512-byte sectors has about 1.95 billion of them, numbered 0, 1, 2, …

**See your disk's sector sizes and total size**

```bash
$ lsblk -o NAME,SIZE,PHY-SEC,LOG-SEC      # physical and logical sector size per disk
$ cat /sys/block/sda/size                 # total number of 512-byte sectors
$ cat /sys/class/block/sda2/start         # sector where partition 2 begins
```

The drive has no idea what a "file" is. If you saved your CV straight onto a raw disk, you would have to remember yourself "my CV is in sectors 8,192 to 8,200, and it's 3,900 bytes long". With thousands of files, that is impossible. Something must keep the bookkeeping.

## Why we need a filesystem

A **filesystem** is an organised data structure written onto the disk itself that turns that sea of numbered sectors into named files and folders. It has to solve six problems:

| Problem | How a filesystem (ext4 as example) solves it |
|---|---|
| Find a file by **name** | **Directories**: special files containing a list of "name → inode number" pairs |
| Know **where** a file's bytes are | Each file has an **inode** that records which disk blocks hold its data |
| Know which space is **free** | **Bitmaps**: one bit per block (and per inode) saying used or free |
| Store **information about** a file | The inode also stores size, owner, permissions, timestamps |
| Let files **grow and shrink** | Allocate and free blocks anywhere on the disk; files need not be contiguous |
| Survive a **crash or power cut** | A **journal** records intended changes first, so a half-finished update can be repaired |

**Library analogy:** the disk is a warehouse of numbered shelves (sectors). The **directory** is the alphabetical catalogue ("*Linux Handbook* → card #1048"). The **inode** is the catalogue card: who owns the book, how long it is, when it was changed, and which shelves its pages are on. The **bitmap** is the list of empty shelves. The **journal** is the librarian's notebook of "about to move these books" so work can be finished after an interruption.

## Sectors, blocks and pages: three different units

- **Sector**: the drive's unit (512 B or 4 KiB). Fixed by hardware.
- **Block**: the filesystem's unit of allocation, chosen at format time — almost always **4 KiB** = 8 sectors of 512 B. A 1-byte file still uses one whole 4 KiB block. Working in blocks keeps the bookkeeping 8× smaller.
- **Page**: the memory unit (4 KiB on x86). Matching block and page size lets the kernel cache one disk block in exactly one memory page (the page cache, chapter 9).

## Partitions, formatting and mounting

1. **Partitioning** splits one disk into independent regions (for example "sectors 2048 to 1,050,623 = partition 1"). The partition table (GPT on modern systems) sits at the start of the disk. Each partition appears as its own device: `/dev/sda1`, `/dev/nvme0n1p2`.
2. **Formatting** (`mkfs.ext4 /dev/sda2`) writes an empty filesystem structure into a partition: superblock, bitmaps, an empty inode table, an empty root directory, a journal.
3. **Mounting** (`mount /dev/sda2 /data`) tells the kernel "show the contents of that filesystem at the folder /data". From then on, every path under /data is looked up in that filesystem. That's how many disks appear as one single tree starting at `/`.

## How Linux goes from a file name to disk sectors

<p align="center"><img src="assets/03-file-name-to-disk-sectors.svg" alt="From a file name to disk sectors" width="760"></p>

*Figure: The yellow dot follows one lookup: name → directory entry → inode number → inode → extent → filesystem block → disk sector → bytes in memory. Every step after the first is usually answered from RAM caches; only cache misses touch the disk.*

> **Animation:** A yellow dot follows one lookup: path, directory entry, inode, extent, filesystem block, disk sector, and finally the bytes arriving in memory. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

Here is the same journey in words, with real numbers you can reproduce:

1. **Path lookup.** The kernel starts at the root directory `/` (its inode number is always 2 on ext4), reads its contents, finds the entry `etc → inode 1835009`, reads that directory and finds `hosts → inode 1835021`. A directory really is just a file whose content is a list of names and inode numbers.
2. **Locate the inode.** ext4 splits the disk into *block groups* (128 MiB each), and each group stores a fixed number of inodes (here 8,192). So inode 1835021 lives in group `(1835021 − 1) ÷ 8192 = 224`, at slot `(1835021 − 1) mod 8192 = 12` in that group's inode table. With 256-byte inodes that's byte offset 12 × 256 = 3,072 into the table. Pure arithmetic — no searching.
3. **Read the inode.** It says: regular file, 221 bytes, owner root, mode 0644, and its data **extent**: "logical block 0 of this file is physical block 9,502,721 of the filesystem, length 1 block".
4. **Block → sector.** One 4 KiB block = 8 sectors of 512 B, so filesystem block 9,502,721 starts at sector 9,502,721 × 8 = 76,021,768 *counted from the start of the partition*.
5. **Partition → disk.** The partition starts at disk sector 2,099,200, so the drive is asked for LBA 76,021,768 + 2,099,200 = 78,120,968 (8 sectors).
6. **The drive does its part.** A hard disk moves its head to that track; an SSD's controller (its *flash translation layer*) looks up which flash page currently holds that LBA.

**Reproduce it yourself (ext4 on a plain partition; replace sda2 with your root device from df /)**

```bash
$ ls -i /etc/hosts                                   # inode number
$ sudo debugfs -R "imap <1835021>" /dev/sda2          # which block group and offset hold that inode
$ sudo debugfs -R "stat /etc/hosts" /dev/sda2          # full inode, including EXTENTS: (0):9502721
$ sudo filefrag -v /etc/hosts                         # same extents via a normal tool
$ cat /sys/class/block/sda2/start                     # partition start sector
$ sudo dd if=/dev/sda2 bs=4096 skip=9502721 count=1 2>/dev/null | head -c 120   # read the raw block: it's your hosts file
```

**sudo debugfs -R "stat /etc/hosts" /dev/sda2 (excerpt)**

```text
Inode: ①1835021   Type: regular    Mode:  0644   Flags: ②0x80000
User:     0   Group:     0   Size: ③221
Links: 1   Blockcount: ④8
ctime: 0x66fd2a3d -- Wed Oct  2 11:20:45 2026
mtime: 0x66fd2a3d -- Wed Oct  2 11:20:45 2026
EXTENTS:
⑤(0):9502721
```

**What each numbered field means:**

- **①** The inode number from the directory entry.
- **②** **Flags 0x80000** = EXT4_EXTENTS_FL: this file uses extents (not old-style block pointers).
- **③** **Size** in bytes: only the first 221 bytes of the block are meaningful.
- **④** **Blockcount** in 512-byte units: 8 × 512 = one 4 KiB block allocated.
- **⑤** **Extent list**: "logical block 0 → physical block 9502721". A big file shows ranges like `(0-32767):1081344-1114111`.

**How big files are tracked.** Older filesystems stored one pointer per block (a 1 GiB file needed 262,144 pointers, spread over "indirect blocks"). ext4 stores **extents** instead: "these N blocks are contiguous starting at X". Four extents fit inside the inode itself; larger or fragmented files get a small tree of extent blocks. XFS and btrfs use the same idea with B+trees.

**Why this is fast in practice.** Recently used directory entries (the *dentry cache*), inodes (the *inode cache*) and data blocks (the *page cache*) all stay in RAM, so a second `cat /etc/hosts` never touches the disk. Run `sudo sh -c 'echo 3 > /proc/sys/vm/drop_caches'` on a test VM and time the first `ls -R /usr` versus the second to feel the difference.

**Which filesystem?** ext4 (Ubuntu/Debian default, very robust), XFS (RHEL default, scales well for large files and parallel writes), btrfs and ZFS (snapshots, checksums, compression), tmpfs (lives in RAM), and network filesystems like NFS. Chapter 22 goes inside ext4 and XFS in depth. With that foundation, the rest of this chapter — the directory layout, links, `ls -l` and `stat` — is about using the structures you now understand.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

There are no drive letters. One tree starts at `/` (root), and every disk, USB stick or network share is **mounted** somewhere inside it.

| Path | What's there | Why an SRE cares |
|---|---|---|
| `/etc` | System configuration (text files) | fstab, hosts, resolv.conf, ssh, systemd overrides, sysctl.d |
| `/var` | Variable data: logs, caches, spools, DBs | `/var/log` filling the disk is the #1 "disk full" cause |
| `/home`, `/root` | User homes; root's home | dotfiles, ssh keys in `~/.ssh` |
| `/usr` | Installed programs and libraries (`/usr/bin`, `/usr/lib`) | Read-mostly; on modern distros `/bin` → `/usr/bin` |
| `/opt` | Third-party apps | Vendor software |
| `/tmp` | Temporary files, often tmpfs (RAM) | Sticky bit; may be wiped on reboot; files in tmpfs use memory |
| `/dev` | Device files | `/dev/sda`, `/dev/nvme0n1`, `/dev/null`, `/dev/zero`, `/dev/urandom` |
| `/proc` | Virtual: process and kernel info, generated on read | `/proc/PID/`, `/proc/meminfo`, `/proc/loadavg` |
| `/sys` | Virtual: devices, drivers, cgroups | `/sys/fs/cgroup`, `/sys/block/*/queue` |
| `/boot` | Kernel, initramfs, GRUB | Full `/boot` breaks kernel upgrades |
| `/run` | Runtime state (tmpfs): PID files, sockets | Cleared at boot |

## Inodes: what a file really is

A file has three separate parts. The **data blocks** hold the bytes. The **inode** holds the metadata: type, permissions, owner, size, timestamps, link count, and pointers to the data blocks — but *not the name*. The **directory entry** (dentry) is just a name → inode number mapping stored inside a directory.

<p align="center"><img src="assets/04-inode-and-hard-links.svg" alt="Directory entries pointing to an inode" width="760"></p>

*Figure: Two names (hard links) share inode 1048, so its link count is 2. A symlink is its own inode whose content is a path. Deleting a name decrements the link count; data is freed only when the count is 0 *and* no process has the file open.*

> **Animation:** The red dashed links flow from the two directory entries into the same inode: two names, one file. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

### Hard link vs symbolic (soft) link

|   | Hard link `ln a b` | Symlink `ln -s a b` |
|---|---|---|
| What it is | Another name for the same inode | A tiny file containing a path |
| Inode number | Same as original | Different |
| If original deleted | Still works (data kept) | Dangling, broken |
| Across filesystems | No (inode numbers are per-FS) | Yes |
| To directories | No (would create loops) | Yes |

## Reading `ls -l` field by field

**ls -li /etc/passwd /usr/bin/passwd /tmp**

```text
①  ②         ③④   ⑤   ⑥      ⑦     ⑧            ⑨
1835032 -rw-r--r-- 1 root root   2891 Oct 14 09:12 /etc/passwd
1840117 -rwsr-xr-x 1 root root  64152 May 30  2024 /usr/bin/passwd
      2 drwxrwxrwt 18 root root   4096 Dec 19 10:41 /tmp
```

**What each numbered field means:**

- **①** **Inode number** (from `-i`). Same number = hard links to the same file.
- **②** **Type + permissions** (10 chars). First char is type: `-` file, `d` directory, `l` symlink, `c` char device, `b` block device, `s` socket, `p` named pipe. Then three triplets rwx for owner, group, others. `s` in owner-execute = setuid; `t` in others-execute = sticky (chapter 4).
- **③** **Link count.** For files: number of hard links. For directories: 2 + number of subdirectories (its own `.`, its name in the parent, and each child's `..`).
- **④** **Owner** user.
- **⑤** **Group** owner.
- **⑥** **Size in bytes.** For a directory it's the size of the directory listing itself, not its contents (use `du`). Use `-h` for K/M/G.
- **⑦** **mtime** (last content change). Shows a year instead of time if older than ~6 months.
- **⑧** (as 7)
- **⑨** **Name.** For symlinks, `-> target` follows.

## Reading `stat`

**stat /etc/hosts**

```text
  File: /etc/hosts
  Size: 221  ①     Blocks: 8  ②      IO Block: 4096   regular file
Device: 259,2 ③   Inode: 1835021     Links: 1
Access: (0644/-rw-r--r--) ④ Uid: (    0/    root)   Gid: (    0/    root)
Access: 2026-12-19 08:01:02.112 +0000  ⑤
Modify: 2026-10-02 11:20:45.000 +0000  ⑥
Change: 2026-10-02 11:20:45.000 +0000  ⑦
 Birth: 2026-10-02 11:20:45.000 +0000
```

**What each numbered field means:**

- **①** **Size**: logical bytes.
- **②** **Blocks**: 512-byte units actually allocated (8 × 512 = 4 KiB). If Size is huge but Blocks is small, it's a **sparse file** — explains `ls` vs `du` differences.
- **③** **Device** major,minor of the filesystem it lives on.
- **④** Permissions in **octal** and symbolic form.
- **⑤** **atime**: last read. Often not updated every read (mount option `relatime`) because writing on every read is expensive.
- **⑥** **mtime**: last change to *contents*.
- **⑦** **ctime**: last change to the *inode* (contents, permissions, owner, link count). It is **not** "creation time"; that's `Birth` (if the filesystem records it). A classic trick question.

### Deep dive: how a path is resolved

```mermaid
flowchart LR
    P["open('/var/log/app.log')"] --> R["start at root dentry '/'"]
    R --> V["lookup 'var' in dcache<br/>(miss -> read dir block from disk)"]
    V --> C1{"x permission on /var?"}
    C1 -->|no| E1["EACCES"]
    C1 -->|yes| L["lookup 'log' -> check mount table<br/>(crossing into another FS?)"]
    L --> A["lookup 'app.log' -> inode number"]
    A --> I["read inode (icache) -> check r/w bits,<br/>ACLs, LSM (SELinux)"]
    I --> F["allocate struct file, lowest free fd number"]
```

Every component of the path is one dentry lookup. The kernel caches successful *and* failed lookups ("negative dentries"), which is why repeated `stat()` of missing files is cheap — and why a workload that probes millions of non-existent paths can bloat `dentry` slab memory (`slabtop`). Symlinks are followed during this walk (limit: 40 hops, else `ELOOP`). Mount points are checked at each step: that is how `/var/log` can live on a different disk than `/`.

> [!IMPORTANT]
> **Interview check — chapter 3**
>
> **Q: `df` says the disk has free space, but you get "No space left on device". Why?** You're out of **inodes**, not blocks. Each file needs one inode; millions of tiny files (session files, mail queue, cache shards) can use them all. Check `df -i`: `IUse%` at 100%. Find the culprit with `for d in /var/*; do echo "$(find "$d" -xdev | wc -l) $d"; done | sort -n`. Fix by deleting the small files; long term, fix the app or rebuild with more inodes (ext4 fixes inode count at mkfs; XFS allocates dynamically).
>
> **Q: What's in an inode? What isn't?** Type, mode, uid/gid, size, timestamps, link count, block pointers/extents. Not the filename — names live in directory entries. That's why rename within a filesystem is instant (it only rewrites a dentry) and why hard links work.

---

[← Previous](02-the-shell.md) · [Index](README.md) · [Next →](04-permissions.md)
