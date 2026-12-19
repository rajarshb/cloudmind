# 3 · The filesystem: where everything lives

[← Previous](02-the-shell.md) · [Index](README.md) · [Next →](04-permissions.md)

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

<p align="center"><img src="assets/03-inode-and-hard-links.svg" alt="Directory entries pointing to an inode" width="760"></p>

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
