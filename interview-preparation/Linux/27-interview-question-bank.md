# Interview question bank

[← Previous](26-gpu-ai-infrastructure.md) · [Index](README.md) · [Next →](28-study-plan-and-cheat-sheet.md)

131 questions with detailed model answers, grouped by topic. Each one is tagged with the **minimum level** at which it is commonly asked (IC4 = SRE / Platform Engineer, IC5 = Senior, IC6 = Staff / Principal). Senior candidates are expected to answer the lower-level questions fluently and with more depth.

**How to practise:** read the question, answer it out loud (or write it down), *then* expand the answer. Interviewers grade the path of your reasoning — what you check first, what you rule out, what trade-offs you name — not just the final fact.

| Topic | Questions |
|---|---|
| [Basics](#basics) | 7 |
| [Files](#files) | 7 |
| [Permissions](#permissions) | 5 |
| [Users](#users) | 3 |
| [Processes](#processes) | 9 |
| [Boot](#boot) | 5 |
| [Memory](#memory) | 9 |
| [CPU](#cpu) | 7 |
| [Storage](#storage) | 8 |
| [Network](#network) | 15 |
| [Kernel](#kernel) | 5 |
| [Containers](#containers) | 6 |
| [Troubleshooting](#troubleshooting) | 7 |
| [Bash](#bash) | 5 |
| [Security](#security) | 3 |
| [Tuning](#tuning) | 2 |
| [Memory internals](#memory-internals) | 5 |
| [Concurrency](#concurrency) | 5 |
| [Filesystems](#filesystems) | 4 |
| [Firewall](#firewall) | 3 |
| [Virtual networking](#virtual-networking) | 3 |
| [Time](#time) | 3 |
| [GPU/AI infra](#gpuai-infra) | 5 |

By level: IC4 = 47, IC5 = 58, IC6 = 26.

## Basics

<details>
<summary><b>1. What is the difference between a process and a thread in Linux?</b> &nbsp;<code>IC4</code></summary>

Both are "tasks" to the kernel, created with `clone()`. A process has its own address space, fd table and credentials. Threads are tasks created with flags that **share** the address space, fds, signal handlers with others in the same thread group (TGID = the PID you see). Threads are cheaper to create and switch, communicate through shared memory, but one bad thread can corrupt or crash the whole process. See threads with `ps -eLf` or `top -H`; each has a TID under `/proc/PID/task/`.

</details>

<details>
<summary><b>2. What does "everything is a file" mean, and give three non-obvious examples.</b> &nbsp;<code>IC4</code></summary>

Most resources are exposed through the file API (open/read/write/close) and the filesystem namespace. Examples: `/proc/PID/fd/` lists a process's open files as symlinks; `/sys/block/sda/queue/scheduler` — reading shows the I/O scheduler, writing changes it; `/dev/null`, `/dev/urandom`; sockets and pipes are fds; cgroup limits are set by writing to files in `/sys/fs/cgroup`. The benefit: one set of tools and permission model for everything.

</details>

<details>
<summary><b>3. What are stdin, stdout, stderr? How do you send both stdout and stderr to a file?</b> &nbsp;<code>IC4</code></summary>

File descriptors 0, 1, 2 opened for every process (inherited from the parent). `cmd > out.log 2>&1` — redirect 1 to the file, then make 2 a copy of 1. Order matters: `cmd 2>&1 > out.log` sends stderr to the terminal (where 1 pointed at that moment) and only stdout to the file. Bash shorthand: `&> out.log`.

</details>

<details>
<summary><b>4. What does exit code 127, 126, 130, 137 and 143 mean?</b> &nbsp;<code>IC4</code></summary>

127 command not found; 126 found but not executable (permissions, noexec mount); 128+N = killed by signal N: 130 = SIGINT (Ctrl+C), 137 = SIGKILL (often OOM killer or kubelet), 143 = SIGTERM (normal graceful stop). 1 and 2 are general errors/misuse by convention.

</details>

<details>
<summary><b>5. Difference between a login shell and a non-login, interactive shell? Why does it matter?</b> &nbsp;<code>IC4</code></summary>

Login shells (ssh login, `bash -l`, `su -`) read `/etc/profile` and `~/.bash_profile`/`~/.profile`; interactive non-login shells read `~/.bashrc`. Scripts, cron and systemd read neither. That's why "it works in my terminal but not in cron": PATH and variables defined in rc files aren't there. Fix: set environment explicitly in the script/unit.

</details>

<details>
<summary><b>6. How do you find which package a file belongs to, and what files a package installed?</b> &nbsp;<code>IC4</code></summary>

Debian/Ubuntu: `dpkg -S /usr/bin/dig`, `dpkg -L dnsutils`, `apt-file search` for files not installed. RHEL: `rpm -qf /usr/bin/dig`, `rpm -ql bind-utils`, `dnf provides */dig`. Verify integrity of installed files: `rpm -V pkg` / `debsums`.

</details>

<details>
<summary><b>7. What is the difference between a static and a dynamically linked binary? How do you inspect it?</b> &nbsp;<code>IC5</code></summary>

Static binaries contain all library code (bigger, no runtime deps — Go binaries often are). Dynamic binaries reference shared libraries (`libc.so.6`) loaded at start by `ld-linux.so`; this saves memory (shared pages) and allows library security updates without rebuilding. Inspect with `file bin`, `ldd bin` (lists libs; don't run ldd on untrusted binaries), `readelf -d`. Missing libs → "error while loading shared libraries". `LD_LIBRARY_PATH` and `/etc/ld.so.conf` + `ldconfig` control the search.

</details>

## Files

<details>
<summary><b>8. Hard link vs soft link?</b> &nbsp;<code>IC4</code></summary>

A hard link is another directory entry pointing to the same inode: same inode number, survives deletion of the "original", can't cross filesystems or point to directories. A symlink is a separate inode whose content is a path; it can cross filesystems and point to directories but breaks if the target moves. `ls -li` shows the difference (inode number, link count, `l` type, `->`).

</details>

<details>
<summary><b>9. What is an inode, and what happens when you run out?</b> &nbsp;<code>IC4</code></summary>

The on-disk structure holding a file's metadata (type, mode, owner, size, times, link count, block pointers) — not its name. Each file uses one. Running out gives "No space left on device" while `df -h` shows free space; `df -i` shows 100% IUse. Find directories with huge file counts and clean them; long-term, fix the app or use XFS (dynamic inode allocation) / format ext4 with more inodes (`-i` bytes-per-inode).

</details>

<details>
<summary><b>10. What is the difference between atime, mtime and ctime?</b> &nbsp;<code>IC4</code></summary>

atime = last access (read); mtime = last content modification; ctime = last inode change (contents, permissions, owner, links, rename). ctime is not creation time; creation time is "birth" (`stat` shows it on ext4/XFS with statx). `chmod` changes ctime only. `relatime`/`noatime` mount options reduce atime writes for performance.

</details>

<details>
<summary><b>11. You delete a 50 GB log file but df doesn't change. Why and how do you fix it?</b> &nbsp;<code>IC5</code></summary>

A process still has the file open. Deleting removed the name (link count 0) but the inode and blocks stay until the last open fd closes. Find it: `lsof +L1` or `ls -l /proc/*/fd | grep deleted`. Fix: make the app reopen its log (SIGHUP / logrotate postrotate), restart it, or truncate via fd: `: > /proc/PID/fd/N`. Prevent: logrotate with `copytruncate` or proper reopen signals; never `rm` active logs — truncate them.

</details>

<details>
<summary><b>12. What happens at the filesystem level when you rename a file? Is it atomic?</b> &nbsp;<code>IC5</code></summary>

Within one filesystem, `rename()` just rewrites directory entries; the inode and data don't move, so it's fast and atomic — readers see either the old or the new file, never half. That's the basis of the safe-write pattern: write to `file.tmp`, fsync it, rename over `file`, fsync the directory. Across filesystems, `mv` copies then deletes — not atomic.

</details>

<details>
<summary><b>13. What is a sparse file? Why might ls and du disagree on its size?</b> &nbsp;<code>IC5</code></summary>

A file with "holes": ranges never written, which read as zeros but take no disk blocks. `ls -l` shows the logical size; `du` shows allocated blocks. VM disk images, databases and core dumps are often sparse. Create one: `truncate -s 10G f`. Copying with tools that don't preserve holes (`cp --sparse=always`, `rsync -S` do) can fill the disk unexpectedly.

</details>

<details>
<summary><b>14. Explain the page cache, dentry cache and inode cache and how they interact during a read().</b> &nbsp;<code>IC6</code></summary>

read() → VFS resolves the path via the **dentry cache** (name → inode lookups, including negative entries), getting the **inode** from the inode cache (or disk). The data lookup checks the **page cache** (indexed by inode + offset) — hit returns from RAM; miss allocates pages, issues block I/O (with read-ahead for sequential patterns), and the process sleeps until completion. All three are reclaimable under memory pressure; dentries/inodes live in slab (SReclaimable). `vfs_cache_pressure` tunes how aggressively they're reclaimed relative to page cache. Direct I/O (`O_DIRECT`) bypasses the page cache, used by databases that manage their own buffer pools.

</details>

## Permissions

<details>
<summary><b>15. Explain 755, 644, 600, 1777, 4755.</b> &nbsp;<code>IC4</code></summary>

755 rwxr-xr-x (dirs, executables); 644 rw-r--r-- (normal files); 600 rw------- (private keys, secrets); 1777 rwxrwxrwt (world-writable with sticky bit, like /tmp: only owners may delete their files); 4755 rwsr-xr-x (setuid executable, runs as file owner).

</details>

<details>
<summary><b>16. What does the execute bit mean on a directory?</b> &nbsp;<code>IC4</code></summary>

Permission to traverse it: access entries by name, cd into it. Read without execute lets you list names but not stat or open them. Execute without read lets you open a file if you know its exact name, but not list the directory. You need x on every directory in a path to reach a file.

</details>

<details>
<summary><b>17. What is umask? With umask 027, what permissions do new files and directories get?</b> &nbsp;<code>IC4</code></summary>

A mask of bits removed from the default creation mode (666 files, 777 dirs). 027 removes write for group and all for others: files 640 (rw-r-----), dirs 750 (rwxr-x---). Set per shell (`umask 027`), in /etc/login.defs, or per service (`UMask=` in systemd).

</details>

<details>
<summary><b>18. What are Linux capabilities and why are they better than setuid root?</b> &nbsp;<code>IC5</code></summary>

Root's privileges split into units like CAP_NET_BIND_SERVICE, CAP_NET_ADMIN, CAP_SYS_PTRACE, CAP_SYS_ADMIN. A binary or process gets only what it needs: `setcap cap_net_bind_service=+ep /usr/bin/myserver` lets it bind port 443 without being root. Containers drop most capabilities by default; `--privileged` gives them all (dangerous). Inspect with `getpcaps PID` or `capsh --decode` on the CapEff value from /proc/PID/status. Limitation: CAP_SYS_ADMIN is so broad it's nearly root.

</details>

<details>
<summary><b>19. A web server gets "Permission denied" reading a file that has 644 permissions. What do you check?</b> &nbsp;<code>IC5</code></summary>

1) Every parent directory needs x for the server's user: `namei -l /path/file`. 2) Which user the server actually runs as (`ps -o user= -p PID`). 3) SELinux/AppArmor: `ls -Z`, `ausearch -m avc -ts recent`; fix the label with `restorecon -Rv` or `semanage fcontext`. 4) ACLs (`getfacl`). 5) systemd sandboxing (`ProtectHome=`, `ReadOnlyPaths=`). 6) Mount options and container volume mounts (rootless UID mapping).

</details>

## Users

<details>
<summary><b>20. What is in /etc/passwd vs /etc/shadow? Why are they separate?</b> &nbsp;<code>IC4</code></summary>

passwd: username, x, UID, GID, GECOS, home, shell — world-readable because many programs map UIDs to names. shadow: password hashes and aging info — root-only, so hashes can't be stolen and cracked offline by normal users. Group equivalents: /etc/group and /etc/gshadow.

</details>

<details>
<summary><b>21. How do you give a user the ability to restart one service without full root?</b> &nbsp;<code>IC4</code></summary>

A sudoers drop-in edited with `visudo -f /etc/sudoers.d/deploy`: `%deploy ALL=(root) NOPASSWD: /usr/bin/systemctl restart api.service`. Use full paths, avoid wildcards and commands that spawn shells (editors, less, find -exec) which allow escapes. Alternatively a polkit rule. Verify with `sudo -l -U user`.

</details>

<details>
<summary><b>22. How do you lock a user account immediately, including existing sessions and SSH keys?</b> &nbsp;<code>IC5</code></summary>

`usermod -L user` locks the password (prefixes ! to the hash) but SSH keys still work. Also: `usermod -e 1 user` (expire account — blocks all PAM logins including keys), or set the shell to nologin, remove/rename `authorized_keys`, then kill sessions: `pkill -KILL -u user` / `loginctl terminate-user user`. In fleets, disable in the central directory (LDAP/IdP) and revoke SSH certificates.

</details>

## Processes

<details>
<summary><b>23. What is a zombie process? How do you get rid of it?</b> &nbsp;<code>IC4</code></summary>

A process that has exited but whose parent hasn't called wait() to read its exit status. It holds only a PID table entry. You can't kill it — it's dead. Find the parent (`ps -o ppid= -p ZPID`), signal it (SIGCHLD) or fix/restart it; when the parent dies, init (PID 1) adopts and reaps the zombies. Problematic only in large numbers (PID exhaustion).

</details>

<details>
<summary><b>24. What is an orphan process?</b> &nbsp;<code>IC4</code></summary>

A process whose parent exited first. The kernel re-parents it to PID 1 (or the nearest "subreaper", e.g. systemd user instance or a container init), which will reap it when it exits. Daemons historically became orphans on purpose (double-fork). Not a problem by itself.

</details>

<details>
<summary><b>25. Difference between SIGTERM and SIGKILL? Why not always use kill -9?</b> &nbsp;<code>IC4</code></summary>

SIGTERM (15) asks the process to exit; it can catch it, finish requests, flush data, close connections, remove lock files. SIGKILL (9) can't be caught — the kernel removes the process immediately: buffers aren't flushed, temp files and locks remain, child processes may be orphaned, databases may need crash recovery. Always TERM, wait, then KILL as last resort. Note even SIGKILL doesn't take effect while a task is in D state.

</details>

<details>
<summary><b>26. Explain the process states shown in ps.</b> &nbsp;<code>IC4</code></summary>

R running/runnable; S interruptible sleep (waiting for an event); D uninterruptible sleep (in kernel, typically I/O — not killable until it returns); T stopped; t traced; Z zombie; I idle kernel thread. Modifiers: s session leader, l multi-threaded, + foreground group, &lt; high priority, N low priority.

</details>

<details>
<summary><b>27. How does fork() avoid copying all memory? What is copy-on-write?</b> &nbsp;<code>IC5</code></summary>

After fork the child shares the parent's physical pages; both page tables mark them read-only. On the first write by either side, a page fault occurs and the kernel copies just that page. Since most forks are followed by exec (which discards the memory anyway), little gets copied. Caveat: a large process (e.g. Redis 50 GB doing BGSAVE fork) can double memory use if many pages are written during the child's life — why Redis recommends `overcommit_memory=1` and spare RAM.

</details>

<details>
<summary><b>28. What is a process's "D state" and why can't you kill it?</b> &nbsp;<code>IC5</code></summary>

Uninterruptible sleep: the task is inside a kernel code path waiting for something (usually block I/O or NFS) where being interrupted would leave state inconsistent. Signals are queued but only acted on when the call returns. Debug: `cat /proc/PID/stack` or `wchan` column; dmesg "hung_task" warnings; check the storage/NFS server. Newer kernels have TASK_KILLABLE for some paths (e.g. NFS) so SIGKILL works there. Many D tasks inflate load average.

</details>

<details>
<summary><b>29. What is the difference between nice and cgroup CPU limits?</b> &nbsp;<code>IC5</code></summary>

Nice (−20..19) changes a task's weight relative to others only when they compete for CPU; an idle box still lets a niced process use 100%. cgroup `cpu.weight` is the same idea per group. `cpu.max` is a hard quota: the group is throttled even if CPUs are idle. Use weights for fairness, quotas for strict caps (accepting the throttling latency risk).

</details>

<details>
<summary><b>30. How would you find all open files and network connections of a process?</b> &nbsp;<code>IC5</code></summary>

`ls -l /proc/PID/fd` (each fd as a symlink: files, `socket:[inode]`, pipes), `lsof -p PID` (resolves sockets to addresses), `ss -tanp | grep pid=PID`. Count vs limit: `ls /proc/PID/fd | wc -l` and `grep "open files" /proc/PID/limits`.

</details>

<details>
<summary><b>31. Your container's app is PID 1 and you see zombies accumulating and SIGTERM ignored. Explain both.</b> &nbsp;<code>IC6</code></summary>

PID 1 is special: the kernel doesn't apply default signal actions to it, so a SIGTERM with no handler is ignored (the app must install a handler), and orphaned descendants get re-parented to it, so it must reap them. Most apps don't do either. Fix: use a minimal init (`tini`, `dumb-init`, `docker run --init`, `shareProcessNamespace` in K8s), or handle SIGTERM/SIGCHLD in the app. Also ensure the entrypoint uses `exec` so the shell doesn't sit as PID 1 swallowing signals.

</details>

## Boot

<details>
<summary><b>32. Describe the Linux boot process.</b> &nbsp;<code>IC4</code></summary>

Firmware (UEFI/BIOS POST) → boot loader (GRUB2 from the ESP/MBR) loads kernel + initramfs with a command line → kernel initializes hardware, memory, scheduler → initramfs loads drivers (storage, LVM, LUKS) and mounts the real root → switch_root and exec /sbin/init (systemd, PID 1) → systemd activates default.target (multi-user/graphical) by starting units in dependency order: mounts, udev, journald, network, sshd, services → login prompts. See chapter 8 for the stepper.

</details>

<details>
<summary><b>33. How do you make a service start at boot, and what does "enable" actually do?</b> &nbsp;<code>IC4</code></summary>

`systemctl enable api` creates a symlink from the unit's [Install] WantedBy target (e.g. `/etc/systemd/system/multi-user.target.wants/api.service`), so starting that target pulls it in. It doesn't start it now; `enable --now` does both. `mask` links the unit to /dev/null so nothing can start it.

</details>

<details>
<summary><b>34. A server doesn't come back after reboot. How do you debug it?</b> &nbsp;<code>IC5</code></summary>

Get console access (cloud serial console, iDRAC/iLO, hypervisor console). Identify the stage: no GRUB menu (firmware/boot disk), kernel panic (bad kernel/initramfs — boot the previous kernel from GRUB), dropped into dracut shell (root FS not found: wrong UUID, missing driver, LVM not activated), emergency mode (bad /etc/fstab entry — fix or add `nofail`, fsck errors), or boots but unreachable (network config, sshd, firewall). Afterwards check `journalctl -b -1`. Prevention: test fstab with `mount -a`, keep old kernels, roll kernel changes through canaries.

</details>

<details>
<summary><b>35. How do you reset a forgotten root password?</b> &nbsp;<code>IC5</code></summary>

With console access: at GRUB edit the kernel line and append `rd.break` (RHEL) or `init=/bin/bash`, boot, remount root rw (`mount -o remount,rw /sysroot`; `chroot /sysroot` on RHEL), run `passwd`, on SELinux systems `touch /.autorelabel`, then reboot. In cloud, attach the volume to a rescue instance or use cloud-init/SSM. Mention that this is why physical/console access and Secure Boot/GRUB passwords/disk encryption matter.

</details>

<details>
<summary><b>36. What's the difference between Wants=, Requires=, After= in systemd?</b> &nbsp;<code>IC5</code></summary>

Wants=: pull the other unit in, but don't fail if it fails. Requires=: pull it in, and stop this unit if the other is stopped/fails to start. After=/Before=: ordering only — without them, required units start in parallel. So the usual pair is `Wants=network-online.target` + `After=network-online.target`. BindsTo= is stronger than Requires= (stop when the other goes away for any reason).

</details>

## Memory

<details>
<summary><b>37. free shows only 200 MB free on a 64 GB server. Is the server out of memory?</b> &nbsp;<code>IC4</code></summary>

Probably not. Linux uses unused RAM for page cache; "free" is truly idle memory. Look at "available" (MemAvailable), which includes reclaimable cache. Real memory pressure shows as low available, swap-in/out activity in vmstat, rising PSI memory, major faults, kswapd CPU and OOM kills.

</details>

<details>
<summary><b>38. What is swap? Is using swap bad?</b> &nbsp;<code>IC4</code></summary>

Disk space used to hold anonymous memory pages evicted from RAM. Having some swapped-out cold pages is fine and frees RAM for cache. Continuous swap-in/out (thrashing) is bad: every access becomes a disk I/O. Some environments disable swap (Kubernetes historically required it), others keep a small swap or zram as a safety buffer. Tune willingness with `vm.swappiness`.

</details>

<details>
<summary><b>39. What is the OOM killer and how does it choose a victim?</b> &nbsp;<code>IC4</code></summary>

When the kernel can't reclaim enough memory for an allocation, it kills a process to free memory. It computes `oom_score` mostly from the process's memory footprint (RSS + swap + page tables) as a proportion of allowed memory, adjusted by `oom_score_adj` (−1000 = exempt, +1000 = kill first). In a cgroup with memory.max, only tasks in that cgroup are candidates. Evidence: dmesg "Out of memory: Killed process", `memory.events` oom_kill counter.

</details>

<details>
<summary><b>40. Explain RSS, VSZ, PSS and USS.</b> &nbsp;<code>IC5</code></summary>

VSZ: total virtual address space mapped (includes reserved-but-untouched). RSS: pages resident in RAM, including shared library pages (overcounts across processes). PSS: proportional set size — shared pages divided among sharers, so PSS sums correctly across processes. USS: unique set size — memory freed if the process exits. Use `smem` or /proc/PID/smaps_rollup for PSS/USS.

</details>

<details>
<summary><b>41. What is memory overcommit and the three modes of vm.overcommit_memory?</b> &nbsp;<code>IC5</code></summary>

Allowing processes to allocate more virtual memory than RAM+swap, because most never touch all of it. 0 (heuristic, default): refuse only obviously excessive requests. 1 (always): never refuse; rely on OOM killer (Redis recommends). 2 (strict): commit limit = swap + RAM × overcommit_ratio%; malloc fails instead of OOM later (some databases and safety-critical systems). Committed_AS in /proc/meminfo shows promised memory.

</details>

<details>
<summary><b>42. What is a page fault? Minor vs major?</b> &nbsp;<code>IC5</code></summary>

A CPU exception when a process accesses a virtual page not currently mapped in its page table. Minor: the data is already in RAM (first touch of a zeroed page, CoW, a page in the page cache) — microseconds. Major: the kernel must read from disk (swap or file) — milliseconds. Spikes in major faults (`pidstat -r`, `sar -B`) mean memory pressure or a cold cache. Invalid access → SIGSEGV.

</details>

<details>
<summary><b>43. Describe Linux memory reclaim: kswapd, direct reclaim, watermarks and why latency suffers.</b> &nbsp;<code>IC6</code></summary>

Each memory zone has min/low/high watermarks. When free memory drops below low, **kswapd** wakes and reclaims in the background (drops clean cache, writes dirty pages, swaps anon pages, shrinks slab) until high. If allocations outpace it and free drops below min, the allocating task does **direct reclaim** itself — stalling the application (shows as latency spikes, PSI memory "some/full"). Reclaim picks from inactive LRU lists (file vs anon balance by swappiness; newer kernels use multi-gen LRU). Tunables: `vm.min_free_kbytes`, `vm.watermark_scale_factor` to wake kswapd earlier. Monitor `pgscan_direct`/`allocstall` in /proc/vmstat.

</details>

<details>
<summary><b>44. How do Transparent Huge Pages affect databases?</b> &nbsp;<code>IC6</code></summary>

THP backs memory with 2 MiB pages automatically, cutting TLB misses. But khugepaged compaction and the need to find contiguous memory can cause allocation stalls, and with fork/CoW a single write copies 2 MiB. Sparse access patterns waste memory (bloat). Redis, MongoDB, Oracle and others advise `madvise` or `never`. Explicit hugetlbfs pages (preallocated) are used by DBs/DPDK for predictable behaviour.

</details>

<details>
<summary><b>45. Your service runs in a 4 GiB cgroup and memory.current shows 3.9 GiB, but it's not getting OOM-killed. Explain.</b> &nbsp;<code>IC6</code></summary>

memory.current counts page cache charged to the cgroup. When near memory.max, the kernel reclaims the cgroup's clean cache before invoking OOM. Check `memory.stat`: large `file`/`inactive_file` means it's cache. Real risk = `anon` + unreclaimable. Kubernetes uses working_set = usage − inactive_file for eviction. Also look at `memory.events` (high/max counts) and memory.pressure for reclaim stalls.

</details>

## CPU

<details>
<summary><b>46. What is load average?</b> &nbsp;<code>IC4</code></summary>

The 1/5/15-minute exponentially-damped average of the number of tasks running, waiting to run (R), or in uninterruptible sleep (D). Compare to CPU count: load equal to cores = fully used; above = queuing. Because Linux includes D state, high load can mean I/O problems, not CPU.

</details>

<details>
<summary><b>47. Explain us, sy, ni, id, wa, hi, si, st in top.</b> &nbsp;<code>IC4</code></summary>

us user-space code; sy kernel code on behalf of processes (syscalls, page faults, network stack); ni user code of niced processes; id idle; wa idle while I/O outstanding; hi hardware interrupt handling; si softirqs (network RX/TX, timers, block completion); st steal — time the hypervisor ran something else while your vCPU wanted to run.

</details>

<details>
<summary><b>48. A box has high %sy. What could cause it and how do you investigate?</b> &nbsp;<code>IC5</code></summary>

Many syscalls (small reads/writes, polling loops, excessive stat/open), lock contention (futex), page faults/memory management (THP compaction, reclaim), heavy networking, context-switch storms. Investigate: `pidstat -u` to find the process, `strace -c -f -p PID` (briefly) or `perf trace -s` for syscall counts, `perf top` to see kernel functions, `vmstat` cs/in columns, `pidstat -w`.

</details>

<details>
<summary><b>49. What is CPU steal time and what do you do about it?</b> &nbsp;<code>IC5</code></summary>

Time your vCPU was ready but the hypervisor scheduled another guest (oversubscribed host or burstable-instance credits exhausted, e.g. AWS T-family). Shows as `st`/%steal. App slows with no visible cause inside the VM. Options: move to a different host/instance (stop/start), use dedicated or non-burstable instance types, check CPU credit balance.

</details>

<details>
<summary><b>50. What is a context switch? Voluntary vs involuntary?</b> &nbsp;<code>IC5</code></summary>

The kernel saving one task's CPU state and restoring another's. Voluntary: the task blocked (I/O, lock, sleep) and gave up the CPU. Involuntary: the scheduler preempted it (time slice used, higher-priority task woke). High involuntary = CPU contention or throttling; high voluntary = lots of waiting. Measure with `pidstat -w` or /proc/PID/status.

</details>

<details>
<summary><b>51. Explain CFS/EEVDF and how cgroup CPU quota throttling creates tail latency.</b> &nbsp;<code>IC6</code></summary>

CFS tracked each task's weighted virtual runtime in a red-black tree, always running the task with the smallest vruntime; EEVDF (6.6+) keeps the fair-share idea but picks by earliest eligible virtual deadline, giving better latency control. Quota (`cpu.max`) is enforced per period (default 100 ms): a group with 2 CPUs quota and 8 busy threads exhausts 200 ms of CPU time in 25 ms of wall time, then is throttled for 75 ms. Requests arriving then wait → p99 spikes while average CPU looks under the limit. Detect via `cpu.stat` nr_throttled/throttled_usec. Mitigate: raise or remove limits (use requests/weights), reduce thread pools to match quota, shorter periods, or `cpu.max.burst`.

</details>

<details>
<summary><b>52. What is NUMA and how can it hurt performance?</b> &nbsp;<code>IC6</code></summary>

Non-Uniform Memory Access: each socket has local memory; remote access costs more latency and bandwidth across the interconnect. If a process's threads run on node 0 but its memory was allocated on node 1, performance drops; automatic NUMA balancing migrates pages but costs CPU. Inspect `numactl -H`, `numastat -p PID`; pin with `numactl` or cgroup cpusets. Also relevant for NIC/GPU locality: keep IRQs and processes on the node the PCIe device is attached to.

</details>

## Storage

<details>
<summary><b>53. Difference between df and du? Why might they differ?</b> &nbsp;<code>IC4</code></summary>

df reports filesystem-level block allocation; du sums sizes of files reachable by walking directories. They differ due to deleted-but-open files, files hidden under mount points, reserved blocks (5% ext4), metadata/journal, sparse files and snapshots. Check with `lsof +L1` and bind-mounting the parent to see under mount points.

</details>

<details>
<summary><b>54. How do you add a new disk and mount it persistently?</b> &nbsp;<code>IC4</code></summary>

Identify it (`lsblk`), optionally partition (`parted`/`fdisk`, GPT), make a filesystem (`mkfs.xfs /dev/nvme1n1`), get its UUID (`blkid`), create the mount point, add to /etc/fstab with UUID and options (`defaults,nofail`), run `mount -a` to test, verify with `findmnt`/`df -h`.

</details>

<details>
<summary><b>55. What is LVM and why use it?</b> &nbsp;<code>IC4</code></summary>

Logical Volume Manager: physical volumes (disks) form a volume group pool from which flexible logical volumes are carved. Benefits: grow volumes online (`lvextend -r`), span multiple disks, snapshots, move data between disks (`pvmove`) live. Cost: one more layer to understand when recovering.

</details>

<details>
<summary><b>56. Explain the output columns of iostat -x that matter, and the %util caveat.</b> &nbsp;<code>IC5</code></summary>

r/s, w/s (IOPS), rkB/s, wkB/s (throughput), r_await/w_await (ms per request including queue time = latency the app sees), aqu-sz (average queue length), %util (time with at least one request in flight). %util near 100 means saturation only for devices that serve one request at a time; SSDs/NVMe/arrays handle many in parallel, so judge by await growth and queue depth instead.

</details>

<details>
<summary><b>57. What is the difference between write(), fsync() and O_DIRECT?</b> &nbsp;<code>IC5</code></summary>

write() copies data into the page cache and returns — data is dirty in RAM, written back later. fsync() blocks until the file's data and metadata are on stable storage (and the device cache flushed). fdatasync() skips non-essential metadata. O_DIRECT bypasses the page cache, doing DMA between user buffers and device (aligned I/O), used by databases with their own caching; it doesn't guarantee durability without fsync or O_DSYNC.

</details>

<details>
<summary><b>58. What is a journaling filesystem? What does it protect and what not?</b> &nbsp;<code>IC5</code></summary>

Before changing metadata in place, the FS writes intended changes to a journal; after a crash it replays or discards incomplete transactions, so the FS is consistent without a full fsck. ext4's default `data=ordered` also writes file data before committing related metadata. It does not guarantee your recent writes survive — only fsync does.

</details>

<details>
<summary><b>59. Writes are suddenly slow every 30 seconds on a big-memory box. Why?</b> &nbsp;<code>IC5</code></summary>

Dirty page writeback: with dirty_ratio as a percentage of large RAM, gigabytes accumulate and flush in bursts; when dirty pages exceed dirty_ratio, writing processes are throttled synchronously. Check `grep -E "Dirty|Writeback" /proc/meminfo` and iostat bursts. Fix: use `vm.dirty_background_bytes`/`vm.dirty_bytes` to start writeback earlier and cap dirty memory; also check device write cache and journaling commit interval.

</details>

<details>
<summary><b>60. How would you diagnose high I/O latency on a cloud block volume?</b> &nbsp;<code>IC6</code></summary>

Separate device latency from queueing: iostat await vs aqu-sz; `biolatency` histogram and `biosnoop` for per-I/O latency and which process. Compare IOPS/throughput to the volume's provisioned limits and burst credits (gp2 burst bucket, gp3 provisioned), and the instance's EBS bandwidth limit (often the hidden bottleneck). Check I/O size (many small random writes), fsync frequency, filesystem (XFS log contention, ext4 journaling), and noisy neighbours sharing the volume. Mitigate with provisioned IOPS, larger instance, RAID 0 over volumes, local NVMe for caches, or batching fsyncs.

</details>

## Network

<details>
<summary><b>61. Explain the TCP three-way handshake and why it's three steps.</b> &nbsp;<code>IC4</code></summary>

Client sends SYN with its initial sequence number (ISN); server replies SYN-ACK with its own ISN and acknowledges client ISN+1; client ACKs server ISN+1. Three messages are the minimum for both sides to announce and confirm each other's sequence numbers (and options like MSS, window scaling, SACK). It also protects against old duplicate SYNs establishing bogus connections.

</details>

<details>
<summary><b>62. What is TIME_WAIT and why does it exist?</b> &nbsp;<code>IC4</code></summary>

The state the actively-closing side enters after the final ACK, lasting 2×MSL (60 s on Linux). It ensures the last ACK can be retransmitted if lost, and that delayed packets from the old connection don't corrupt a new one with the same 4-tuple. Lots of TIME_WAIT is normal for clients/proxies making short connections; the issue is ephemeral port exhaustion to a single destination. Fix with keep-alive/pooling, wider port range, tcp_tw_reuse.

</details>

<details>
<summary><b>63. What is CLOSE_WAIT and what does a growing count mean?</b> &nbsp;<code>IC4</code></summary>

The peer has closed its side (sent FIN, we ACKed) and our application hasn't called close() yet. A growing count is an application bug — sockets leaked (forgotten close, exceptions bypassing cleanup, pool not releasing). Find the process via `ss -tanp state close-wait` and fix the code; restart as a temporary mitigation.

</details>

<details>
<summary><b>64. How does DNS resolution work on a Linux host?</b> &nbsp;<code>IC4</code></summary>

App calls getaddrinfo() → nsswitch.conf order (files, dns, others) → /etc/hosts → resolver in /etc/resolv.conf (often systemd-resolved stub on 127.0.0.53) → recursive resolver → root → TLD → authoritative servers, with caching by TTL at each layer. Debug with getent (app view), dig (DNS view), dig +trace, resolvectl.

</details>

<details>
<summary><b>65. Connection refused vs connection timed out?</b> &nbsp;<code>IC4</code></summary>

Refused: the host answered with a TCP RST — reachable, but nothing listening on that port (or a REJECT rule). Timeout: no reply at all — firewall dropping, host down, routing problem, or SYN backlog full. Refused is fast; timeout takes the full retry period.

</details>

<details>
<summary><b>66. How do you check which process is listening on a port?</b> &nbsp;<code>IC4</code></summary>

`ss -ltnp 'sport = :8080'` (or `ss -ltnp | grep :8080`), `lsof -i :8080`, `fuser 8080/tcp`. Need root to see other users' process names. Check the bind address: 127.0.0.1 is local-only, 0.0.0.0/[::] all interfaces.

</details>

<details>
<summary><b>67. What is the difference between a public and a private IP, and what is NAT?</b> &nbsp;<code>IC4</code></summary>

Private ranges (10/8, 172.16/12, 192.168/16) aren't routed on the internet. NAT rewrites addresses at a gateway: SNAT/masquerade makes many private hosts share a public IP for outbound traffic (tracked in conntrack); DNAT forwards inbound traffic for a public IP:port to a private host (port forwarding, load balancers, Kubernetes Services via kube-proxy).

</details>

<details>
<summary><b>68. What do Recv-Q and Send-Q mean in ss, for LISTEN vs ESTABLISHED sockets?</b> &nbsp;<code>IC5</code></summary>

LISTEN: Recv-Q = connections waiting in the accept queue; Send-Q = accept queue max (backlog). Recv-Q at max → SYNs/ACKs dropped, clients time out (ListenOverflows). ESTABLISHED: Recv-Q = bytes received but not yet read by the app (app slow); Send-Q = bytes sent but not acknowledged by the peer (peer slow or network congested).

</details>

<details>
<summary><b>69. Explain MTU and how an MTU mismatch shows up.</b> &nbsp;<code>IC5</code></summary>

Maximum Transmission Unit, the largest packet a link carries (1500 Ethernet, 9001 AWS jumbo, less in tunnels/VPNs because of encapsulation overhead). If a path has a smaller MTU and ICMP "fragmentation needed" is blocked, Path MTU Discovery fails: TCP handshakes and small requests work but large transfers hang ("black hole"). Test: `ping -M do -s 1472 host` (1500 − 28). Fix: allow ICMP type 3 code 4, lower MTU, or MSS clamping.

</details>

<details>
<summary><b>70. How do iptables chains and tables relate? Where does Docker/Kubernetes put its rules?</b> &nbsp;<code>IC5</code></summary>

Tables group purpose (filter, nat, mangle, raw); chains are hook points (PREROUTING, INPUT, FORWARD, OUTPUT, POSTROUTING). Incoming packets to the host: raw/mangle/nat PREROUTING → routing → filter INPUT. Forwarded: PREROUTING → FORWARD → POSTROUTING. Docker adds DNAT in nat PREROUTING for published ports (DOCKER chain) and MASQUERADE in POSTROUTING. kube-proxy (iptables mode) programs KUBE-SERVICES DNAT chains with probabilistic rules for load balancing; ipvs or eBPF (Cilium) modes scale better.

</details>

<details>
<summary><b>71. How do you capture traffic to see whether packets reach the host?</b> &nbsp;<code>IC5</code></summary>

`tcpdump -i any -nn host X and port Y -w cap.pcap`. If SYNs arrive but no SYN-ACK leaves → local firewall, no listener, or backlog. If nothing arrives → upstream (security groups, NACLs, routing). If SYN-ACK leaves but client never sees it → return path (asymmetric routing, NAT). Capture on both ends to find where packets disappear. tcpdump sees packets before iptables INPUT on ingress and after OUTPUT on egress.

</details>

<details>
<summary><b>72. What is conntrack and what happens when the table fills?</b> &nbsp;<code>IC5</code></summary>

Netfilter's connection tracking table holding state for every flow (needed for stateful firewall rules and NAT). When full, new flows are dropped with "nf_conntrack: table full, dropping packet" in dmesg — looks like random timeouts. Raise `nf_conntrack_max` (memory cost ~300 B per entry), reduce timeouts (e.g. established, time_wait), or bypass tracking with NOTRACK for high-volume stateless traffic.

</details>

<details>
<summary><b>73. Explain TCP congestion control and what BBR changes.</b> &nbsp;<code>IC6</code></summary>

TCP limits in-flight data by min(receiver window, congestion window). Loss-based algorithms (Reno, CUBIC — Linux default) grow cwnd until packet loss, then back off, which fills buffers (bufferbloat) and performs poorly on lossy long-RTT links. BBR models bottleneck bandwidth and min RTT to pace sending at the estimated bottleneck rate, giving higher throughput and lower latency on lossy paths (Google, Netflix-style CDNs use it). Set via `net.ipv4.tcp_congestion_control=bbr` with fq qdisc. Per-connection state: `ss -ti` (cwnd, rtt, retrans, delivery_rate).

</details>

<details>
<summary><b>74. Walk through receiving a packet from NIC to application socket.</b> &nbsp;<code>IC6</code></summary>

NIC DMA-copies the frame into a ring buffer in RAM and raises an interrupt (or is polled) → driver's IRQ handler schedules NAPI → softirq NET_RX polls the ring, builds sk_buffs (GRO merges segments) → RPS/RFS may steer to another CPU → netfilter PREROUTING (conntrack, nat) → routing decision → INPUT hooks → TCP: checksum, sequence/ACK processing, places data in the socket receive queue, wakes the waiting reader (epoll) → app read() copies to user space. Drops can happen at: ring buffer full (`ethtool -S` rx_missed/no_buffer), backlog (`/proc/net/softnet_stat` 2nd column), conntrack, socket buffer full (RcvbufErrors). Tunables: ring size (`ethtool -G`), netdev_max_backlog, rmem, IRQ affinity.

</details>

<details>
<summary><b>75. How would you troubleshoot intermittent DNS latency of exactly 5 seconds in Kubernetes?</b> &nbsp;<code>IC6</code></summary>

5 s = the glibc resolver timeout, meaning a query got no reply and was retried. Classic cause: glibc sends A and AAAA queries in parallel from the same socket; conntrack race in NAT for UDP drops one. Also ndots:5 multiplies queries; CoreDNS overload; conntrack table full. Confirm with tcpdump on the node and conntrack -S (insert_failed). Fixes: `options single-request-reopen` or `use-vc`, NodeLocal DNSCache (no conntrack NAT for DNS), lower ndots or FQDNs with a trailing dot, scale CoreDNS.

</details>

## Kernel

<details>
<summary><b>76. What is a system call? Give examples and how to observe them.</b> &nbsp;<code>IC5</code></summary>

The interface by which user programs request kernel services, switching CPU into kernel mode via the syscall instruction. Examples: open/openat, read, write, mmap, fork/clone, execve, socket, connect, accept, epoll_wait, futex. Observe: `strace` (ptrace, high overhead), `perf trace`, bpftrace on tracepoints:syscalls. `strace -c` summarizes counts and time.

</details>

<details>
<summary><b>77. What are /proc and /sys? Give examples you use in debugging.</b> &nbsp;<code>IC5</code></summary>

Virtual filesystems generated by the kernel on read. /proc: per-process info (`/proc/PID/status, fd, limits, stack, smaps`) and global stats (`meminfo, loadavg, stat, net/snmp, pressure/*`) plus tunables in `/proc/sys`. /sys: structured device/driver/kernel object model — block queue settings, NIC statistics, cgroups (`/sys/fs/cgroup`), CPU frequency.

</details>

<details>
<summary><b>78. Explain epoll and why it matters for high-concurrency servers.</b> &nbsp;<code>IC6</code></summary>

select/poll pass the whole fd set each call — O(n) per wakeup. epoll keeps the interest set in the kernel (epoll_ctl) and returns only ready fds (epoll_wait), so cost scales with activity, not connection count — enabling one thread to handle tens of thousands of connections (nginx, Node, Go runtime netpoller). Level vs edge-triggered modes; EPOLLEXCLUSIVE/SO_REUSEPORT avoid thundering herd on accept. io_uring goes further with shared submission/completion rings that reduce syscalls.

</details>

<details>
<summary><b>79. How would you safely roll out a kernel upgrade across 10,000 hosts?</b> &nbsp;<code>IC6</code></summary>

Build/qualify the kernel with workload-specific benchmarks and regression tests; canary on a small, diverse set (hardware generations, workloads); define health signals (boot success, kernel errors/oops rate, latency/throughput SLOs, NIC/driver errors); progressive waves with automatic halts; drain workloads before reboot (cordon in K8s, LB depool), respect capacity and failure-domain limits (no more than N% per rack/AZ); keep the previous kernel as GRUB fallback and automated rollback; use livepatch for urgent CVEs to decouple security from reboots; track the fleet's kernel version distribution.

</details>

<details>
<summary><b>80. What is eBPF and why is it transforming observability and networking?</b> &nbsp;<code>IC6</code></summary>

A safe, verified bytecode the kernel runs (JIT-compiled) at hook points: kprobes/uprobes, tracepoints, network (XDP, tc), cgroup, LSM. The verifier guarantees termination and memory safety, so it can run in production. Data goes to user space via maps/ring buffers. Uses: low-overhead tracing (bcc, bpftrace), continuous profiling, networking without iptables (Cilium kube-proxy replacement, Katran L4 LB), security enforcement (Falco, Tetragon). Requires a recent kernel and BTF for portability (CO-RE).

</details>

## Containers

<details>
<summary><b>81. What is the difference between a container and a VM?</b> &nbsp;<code>IC4</code></summary>

A VM virtualizes hardware and runs its own kernel on a hypervisor — strong isolation, heavier (GBs, seconds-to-minutes boot). A container is a group of processes on the host kernel, isolated with namespaces, limited with cgroups, with its own root filesystem — light (MBs, milliseconds) but sharing the kernel, so kernel bugs are a shared risk. Hybrid: gVisor, Kata, Firecracker microVMs.

</details>

<details>
<summary><b>82. Which namespaces exist and what does each isolate?</b> &nbsp;<code>IC5</code></summary>

pid (process IDs), net (interfaces, routes, firewall, ports), mnt (mount table), uts (hostname), ipc (SysV IPC/POSIX MQ), user (UID/GID mappings — rootless), cgroup (cgroup root view), time (clock offsets). See with `lsns`, `ls -l /proc/PID/ns`; enter with `nsenter`.

</details>

<details>
<summary><b>83. What are cgroups and what changed in v2?</b> &nbsp;<code>IC5</code></summary>

Control groups organize processes hierarchically to account for and limit CPU, memory, I/O, PIDs. v2 has a single unified hierarchy (one tree, all controllers), consistent file names (cpu.max, memory.max, io.max), the "no internal processes" rule, PSI per cgroup, better memory controls (memory.high throttling, memory.low protection), and safe delegation to unprivileged users. Most current distros and Kubernetes 1.25+ default to v2.

</details>

<details>
<summary><b>84. How do you debug networking inside a container image that has no shell or tools?</b> &nbsp;<code>IC5</code></summary>

Use the host's tools in the container's namespace: get the PID (`docker inspect -f {{.State.Pid}}` / `crictl inspect`), then `nsenter -t PID -n ss -tanp`, `nsenter -t PID -n tcpdump -i eth0`. In Kubernetes, `kubectl debug -it pod --image=nicolaka/netshoot --target=app` adds an ephemeral container sharing namespaces.

</details>

<details>
<summary><b>85. How does overlayfs work for container images, and what are its pitfalls?</b> &nbsp;<code>IC6</code></summary>

Image layers are read-only lowerdirs stacked; the container gets a writable upperdir; the merged view shows upper files over lower. Modifying a lower file triggers copy-up of the whole file to upper (expensive for large files, e.g. a database file inside the image). Deletes create whiteout files. Pitfalls: write-heavy workloads should use volumes, not the container layer; inode/disk exhaustion of /var/lib/docker or containerd; some filesystems need d_type support (XFS ftype=1).

</details>

<details>
<summary><b>86. A container escape: what kernel-level controls reduce the blast radius?</b> &nbsp;<code>IC6</code></summary>

Run as non-root and use user namespaces (root in container maps to unprivileged host UID); drop all capabilities and add only needed ones; seccomp profile (default blocks ~40+ dangerous syscalls); read-only root filesystem; no privileged mode, no hostPath/host namespaces/docker.sock mounts; SELinux/AppArmor confinement; up-to-date kernel; sandboxed runtimes (gVisor, Kata) for untrusted code; Pod Security Standards / admission control to enforce it.

</details>

## Troubleshooting

<details>
<summary><b>87. A server is slow. Walk me through your first five minutes.</b> &nbsp;<code>IC4</code></summary>

Clarify scope and recent changes; check dashboards. On the host: uptime (load trend), dmesg -T | tail (OOM, I/O errors), vmstat 1 (r, b, si/so, wa), mpstat -P ALL 1 (per-CPU, steal), pidstat 1 (which process), iostat -xz 1 (disk latency), free -m (available), sar -n DEV/TCP,ETCP 1 (network, retransmits), top. Form a hypothesis from which resource is saturated, then drill down with strace/perf/lsof/tcpdump. Mitigate (depool, roll back, scale) before deep root-causing.

</details>

<details>
<summary><b>88. "Too many open files" — what do you do?</b> &nbsp;<code>IC4</code></summary>

Identify the process and its fd count vs limit: `ls /proc/PID/fd | wc -l`, `grep "open files" /proc/PID/limits`. Check whether it's a leak (count grows steadily; `lsof -p PID` to see what's open — often sockets in CLOSE_WAIT or never-closed files) or legitimate load. Raise the limit in the right place (systemd LimitNOFILE, container ulimit, limits.conf for login sessions) and check system-wide `fs.file-max`. Fix leaks in code.

</details>

<details>
<summary><b>89. High load average but low CPU usage. What's happening?</b> &nbsp;<code>IC5</code></summary>

Tasks in D state (uninterruptible I/O wait) count toward load. Look for processes in D (`ps -eo stat,pid,wchan:32,cmd | awk '$1 ~ /D/'`), their kernel stacks (/proc/PID/stack), iostat latency, dmesg hung-task messages, unresponsive NFS mounts (`mount -t nfs,nfs4`; a `df` that hangs is a clue). Also possible: many threads briefly runnable that sampling misses, or CPU throttling in cgroups.

</details>

<details>
<summary><b>90. How do you find what is consuming memory on a host when no process seems big enough?</b> &nbsp;<code>IC5</code></summary>

Sum of process RSS doesn't include: kernel slab (`slabtop`, SUnreclaim in meminfo), tmpfs/shmem files (`df -h -t tmpfs`, `ipcs -m`), page tables, hugepages reserved (HugePages_Total), kernel memory leaks from drivers, memory in other cgroups/VMs (balloon driver), ZFS ARC. Compare /proc/meminfo categories to account for it.

</details>

<details>
<summary><b>91. An application intermittently fails to connect to a database. How do you investigate?</b> &nbsp;<code>IC5</code></summary>

Correlate with time/load: errors per minute vs connection counts. Client: ephemeral ports (TIME_WAIT to DB IP:port), connection pool exhaustion, DNS resolution of the DB endpoint (failover changes), fd limits. Network: retransmits, conntrack drops, security group/NACL limits, MTU. Server: max_connections, listen backlog overflows (nstat), DB CPU/locks, failovers. Gather tcpdump during a failure to see SYN without SYN-ACK vs RST vs slow response.

</details>

<details>
<summary><b>92. p99 latency doubled after moving the service to bigger machines. Hypotheses?</b> &nbsp;<code>IC6</code></summary>

More cores → app spawns more threads/GC threads by default (contention, lock convoys), or the container's CPU quota is now relatively smaller vs thread count → CFS throttling. NUMA: two sockets instead of one → remote memory access, cross-node IRQ handling. Different CPU generation: frequency/power states (C-states, turbo), SMT. NIC queues/IRQ affinity not spread. Kernel/driver version differences. THP/memory settings on the new image. Method: A/B compare with perf stat (IPC, cache misses), runqlat, cpu.stat throttling, numastat, mpstat per CPU; change one variable at a time.

</details>

<details>
<summary><b>93. Design alerting for Linux host health in a 50,000-node fleet.</b> &nbsp;<code>IC6</code></summary>

Alert on symptoms that affect users (SLO burn rates) rather than every host metric; host-level signals feed automated remediation rather than paging: disk fill-rate prediction, inode usage, OOM kill rate, kernel errors (MCE, I/O errors, hung tasks), NIC errors/drops, conntrack usage, fd usage vs limit, PSI pressure, clock skew (NTP/chrony), failed systemd units. Aggregate by failure domain (rack, AZ, kernel version, hardware SKU) to spot correlated issues. Auto-drain and reimage unhealthy hosts; page humans only when automation fails or capacity is at risk.

</details>

## Bash

<details>
<summary><b>94. What does set -euo pipefail do and what are its gotchas?</b> &nbsp;<code>IC4</code></summary>

-e: exit on a command failing; -u: error on unset variables; -o pipefail: a pipeline fails if any stage fails, not just the last. Gotchas: -e is ignored in conditions (if, &&, ||) and functions called from them; `local x=$(cmd)` hides cmd's failure (declare then assign); `grep` with no matches returns 1 and kills the script — add `|| true` where that's expected; `((count++))` returns 1 when count was 0.

</details>

<details>
<summary><b>95. Write a one-liner to count HTTP status codes in an access log and show the top 5.</b> &nbsp;<code>IC4</code></summary>

`awk '{print $9}' access.log | sort | uniq -c | sort -rn | head -5`. Explain: field 9 is status in combined log format; sort groups identical values so uniq -c can count; second sort ranks numerically descending.

</details>

<details>
<summary><b>96. How would you run a command on 200 servers in parallel and collect failures?</b> &nbsp;<code>IC4</code></summary>

`xargs -P 20 -I{} sh -c 'ssh -o ConnectTimeout=5 -o BatchMode=yes {} "uptime" > out/{}.log 2>&1 || echo {} >> failed.txt' < hosts.txt`, or GNU parallel / pssh. At scale: Ansible with forks, or the fleet's orchestration (SSM Run Command, Salt). Mention timeouts, BatchMode (no password prompts hanging), concurrency limits and safe rollouts for changes.

</details>

<details>
<summary><b>97. How do you prevent two cron instances of a script from overlapping?</b> &nbsp;<code>IC5</code></summary>

`flock`: `exec 9>/run/lock/job.lock; flock -n 9 || exit 0` or in crontab `flock -n /run/lock/job.lock /path/job.sh`. The kernel releases the lock automatically if the process dies — unlike PID files, which go stale. systemd timers also avoid overlap because a service unit can't start twice.

</details>

<details>
<summary><b>98. What is the difference between $@ and $*, and why quote them?</b> &nbsp;<code>IC5</code></summary>

Unquoted, both split into words. `"$@"` expands to each argument as a separate word, preserving spaces inside arguments — what you almost always want. `"$*"` joins all args into one string separated by the first char of IFS. Example: forwarding args to another command must use `"$@"`.

</details>

## Security

<details>
<summary><b>99. How do you harden SSH on a server?</b> &nbsp;<code>IC4</code></summary>

Key-based auth only (`PasswordAuthentication no`, `KbdInteractiveAuthentication no`), `PermitRootLogin no`, restrict users/groups (`AllowGroups`), modern ciphers/KEX, short-lived SSH certificates from a CA instead of static keys at scale, bastion/jump hosts or SSM/IAP instead of public port 22, fail2ban/rate limiting, MFA, audit logging. Test config with `sshd -t` and keep a session open while changing it.

</details>

<details>
<summary><b>100. What is SELinux and how do you troubleshoot a denial?</b> &nbsp;<code>IC5</code></summary>

Mandatory Access Control: every process and file has a label (user:role:type:level); policy defines which types can access which. Enforcing mode denies and logs AVCs. Troubleshoot: `getenforce`, `ausearch -m avc -ts recent`, `audit2why`/`sealert`. Fix by correct labels (`restorecon -Rv /path`, `semanage fcontext -a -t httpd_sys_content_t "/srv/www(/.*)?"`), booleans (`setsebool -P`), or ports (`semanage port -a -t http_port_t -p tcp 8081`). Use permissive per-domain only temporarily.

</details>

<details>
<summary><b>101. A host may be compromised. What do you do?</b> &nbsp;<code>IC5</code></summary>

Don't tip off the attacker or destroy evidence: isolate from the network (security group), snapshot disk and capture memory if possible, follow the incident-response process, involve security. Look (from a trusted environment if possible): unknown processes/listeners (`ss -tlnp`, `ps -ef --forest`), new users/sudoers/authorized_keys, cron/systemd timers, modified binaries (`rpm -Va`/`debsums`), auth logs, outbound connections. Remember tools may be trojaned; the root kit may hide. Rebuild from a known-good image rather than "cleaning"; rotate credentials; find the entry point.

</details>

## Tuning

<details>
<summary><b>102. Which sysctls would you look at for a high-traffic web/proxy server and why?</b> &nbsp;<code>IC5</code></summary>

net.core.somaxconn and tcp_max_syn_backlog (accept/SYN queues), ip_local_port_range and tcp_tw_reuse (outbound ports), net.core.netdev_max_backlog (RX backlog), rmem/wmem and tcp_rmem/tcp_wmem (buffers for high BDP), nf_conntrack_max if NAT/stateful firewall, fs.file-max plus LimitNOFILE, tcp_fin_timeout and keep-alive settings, tcp_congestion_control (bbr) with fq. Always measure the bottleneck first (nstat counters) and change via sysctl.d with config management.

</details>

<details>
<summary><b>103. How do you decide whether to tune the kernel versus fix the application?</b> &nbsp;<code>IC6</code></summary>

Start from evidence: which resource is saturated and why. Kernel tuning helps when defaults are mis-sized for the workload (queue lengths, buffers, limits) or a known kernel behaviour hurts (THP, dirty ratios). If the root cause is the app's pattern (connection churn, chatty small writes, unbounded thread pools, missing pooling, N+1 queries), tuning only moves the cliff. Cost: tuning is fleet-wide config to maintain and can harm other workloads. Prefer app fixes, use tuning as a measured, documented, reversible complement.

</details>

## Memory internals

<details>
<summary><b>104. Walk through what happens on a TLB miss on x86_64.</b> &nbsp;<code>IC5</code></summary>

The MMU starts at CR3 (this process's top-level table) and uses four 9-bit slices of the virtual address to index PGD → PUD → PMD → PTE, each a 512-entry table in RAM, then adds the 12-bit offset. That is up to four dependent memory reads (partly cached by page-walk caches). A huge-page entry at PMD (2 MiB) or PUD (1 GiB) ends the walk early. If an entry is not present or the access violates permissions, the CPU raises a page fault and the kernel handles it (demand paging, CoW, swap-in) or sends SIGSEGV.

</details>

<details>
<summary><b>105. mmap vs read: when would you choose each for a database or service?</b> &nbsp;<code>IC5</code></summary>

read()/pread() copy from the page cache into your buffer on each call; you control caching and get clean error codes. mmap() maps page-cache pages into your address space so access is a plain load after the first fault: no syscall, no copy, memory shared between processes. Costs of mmap: page faults, page-table memory, TLB shootdowns on munmap, mmap_lock contention, SIGBUS on I/O errors or truncation, and the kernel controls eviction. Choose mmap for read-mostly, shared, random access that fits in RAM (LMDB, index files); explicit I/O with your own buffer pool when you need predictable latency and control (PostgreSQL, most OLTP engines).

</details>

<details>
<summary><b>106. What is Shmem in /proc/meminfo, and why can't you drop it like cache?</b> &nbsp;<code>IC5</code></summary>

Shmem is memory backing tmpfs files (/dev/shm, /run), POSIX and System V shared memory and shared anonymous mappings. Unlike clean page cache it has no backing file on disk to re-read from, so the kernel can only reclaim it by swapping. It shows as "shared" in free and is charged to the cgroup that created it. A full /dev/shm or leaked shm segments (`ipcs -m`) are a common hidden memory consumer.

</details>

<details>
<summary><b>107. Explain automatic NUMA balancing and when you would turn it off.</b> &nbsp;<code>IC6</code></summary>

The kernel periodically unmaps ranges of a task's memory; the next access causes a NUMA hinting fault telling the kernel which node is accessing which pages. It then migrates pages toward the accessing CPU's node or moves the task toward its memory. It helps long-running, unpinned workloads on multi-socket hosts. It costs page faults, migrations and TLB flushes, which can add latency jitter. Turn it off (`kernel.numa_balancing=0`) when workloads are already explicitly pinned with numactl, cpusets or Kubernetes Topology Manager, or when you see rising numa_pages_migrated correlated with latency spikes.

</details>

<details>
<summary><b>108. A host has 64 GiB "missing": not in any process RSS, not cache. Where do you look?</b> &nbsp;<code>IC6</code></summary>

Account /proc/meminfo line by line: Hugetlb (reserved huge-page pools are taken out of normal memory even if unused), Shmem (tmpfs, /dev/shm, SysV segments), SUnreclaim (kernel slab, possible leak: slabtop), PageTables (many processes mapping large regions), KernelStack, VmallocUsed, driver allocations (GPU/RDMA pinned memory, balloon drivers in VMs), and memory in other cgroups. Also compare MemTotal with installed RAM (crashkernel reservation, firmware).

</details>

## Concurrency

<details>
<summary><b>109. What is the difference between a PID and a TID?</b> &nbsp;<code>IC4</code></summary>

Every thread is a kernel task with its own TID. The threads of one process share a thread group ID (TGID), which is what user space calls the PID; for the first thread TID = TGID. `ps -L` or `/proc/PID/task/` list TIDs; top -H shows per-thread CPU. Signals sent with kill go to the whole thread group; tgkill targets one thread.

</details>

<details>
<summary><b>110. What is a futex and how does it make mutexes fast?</b> &nbsp;<code>IC5</code></summary>

A futex is an integer in user memory plus a kernel wait queue keyed by its address. Locking is an atomic compare-and-swap in user space; only if it fails does the thread call futex(FUTEX_WAIT) to sleep, and the kernel checks the value is unchanged to avoid lost wake-ups. Unlock is atomic and calls FUTEX_WAKE only if the value says there are waiters. So uncontended lock/unlock never enters the kernel; contention costs syscalls and context switches, visible in strace and pidstat -w.

</details>

<details>
<summary><b>111. Throughput stops scaling past 8 threads and CPU is only 40% used. How do you investigate?</b> &nbsp;<code>IC5</code></summary>

Classic lock contention. Check context switches (pidstat -w: high cswch/s), off-CPU time (bcc offcputime), lock tools (perf lock contention -a -b, async-profiler lock mode, Go mutex profile), and strace -f -e futex briefly to see long FUTEX_WAIT times on the same address. Then reduce the critical section, shard the lock, use lock-free structures or per-thread data. Also rule out I/O waits, connection-pool limits and CPU throttling.

</details>

<details>
<summary><b>112. Level-triggered vs edge-triggered epoll?</b> &nbsp;<code>IC5</code></summary>

Level-triggered (default) reports an fd as long as it is ready (data remains), so a partial read is fine — the next epoll_wait reports it again. Edge-triggered (EPOLLET) reports only transitions (new data arrived), so the application must read or write until EAGAIN, otherwise it may never be notified again and the connection stalls. ET reduces repeated wake-ups for busy fds but is easier to get wrong.

</details>

<details>
<summary><b>113. Why can't epoll make disk reads non-blocking, and how does io_uring fix it?</b> &nbsp;<code>IC6</code></summary>

Regular files are always reported as ready by poll/epoll, so read() on a file whose data is not in the page cache still blocks the thread on disk I/O. Event loops work around this with thread pools (libuv, nginx aio threads). io_uring is completion-based: the app submits read/write operations for files and sockets into a shared submission ring, the kernel performs them asynchronously, and results appear in a completion ring, batching many ops per syscall (or none with SQPOLL). Caveats: newer, a frequent source of CVEs, and sometimes disabled via kernel.io_uring_disabled or seccomp.

</details>

## Filesystems

<details>
<summary><b>114. What are extents and why are they better than block pointers?</b> &nbsp;<code>IC5</code></summary>

An extent describes a run of contiguous blocks ("logical blocks L..L+n map to physical P..P+n"). ext4 stores up to 4 extents in the inode and more in an extent tree; one extent covers up to 128 MiB with 4 KiB blocks. Compared with one pointer per block (ext2/3 indirect blocks), extents need far less metadata for large files, make allocation and lookups faster, and encourage contiguous layout. `filefrag -v` shows them.

</details>

<details>
<summary><b>115. How do LVM snapshots work and what can go wrong?</b> &nbsp;<code>IC5</code></summary>

Classic snapshots are copy-on-write: when an origin block is written for the first time after the snapshot, the old block is copied to the snapshot's COW area first, so the snapshot sees the old data. Problems: write amplification on the origin (about 3 I/Os per first write), and if the COW area fills to 100% the snapshot is invalidated. Thin snapshots share a pool and are cheaper, but a full thin pool blocks writes to every volume in it. Freeze the filesystem briefly (fsfreeze) for a consistent point, and remove snapshots promptly.

</details>

<details>
<summary><b>116. How does LUKS let you change a disk's passphrase without re-encrypting it?</b> &nbsp;<code>IC5</code></summary>

The data is encrypted with a random master key. The header stores that master key several times in keyslots, each encrypted by a key derived from a passphrase, keyfile or token via a slow KDF (argon2id in LUKS2). Changing or adding a passphrase rewrites one keyslot; the master key and data stay the same. Corollaries: back up the header (lose it and data is gone), and a leaked master key compromises the disk regardless of passphrase changes — that requires re-encryption.

</details>

<details>
<summary><b>117. Explain the hard vs soft NFS mount trade-off and the symptoms of each failing.</b> &nbsp;<code>IC6</code></summary>

hard: on server or network loss the client retries forever; processes block in D state, unkillable, load average climbs, and anything touching the mount (df, ls, shell prompts) hangs — but no data is silently lost, and everything resumes when the server returns. soft: after timeo×retrans the client returns EIO; applications often mishandle that, leading to truncated or corrupt files. Use hard for data you care about, tune timeo/retrans, keep NFS paths out of critical boot and monitoring paths, and use umount -f/-l to detach in emergencies.

</details>

## Firewall

<details>
<summary><b>118. Write the minimum safe nftables input chain for a web server.</b> &nbsp;<code>IC4</code></summary>

`type filter hook input priority filter; policy drop;` then: ct state established,related accept; ct state invalid drop; iif lo accept; essential ICMP/ICMPv6 (echo, unreachable, time-exceeded, packet-too-big, neighbor discovery); tcp dport 22 from admin networks with ct state new and a rate limit; tcp dport {80,443} accept; a rate-limited log + counter at the end. Use table inet so it covers IPv4 and IPv6, test with nft -c and a timed auto-revert so you can't lock yourself out.

</details>

<details>
<summary><b>119. Explain how conntrack makes NAT work for reply packets.</b> &nbsp;<code>IC5</code></summary>

On the first packet of a flow, conntrack records the original tuple, the NAT rules run once, and conntrack stores the translated reply tuple. Every later packet in either direction is matched against those tuples and translated the same way without consulting NAT rules again. That is why replies are "automatically" un-NATed, why changing NAT rules doesn't affect existing flows, and why NAT gateways depend on conntrack table capacity (nf_conntrack_max) and timeouts.

</details>

<details>
<summary><b>120. Traffic is being dropped somewhere by a large ruleset. How do you find the rule?</b> &nbsp;<code>IC5</code></summary>

Check per-rule counters (nft list ruleset / iptables -L -n -v) before and after a test; add a log rule with a prefix; best of all, enable tracing: add a high-priority prerouting rule with meta nftrace set 1 matching the flow and run nft monitor trace (iptables: TRACE target in the raw table), which prints every chain and rule the packet hits and the final verdict. Also check conntrack (ct state invalid drops), rp_filter and the forward chain policy.

</details>

## Virtual networking

<details>
<summary><b>121. What is a veth pair and how is it used for containers?</b> &nbsp;<code>IC4</code></summary>

A veth pair is two virtual Ethernet interfaces connected back to back: whatever enters one comes out of the other. Container runtimes create a pair, move one end into the container's network namespace as eth0, and attach the other end to a host bridge (docker0, cni0) or route to it directly. The host end shows as vethXXXX@ifN in ip link.

</details>

<details>
<summary><b>122. Your VLAN interface is up with an IP but can't reach anything. What do you check?</b> &nbsp;<code>IC5</code></summary>

That the switch port is a trunk allowing that VLAN ID (most common cause); that the VLAN ID matches on both sides; tags on the wire with tcpdump -e -i eth1 vlan 100; ARP replies (ip neigh); MTU (the 4-byte tag with jumbo frames); that the parent interface is up; that the 8021q module is loaded; and any firewall or rp_filter on the VLAN interface.

</details>

<details>
<summary><b>123. Compare bonding modes active-backup and 802.3ad.</b> &nbsp;<code>IC5</code></summary>

active-backup uses one link at a time and fails over on link loss; it needs no switch configuration, so it's the safest default. 802.3ad (LACP) negotiates an aggregate with the switch and hashes flows across members (xmit_hash_policy layer2, layer3+4…), giving more total bandwidth and failover, but needs matching switch config (port-channel or MLAG) and still limits a single flow to one link. Check /proc/net/bonding/bond0 for active slave, MII status and LACP aggregator IDs.

</details>

## Time

<details>
<summary><b>124. Why should timeouts use CLOCK_MONOTONIC instead of wall-clock time?</b> &nbsp;<code>IC4</code></summary>

CLOCK_REALTIME can jump forwards or backwards when NTP steps the clock, an admin sets it, or (non-smeared) leap seconds occur. A timeout computed from wall time then fires far too early or never. CLOCK_MONOTONIC only moves forward at a steady rate (slewed, never stepped), so durations measured with it are correct.

</details>

<details>
<summary><b>125. How does NTP compute offset, and what limits its accuracy?</b> &nbsp;<code>IC5</code></summary>

With four timestamps (client send t1, server receive t2, server send t3, client receive t4): offset = ((t2 − t1) + (t3 − t4)) / 2 and delay = (t4 − t1) − (t3 − t2). The formula assumes symmetric network paths; asymmetry becomes error of up to half the round trip. Queuing jitter, oscillator drift between polls and the upstream server's error also add up. Use multiple close, low-delay sources and monitor RMS offset and root dispersion.

</details>

<details>
<summary><b>126. What happened in the 2012 leap second incident, and how do fleets handle leap seconds now?</b> &nbsp;<code>IC6</code></summary>

When the kernel inserted the leap second, a bug left high-resolution timers in a bad state; applications using futex waits with timeouts (Java, MySQL, Hadoop) woke up constantly and burned 100% CPU across many companies until clocks were reset or hosts rebooted. Today most large fleets smear the leap second (spread it over ~24 hours by slightly slowing clocks) so no second repeats, and never mix smeared and non-smeared sources. Leap seconds are scheduled to be abolished by 2035, but the leap flag must still be handled.

</details>

## GPU/AI infra

<details>
<summary><b>127. What does the "CUDA Version" in nvidia-smi mean?</b> &nbsp;<code>IC4</code></summary>

It is the highest CUDA runtime version the installed driver supports, not the CUDA toolkit installed on the system or in a container. A container built against a newer CUDA than the driver supports fails to initialise (unless forward-compatibility libraries are used). Upgrading the driver raises it.

</details>

<details>
<summary><b>128. How do you read nvidia-smi topo -m and why does it matter?</b> &nbsp;<code>IC5</code></summary>

It shows how each GPU and NIC pair is connected: NV# (NVLink), PIX (one PCIe bridge), PXB (several bridges), PHB (via the CPU host bridge), NODE (between host bridges in one NUMA node), SYS (across sockets). It also shows each GPU's CPU and NUMA affinity. GPU↔NIC pairs should be PIX/PXB for GPUDirect RDMA; host processes should be pinned to the GPU's NUMA node. Crossing SYS cuts bandwidth and adds latency, slowing data loading and collectives.

</details>

<details>
<summary><b>129. A GPU node shows Xid 79 in dmesg. What does it mean and what do you do?</b> &nbsp;<code>IC5</code></summary>

Xid 79 means the GPU has fallen off the PCIe bus: the driver can no longer reach it, usually due to PCIe link, power or thermal hardware problems. Drain the node from the scheduler, collect logs (nvidia-bug-report.sh, dmesg, BMC/IPMI SEL for power or thermal events), check lspci for the device and its link status, try a full power cycle, and escalate to hardware repair if it recurs. Jobs on that node must be restarted elsewhere.

</details>

<details>
<summary><b>130. Why does RDMA need unlimited memlock, and what breaks without it?</b> &nbsp;<code>IC6</code></summary>

RDMA NICs access memory directly, so buffers must be registered: pinned in RAM (not swappable or movable) with their physical addresses given to the NIC. Pinned memory counts against RLIMIT_MEMLOCK. With the default small limit, ibv_reg_mr fails with ENOMEM, and NCCL or MPI either errors out or silently falls back to TCP sockets, making training much slower. Set LimitMEMLOCK=infinity for services, ulimit -l unlimited in job launchers, and the container runtime's memlock ulimit.

</details>

<details>
<summary><b>131. Training on a RoCE cluster has throughput collapses under load but no errors. What do you suspect?</b> &nbsp;<code>IC6</code></summary>

RoCEv2 needs a lossless or congestion-controlled Ethernet fabric. Without correctly configured PFC (priority flow control) and ECN/DCQCN on NICs and every switch, packet drops trigger go-back-N retransmissions in the RDMA transport and throughput collapses; misconfigured PFC can also cause pause storms and head-of-line blocking. Check NIC counters (out-of-sequence, retransmits, CNP/ECN marks), switch PFC/ECN counters, consistent DSCP/priority mapping, and MTU end to end.

</details>

---

[← Previous](26-gpu-ai-infrastructure.md) · [Index](README.md) · [Next →](28-study-plan-and-cheat-sheet.md)
