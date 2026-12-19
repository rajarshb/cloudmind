# 1 · What Linux actually is

[← Previous](README.md) · [Index](README.md) · [Next →](02-the-shell.md)

**Linux is a kernel**: the one program that runs with full control of the hardware. Everything else you think of as "Linux" — the shell, `ls`, systemd, package managers — is user-space software, mostly from the GNU project and others. A **distribution** (Ubuntu, Debian, RHEL, Rocky, Amazon Linux, Fedora, Alpine) bundles the kernel with those tools, a package manager and defaults.

| Family | Examples | Package tool | Where you meet it |
|---|---|---|---|
| Debian | Debian, Ubuntu | `apt`, `dpkg` (.deb) | Cloud VMs, developer laptops, many K8s nodes |
| Red Hat | RHEL, Rocky, Alma, Fedora, Amazon Linux | `dnf`/`yum`, `rpm` (.rpm) | Enterprises, banks, AWS |
| Minimal | Alpine | `apk` | Small container images (uses musl libc, not glibc) |

## Kernel space vs user space

The CPU has privilege levels. The kernel runs in the most privileged mode (ring 0 on x86, EL1 on ARM) and can execute any instruction and touch any memory. Your programs run in user mode (ring 3) and *cannot* talk to the disk, network card or another process's memory. To do anything useful they make a **system call** (syscall): a controlled jump into the kernel. That boundary is why one buggy program can't crash the machine, and why "time spent in kernel" (`sy` in top) is a separate number from "time in your code" (`us`).

**Try it**

```bash
$ uname -a                 # kernel name, version, arch
$ cat /etc/os-release      # which distro and version
$ uptime                   # how long it's been up + load average
$ nproc ; free -h ; df -h  # CPUs, memory, disk: the first look at any box
```

**Output of uname -a**

```text
Linux ①web-01 ②6.8.0-49-generic ③#49-Ubuntu SMP PREEMPT_DYNAMIC Mon Nov 4 02:06:24 UTC 2024 ④x86_64 x86_64 x86_64 GNU/Linux
```

**What each numbered field means:**

- **①** **Hostname.** Make sure you're on the box you think you are before you run anything destructive. Senior engineers check this habitually.
- **②** **Kernel release** `major.minor.patch-build-flavor`. 6.8 tells you which features exist (cgroup v2, io_uring, EEVDF scheduler arrived in 6.6). Kernel bugs and CVEs are matched against this string.
- **③** **Build info.** `SMP` = multi-processor support; `PREEMPT_DYNAMIC` = preemption model selectable at boot (affects latency).
- **④** **Architecture.** `x86_64` (Intel/AMD) or `aarch64` (ARM, e.g. AWS Graviton, NVIDIA Grace). Binaries must match it.

## Everything is a file

Linux exposes almost everything through the filesystem API (open, read, write, close): regular files, directories, devices (`/dev/sda`), kernel state (`/proc`, `/sys`), pipes and sockets. That's why the same tools (`cat`, `grep`) can read a log, a CPU counter (`/proc/stat`) or a process's open files (`/proc/PID/fd`). Each open thing a process holds is tracked by a small integer called a **file descriptor** (fd): 0 = stdin, 1 = stdout, 2 = stderr, then 3, 4, 5… for whatever else it opens.

> [!IMPORTANT]
> **Interview check — chapter 1**
>
> **Q: What's the difference between Linux and a Linux distribution?** Linux is the kernel: process scheduling, memory, filesystems, networking, drivers. A distribution packages that kernel with an init system, libc, shell, core utilities, a package manager and release/support policy. Ubuntu and RHEL can run the same kernel version but differ in tooling, defaults and support lifecycles.
>
> **Q: Why have user mode and kernel mode?** Isolation and safety. User code can't execute privileged instructions or touch other processes' memory, so a faulty process can be killed without harming the system. Crossing into the kernel only through syscalls gives one audited, permission-checked entry point. Cost: each syscall is a mode switch, so syscall-heavy workloads show high `sy` time.

---

[← Previous](README.md) · [Index](README.md) · [Next →](02-the-shell.md)
