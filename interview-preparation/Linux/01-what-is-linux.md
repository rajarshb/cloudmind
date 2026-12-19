# 1 · What Linux actually is

[← Previous](README.md) · [Index](README.md) · [Next →](02-the-shell.md)

## Start from zero: what an operating system is, and why you need one

A computer is a handful of physical parts: a **CPU** that executes instructions, **RAM** that holds data while the power is on, **storage** (disk or SSD) that keeps data when the power is off, and **devices** such as network cards. None of these parts knows anything about "files", "users", "programs" or "web servers". They only understand electrical signals, numbered memory addresses and numbered disk sectors.

Now imagine running 200 programs on that hardware at the same time — a web server, a database, a log shipper, your SSH session. Somebody has to answer questions like:

- Which program gets to use the CPU right now, and for how long?
- Which part of RAM belongs to which program, so one program can't read another's passwords?
- Where on the disk does "/var/log/app.log" actually live?
- When a network packet arrives, which program is it for?
- Is this user even allowed to delete that file?

That "somebody" is the **operating system**. Its core part, the **kernel**, is the one program that runs with full control of the hardware and acts as referee, translator and security guard for every other program. Three jobs sum it up:

| Job | What it means | Where you'll meet it in this guide |
|---|---|---|
| **Abstraction** | Turns hardware into easy concepts: sectors become files, network signals become sockets, CPU time becomes "processes" | Filesystems (ch 3, 11), networking (ch 12) |
| **Sharing** | Splits limited hardware fairly among many programs and users | Scheduling (ch 10), memory (ch 9), cgroups (ch 14) |
| **Protection** | Stops programs and users from harming each other or the system | Permissions (ch 4), user/kernel mode (below), security (ch 17) |

**An analogy:** think of the hardware as a hotel building, programs as guests, and the kernel as hotel management. Guests never wire their own electricity or walk into the kitchen; they call the front desk ("please read this file", "send this message"). The front desk checks they are allowed, does the work, and returns the result. In Linux, "calling the front desk" is a **system call**.

**Why Linux in particular?** It is free and open source, runs on everything from phones to supercomputers, and is the default operating system of cloud servers, containers and Kubernetes nodes. Practically every SRE or platform job is a Linux job, which is why every infrastructure interview has a Linux round.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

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
