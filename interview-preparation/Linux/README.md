# Linux for SRE / Platform Engineering interviews — zero to IC6

One guide, read in order. Every chapter starts from nothing, shows the mechanism in a picture, gives you commands to run, takes their output apart field by field, then ends with the questions interviewers actually ask and how a strong candidate answers them.

`26 chapters` `90+ annotated commands` `131 interview questions with answers` `25 SVG diagrams (18 animated)` `22+ Mermaid flowcharts`

<p align="center"><img src="assets/01-linux-system-layers.svg" alt="Layers of a Linux system" width="760"></p>

*Figure: A program never touches hardware directly. It asks the kernel through a system call; the kernel drives the hardware and returns the result. The red dot is one request making that round trip.*

> **Animation:** A red dot travels from a user-space program down through the syscall interface into the kernel, reaches the hardware, and returns: one system call round trip. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Formats in this folder

| File | What it is | Best for |
|---|---|---|
| `README.md` + `01`–`28` chapter files | The full guide in Markdown with animated SVG diagrams and Mermaid flowcharts, rendered directly by GitHub | Reading and studying on GitHub |
| [`Linux-for-SRE-interviews.pdf`](Linux-for-SRE-interviews.pdf) | 117-page A4 PDF with bookmarks and clickable contents; animations shown as still images and step-throughs as numbered lists | Offline / tablet / printing |
| [`linux-sre-guide.html`](linux-sre-guide.html) | The interactive single-page version: step-through flows with Previous / Next / Play, searchable question bank with progress tracking, copy buttons | Download and open locally in a browser |
| `assets/` | The 25 SVG diagrams (18 animated) used by the chapters | Reuse in notes or slides |

### How the visuals work on GitHub

- **Animated diagrams** are SVG files with built-in animation (SMIL `animateMotion` for moving dots, CSS keyframes for flowing dashed lines and pulsing queues). GitHub renders SVGs as images, and browsers play their animations inline. Each figure has a short "Animation" note saying what the motion shows.
- **Step-through flows** (boot, fork/exec, DNS, SSH, the 60-second checklist, `ls -l`, the page-table walk, a connection through NAT and conntrack) that use buttons in the HTML version are drawn here as **Mermaid** sequence diagrams or flowcharts — GitHub renders `mermaid` code blocks natively — followed by every step written out in full.
- **Deep-dive diagrams** were added for the Markdown edition: path resolution, the permission decision, the kernel task state machine, memory reclaim, CPU-quota throttling (Gantt), the buffered write path, the full TCP state machine, SYN/accept queues, the packet receive path, the container runtime and cgroup tree, a troubleshooting decision tree and the security layers.
- **"Start from zero" sections** open every chapter: what the thing is, why it exists and how it works step by step, with analogies and worked examples, before any commands.
- **Annotated command output** uses circled numbers ①②③ placed inside the output; the list under each block explains that field and how to judge it.
- **Interview answers** are collapsible `<details>` blocks: answer out loud first, then expand.

## How to use this guide

1. **Get a machine.** Install Ubuntu 24.04 in a VM (VirtualBox/UTM), use WSL2 on Windows, or run `docker run -it --rm ubuntu:24.04 bash`. On a Mac, `multipass launch` gives you a real Ubuntu VM in one command. Run *every* command you see. Reading output is a skill you only get by looking at a lot of it.
2. **Read chapters 1–8 in order.** They are the foundation. Chapters 9–15 are what separates IC4 from IC6. Chapter 19 is the interview itself. Chapters 20–26 are deep dives (memory, concurrency, filesystems, firewalls, virtual networking, time, GPU hosts) for IC5/IC6 and AI-infrastructure roles.
3. **Each annotated output** has red numbers ① placed inside the output. The list below it says what that field is and how to judge it.
4. **Answer out loud.** In the Q&A bank, read the question, answer it to yourself, then open the answer. Interviewers grade the *path* of your reasoning, not just the conclusion.

## What each level is expected to show

### IC4 · SRE / Platform engineer

Fluent with the shell and core tools. Can explain permissions, processes, signals, systemd, basic networking (ip, ss, dig, curl), disk usage. Debugs a single host methodically. Writes safe bash.

### IC5 · Senior SRE

Knows the mechanisms underneath: page cache, load average meaning, TCP states, inode exhaustion, OOM killer, cgroups, namespaces. Uses vmstat, iostat, sar, strace, lsof, tcpdump to prove a hypothesis. Explains trade-offs.

### IC6 · Staff / Principal

Reasons from kernel internals to fleet behaviour: scheduler latency, memory reclaim and PSI, TCP tuning at scale, conntrack exhaustion, eBPF tracing, noisy neighbours, kernel upgrades across thousands of hosts, designing guardrails so the incident never recurs.

> [!TIP]
> **About "top 50 companies".** Google, Meta, Amazon, Microsoft, Apple, NVIDIA, Netflix, LinkedIn, Uber, Stripe, Databricks, Snowflake, Cloudflare, Salesforce, Oracle, Airbnb, Atlassian, Datadog and peers draw from the same pool of Linux topics. Questions in this guide are grouped by topic and level rather than credited to one company, because the same question (for example "what happens when you run `ls`" or "the disk is full but `du` disagrees") shows up across nearly all of them. Google-style SRE loops lean harder on internals and troubleshooting; Amazon and Meta add operational scenarios; infra-heavy firms (Cloudflare, Netflix, NVIDIA) push into networking and performance.

## Contents

| # | Chapter | What you will learn |
|---|---|---|
| 1 | [1 · What Linux actually is](01-what-is-linux.md) | Kernel vs distribution, user space vs kernel space, syscalls, "everything is a file", reading `uname -a`. |
| 2 | [2 · The shell: talking to Linux](02-the-shell.md) | Command anatomy, PATH lookup, help/man sections, stdin/stdout/stderr, redirection, pipes, exit codes, quoting and expansion order. |
| 3 | [3 · The filesystem: where everything lives](03-filesystem-and-inodes.md) | FHS directory map, inodes vs dentries vs data blocks, hard vs soft links, `ls -l` and `stat` field by field, path resolution deep dive. |
| 4 | [4 · Permissions: who can do what](04-permissions.md) | rwx on files vs directories, octal modes, setuid/setgid/sticky, umask as a bit mask, ACLs, chattr, the kernel permission decision flow. |
| 5 | [5 · Text tools: the SRE's daily kit](05-text-processing-tools.md) | grep, awk, sed, sort/uniq, cut, xargs, find — with live log-analysis one-liners interviewers ask for. |
| 6 | [6 · Users, groups and sudo](06-users-groups-sudo.md) | /etc/passwd and /etc/shadow fields, useradd/usermod, sudoers rules, real vs effective UID. |
| 7 | [7 · Processes: programs that are running](07-processes-and-signals.md) | fork/exec/wait, copy-on-write, process states, zombies and orphans, `ps` and `top` column by column, signals, /proc/PID, nice. |
| 8 | [8 · Boot process, systemd and logs](08-boot-systemd-logs.md) | UEFI → GRUB → kernel → initramfs → systemd, unit files, `systemctl status` decoded, journalctl, boot failure debugging. |
| 9 | [9 · Memory: what "used" really means](09-memory.md) | Virtual memory, page tables/TLB, page faults, `free` decoded, /proc/meminfo, overcommit, OOM killer, vmstat, PSI, reclaim deep dive. |
| 10 | [10 · CPU, scheduling and load average](10-cpu-scheduling-load.md) | What load average really counts, mpstat/pidstat, CFS/EEVDF scheduler, context switches, cgroup CPU throttling. |
| 11 | [11 · Storage: disks, filesystems and I/O](11-storage-and-io.md) | Storage stack, lsblk, LVM, fstab, df vs du, deleted-open files, `iostat -x` decoded, fsync, journaling, RAID, write path deep dive. |
| 12 | [12 · Networking: the biggest interview area](12-networking.md) | ip addr/route, DNS resolution, dig decoded, TCP states, `ss` queues, refused vs timeout, curl timing, tcpdump, netfilter, conntrack. |
| 13 | [13 · Kernel internals that come up at IC5–IC6](13-kernel-internals.md) | Syscalls and strace, interrupts/softirqs, NUMA, /proc and /sys tour, modules, panics, kdump, packet receive path. |
| 14 | [14 · Containers are just Linux processes](14-containers-namespaces-cgroups.md) | Containers vs VMs, every namespace, cgroups v2 files, building a container with unshare, nsenter, runtime internals. |
| 15 | [15 · Troubleshooting like a senior SRE](15-troubleshooting-methodology.md) | USE method, 60-second checklist, sar history, lsof, perf and flame graphs, eBPF/bcc tools, decision tree. |
| 16 | [16 · Bash scripting for SREs](16-bash-scripting.md) | Production bash template (set -Eeuo pipefail, traps, flock, retries), syntax cheat table, cron and timers. |
| 17 | [17 · Security essentials](17-security.md) | SSH handshake and hardening, capabilities, SELinux/AppArmor, seccomp, auditd, patching. |
| 18 | [18 · Tuning: limits and sysctls](18-performance-tuning.md) | File-descriptor limits at three levels, the sysctls that matter and why, THP, safe tuning practice. |
| 19 | [19 · Interview scenarios, solved end to end](19-interview-scenarios.md) | Solved scenarios: `ls`, `curl`, slow website, disk full, can't SSH, 100% CPU/hung process, exit 137, intermittent timeouts. |
| 20 | [20 · Deep dive: memory internals](20-memory-internals.md) | Multi-level page tables and the TLB, reading /proc/PID/maps, mmap vs read, shared memory, huge pages (THP vs hugetlb), NUMA and automatic NUMA balancing. |
| 21 | [21 · Deep dive: concurrency internals](21-concurrency-internals.md) | Threads as kernel tasks (clone flags, TGID/TID), futexes and lock contention, epoll (level vs edge, thundering herd) vs io_uring. |
| 22 | [22 · Deep dive: filesystem and block internals](22-filesystem-internals.md) | ext4 block groups and extents (dumpe2fs, filefrag), XFS allocation groups (xfs_info), mdadm RAID, LVM COW snapshots, LUKS keyslots, NFS failure modes. |
| 23 | [23 · Deep dive: writing firewall rules, NAT and conntrack](23-firewall-nat-conntrack.md) | An nftables ruleset built step by step with safe rollout, iptables equivalent, NAT gateway and port forward, conntrack decoded, nft monitor trace. |
| 24 | [24 · Hands-on: bridges, veth, network namespaces, VLANs and bonding](24-virtual-networking-lab.md) | Hands-on labs: network namespaces + veth + bridge + NAT (how Docker works), VLAN sub-interfaces, bonding modes and /proc/net/bonding, netem fault injection. |
| 25 | [25 · Deep dive: time, clocks and synchronization](25-time-sync.md) | Kernel clocks, NTP offset maths, chronyc tracking/sources decoded, what clock skew breaks, leap seconds and smearing, PTP. |
| 26 | [26 · Deep dive: GPU and AI-infrastructure hosts](26-gpu-ai-infrastructure.md) | nvidia-smi decoded, Xid errors, topo -m (NVLink/PIX/SYS), PCIe link training, pinned memory and memlock, RDMA (InfiniBand vs RoCE), ibstat, NCCL checks. |
| 27 | [Interview question bank](27-interview-question-bank.md) | 131 questions with model answers, collapsible, grouped by topic and tagged IC4/IC5/IC6. |
| 28 | [30-day study plan](28-study-plan-and-cheat-sheet.md) | 30-day plan with hands-on labs, plus a one-page cheat sheet of commands and numbers. |

## Suggested path

```mermaid
flowchart LR
    A["Ch 1-8<br/>Foundations"] --> B["Ch 9-14<br/>Internals: memory, CPU,<br/>storage, network, kernel, containers"]
    B --> C["Ch 15-18<br/>Method, scripting,<br/>security, tuning"]
    C --> D["Ch 19<br/>Scenarios"]
    D --> DD["Ch 20-26<br/>Deep dives: memory, concurrency,<br/>filesystems, firewall, virtual net,<br/>time, GPU hosts"]
    DD --> E["Ch 27<br/>Question bank"]
    E --> F["Mock interviews<br/>on a VM you break on purpose"]
```

Install the tools used throughout: `sudo apt install sysstat iotop lsof strace tcpdump dnsutils bpfcc-tools linux-tools-$(uname -r)` (Ubuntu) or the matching `dnf` packages on RHEL-family systems. Commands were written for Ubuntu 22.04/24.04 and RHEL 9 with kernel 5.15–6.x.
