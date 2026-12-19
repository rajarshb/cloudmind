# 13 · Kernel internals that come up at IC5–IC6

[← Previous](12-networking.md) · [Index](README.md) · [Next →](14-containers-namespaces-cgroups.md)

## Start from zero: how a program asks the kernel for help

The CPU itself enforces the boundary between programs and the kernel. It has a privilege mode bit: in **user mode**, instructions that touch hardware or other processes' memory are forbidden and cause a fault; in **kernel mode**, everything is allowed. Programs run in user mode. To do anything beyond pure computation, they must enter the kernel through a single, controlled door: the **system call**.

1. The program (usually via a libc function like `read()`) puts a **syscall number** in a CPU register (on x86_64, `rax`; read is 0, write is 1, openat is 257) and the arguments in other registers.
2. It executes the special `syscall` instruction. The CPU switches to kernel mode and jumps to one fixed kernel entry point — the program can't choose where it lands.
3. The kernel looks up the number in its system call table, checks permissions and arguments, and does the work (possibly sleeping the thread while waiting for a disk or network).
4. It puts the result (or a negative error code) in a register and returns to user mode. libc turns errors into `-1` and sets `errno`.

**Interrupts** are the opposite direction: hardware tapping the CPU on the shoulder. When a network card receives a packet or a disk finishes a read, it raises an interrupt; the CPU pauses what it was doing, runs a short kernel handler, then resumes. A timer interrupt fires hundreds of times per second on every CPU; that's how the scheduler regains control from a program that never makes a system call. **Kernel threads** — processes in `[brackets]` in `ps`, like `[kworker/3:1]`, `[ksoftirqd/0]`, `[kswapd0]` — are the kernel's own workers for deferred jobs such as flushing data, reclaiming memory and processing packets.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## System calls up close

A libc function like `read()` puts the syscall number and arguments in registers and executes the `syscall` instruction. The CPU switches to kernel mode, jumps to the kernel's entry point, which dispatches to `ksys_read` → VFS → filesystem/page cache, then returns to user mode with a result or a negative errno (libc turns it into −1 and sets `errno`: ENOENT, EACCES, EAGAIN, EINTR…). Some calls avoid the switch entirely via the **vDSO** (e.g. `clock_gettime`).

**strace -f -tt -T -e trace=openat,read,connect curl -s example.com**

```text
①10:41:02.110123 openat(AT_FDCWD, "/etc/resolv.conf", O_RDONLY|O_CLOEXEC) = ②3 <0.000021>
10:41:02.110300 read(3, "nameserver 127.0.0.53\n", 4096) = 22 <0.000009>
10:41:02.152000 connect(5, {sa_family=AF_INET, sin_port=htons(80), sin_addr=inet_addr("93.184.215.14")}, 16) = ③-1 EINPROGRESS (Operation now in progress) <0.000045>
10:41:02.160000 openat(AT_FDCWD, "/etc/missing.conf", O_RDONLY) = -1 ④ENOENT (No such file or directory) ⑤<0.000012>
```

**What each numbered field means:**

- **①** Timestamp (`-tt`). Gaps between lines show where wall time went.
- **②** Return value: the new fd number 3.
- **③** Non-blocking connect started; completion comes later via poll/epoll.
- **④** **errno**: failing file opens are the #1 thing strace reveals ("which config file is it actually reading?").
- **⑤** Time spent inside this syscall (`-T`).

`strace -c -p PID` gives a summary table of syscall counts and time — great for "why is this process using so much sys CPU". Warning: classic strace uses ptrace and can slow the target dramatically; in production prefer eBPF tools (`perf trace`, bcc/bpftrace).

## Interrupts and softirqs

Hardware (a NIC receiving a packet, a disk finishing a request) raises an **interrupt**; the CPU runs a tiny handler (top half) and defers bulk work to **softirqs** (bottom half, e.g. NET_RX) which can run in `ksoftirqd/N` threads under load. High `si` in top or a busy `ksoftirqd` = heavy packet processing. Modern NICs have multiple queues, each with its own IRQ; spreading them across CPUs (RSS, `irqbalance`, `/proc/irq/N/smp_affinity`) avoids one hot core. See them with `cat /proc/interrupts` and `cat /proc/softirqs`.

## NUMA

On multi-socket servers, each CPU socket has its own local memory; accessing the other socket's memory is slower. `numactl --hardware` shows nodes and distances; `numastat` shows misses. Databases and GPU/AI workloads pin processes and memory to one node (`numactl --cpunodebind=0 --membind=0`) for predictable latency.

## /proc and /sys tour

| File | Shows |
|---|---|
| `/proc/loadavg` | 1/5/15 load, running/total tasks, last PID |
| `/proc/stat` | Cumulative CPU time per state (what top computes deltas from), ctxt, processes forked |
| `/proc/meminfo`, `/proc/vmstat` | Memory details, reclaim/fault counters |
| `/proc/sys/…` | Tunables (the files `sysctl` reads and writes) |
| `/proc/net/…`, `/proc/net/snmp` | Network tables and protocol counters |
| `/proc/sys/fs/file-nr` | Allocated fds / max system-wide |
| `/sys/fs/cgroup/` | cgroup v2 hierarchy |
| `/sys/block/DEV/queue/` | Scheduler, read-ahead, rotational flag |
| `/sys/class/net/eth0/statistics/` | rx/tx bytes, errors, drops |

## Kernel modules and panics

`lsmod`, `modinfo nvme`, `modprobe br_netfilter` load drivers at runtime. A **kernel panic** halts the machine (unrecoverable); an **oops** is a recoverable kernel error that kills the offending task. Capture crash dumps with **kdump** (reserves memory for a second kernel that saves `/var/crash/vmcore`). `kernel.panic=10` auto-reboots 10 s after a panic; the **hung task detector** logs "task blocked for more than 120 seconds" for long D-states — great evidence for storage problems.

### Deep dive: a packet's path from wire to application

```mermaid
flowchart TD
    W["Frame on the wire"] --> NIC["NIC: DMA into RX ring buffer<br/>(drops: ethtool -S rx_missed / no_buffer)"]
    NIC --> IRQ["Hard IRQ (one per queue) -> schedule NAPI"]
    IRQ --> SIRQ["NET_RX softirq / ksoftirqd<br/>poll ring, build sk_buff, GRO"]
    SIRQ --> RPS["RPS/RFS steering to another CPU<br/>(backlog drops: /proc/net/softnet_stat)"]
    RPS --> NF1["netfilter PREROUTING<br/>raw -> conntrack -> mangle -> nat (DNAT)"]
    NF1 --> RT{"routing decision"}
    RT -->|local| NF2["INPUT hooks (filter)"]
    RT -->|forward| FW["FORWARD -> POSTROUTING -> egress"]
    NF2 --> TCP["TCP: checksum, seq/ack, reassembly,<br/>socket receive queue (RcvbufErrors if full)"]
    TCP --> WAKE["wake waiter (epoll)"]
    WAKE --> APP["app read()/recv(): copy to user space"]
```

---

[← Previous](12-networking.md) · [Index](README.md) · [Next →](14-containers-namespaces-cgroups.md)
