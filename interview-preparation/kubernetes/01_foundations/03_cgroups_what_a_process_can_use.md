[← Back to index](../README.md)

# 1.3 cgroups (what a process can USE)

<p align="center">
  <img src="../assets/cpu_throttling.svg" alt="CPU throttling timeline: 50 ms quota per 100 ms period freezes requests" width="900">
</p>
<p align="center"><sub><b>Animated:</b> CPU limits and throttling: why p99 latency spikes while 'CPU looks fine'</sub></p>


## Understanding cgroups (plain English)

**In plain English:** *cgroups* (control groups) let Linux **measure and limit** how much CPU, memory, disk I/O, and number of processes a group of processes may use.

> **Analogy: utility meters with limits in an apartment building.** Each apartment (container) has its own electricity and water meter, and the landlord can set a cap: "at most 2 kW and 200 litres per day." Namespaces decide what you can *see*; cgroups decide what you can *use*.

**The problem it solves ("noisy neighbours"):** Without limits, one buggy container eating all memory could crash every other container on the machine.

**CPU and memory behave very differently. This is asked in almost every interview.**

| | CPU | Memory |
|---|---|---|
| Can you "slow down" the process when it wants too much? | **Yes** (just give it less time). So CPU is called **compressible** | **No** (you cannot "take back" bytes it already holds). So memory is **incompressible** |
| What happens when the limit is exceeded? | The process is **throttled** (paused until the next time slice). It slows down but lives | The kernel's **OOM killer** kills the process (exit code **137**, reason `OOMKilled`) |

**A worked CPU-throttling example.** Linux divides time into 100 ms periods. A limit of `500m` (half a CPU) means the container may run **50 ms of CPU time per 100 ms period**. Suppose your app uses 4 threads in parallel: it can burn all 50 ms in about 12 ms of real time, then be **frozen for the remaining 88 ms**. Average CPU usage looks low (50%), but every request that lands during the freeze waits. That is why *CPU limits can cause mysterious latency spikes even when "CPU usage looks fine."*

**Requests vs limits (preview of §5.4):**
- A CPU/memory **request** is a *guarantee/reservation*: used by the scheduler to decide where the Pod fits, and under contention it determines your fair share.
- A **limit** is a *ceiling* enforced by the cgroup.

**cgroup v1 vs v2:** v2 is the modern, simpler, unified design and is the default on current Linux distributions. You rarely need the difference except when reading file paths.


Control groups limit, account, and isolate resource usage: CPU, memory, I/O, PIDs, devices.

- **cgroup v1**: one hierarchy per controller (messy). **cgroup v2**: single unified hierarchy (`/sys/fs/cgroup`), now the default on modern distros. Kubernetes supports v2 (GA since 1.25); v1 support is in maintenance mode/being deprecated **[verify for your version]**.

```
/sys/fs/cgroup/                             (cgroup v2)
 └─ kubepods.slice/
     ├─ kubepods-burstable.slice/
     │   └─ kubepods-burstable-pod<UID>.slice/
     │       └─ cri-containerd-<container-id>.scope
     │            ├─ cpu.max         "50000 100000"  → 0.5 CPU
     │            ├─ cpu.weight      (from requests)
     │            ├─ memory.max      (from limits)
     │            ├─ memory.current
     │            └─ pids.max
     ├─ kubepods-besteffort.slice/
     └─ pod<UID>.slice/   (Guaranteed pods sit directly under kubepods.slice)
```

## CPU: requests vs limits (critical, asked in EVERY interview)

**Reading the paragraph below in simple terms:** "request" = the share of CPU I am guaranteed relative to others when the machine is busy; "limit" = the hard maximum. Many large companies set CPU **requests** but leave CPU **limits** unset, to avoid the throttling described above, and keep **memory limits** because running out of memory is dangerous for the whole node. Both approaches are defensible; know the trade-off.

- **Request** → `cpu.weight` (v2) / `cpu.shares` (v1): **relative share under contention**. Also what the **scheduler** uses to place the pod.
- **Limit** → `cpu.max` (CFS **bandwidth quota**): max CPU time per period (default 100 ms). If container uses its quota before the period ends, it is **throttled** (frozen) until the next period. CPU is *compressible*: no kill, just slowness.
  - Example: limit `500m` → quota 50 ms per 100 ms period. A multi-threaded app on 8 cores can burn 50 ms of quota in ~6 ms and then sit throttled for 94 ms → **latency spikes (p99)** even with "low average CPU". Metric: `container_cpu_cfs_throttled_periods_total / container_cpu_cfs_periods_total`.
  - Many large orgs run **CPU requests without CPU limits** (to avoid throttling) while keeping memory limits. This is a legitimate, widely-debated practice; know both sides.

## Memory: requests vs limits
- **Request** → scheduling + eviction ranking. **Limit** → `memory.max`. Memory is *incompressible*: exceeding the limit triggers the kernel **OOM killer** → container killed, exit code **137** (128 + SIGKILL 9), reason `OOMKilled`.
- Node-level memory pressure → kubelet **evicts** pods (by QoS and usage over request) *before* the kernel OOM killer if it can.

## Observing cgroups
```bash
cat /sys/fs/cgroup/<path>/cpu.max          # "max 100000" means unlimited
cat /sys/fs/cgroup/<path>/cpu.stat         # nr_throttled, throttled_usec
cat /sys/fs/cgroup/<path>/memory.events    # oom, oom_kill counters
systemd-cgls                               # tree view
```

---

[← Previous: 1.2 Linux namespaces (what a process can SEE)](../01_foundations/02_linux_namespaces_what_a_process_can_see.md) | [Index](../README.md) | [Next: 1.4 Union / overlay filesystems & images →](../01_foundations/04_union_overlay_filesystems_and_images.md)
