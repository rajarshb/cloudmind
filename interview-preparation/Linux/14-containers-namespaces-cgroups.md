# 14 · Containers are just Linux processes

[← Previous](13-kernel-internals.md) · [Index](README.md) · [Next →](15-troubleshooting-methodology.md)

## Start from zero: what problem containers solve

Before containers, deploying an application meant installing it directly on a server, alongside everything else. App A needed Python 3.8 and app B needed 3.12; one service's memory leak took down its neighbours; "it worked on my laptop" broke on the server because of a different library version. The usual fix was one **virtual machine** per app — strong isolation, but each VM boots its own kernel and uses gigabytes of RAM.

A **container** is a lighter answer: an ordinary Linux process that the kernel has wrapped in three restrictions:

- **Its own view of the system (namespaces).** It sees only its own processes, its own network interfaces and ports, its own hostname, its own filesystem tree. It's like giving the process glasses that only show its own room.
- **A resource budget (cgroups).** At most 2 CPUs, 4 GiB of memory, 500 processes. Exceed the memory budget and only this container's process is killed.
- **Its own files (an image).** The application with exactly the libraries it needs, packaged as layers of a filesystem, so the same image runs identically on a laptop and in production.

Because there is no second kernel, a container starts in milliseconds and adds almost no overhead. The trade-off: all containers share the host's kernel, so isolation is weaker than a VM's. Everything Docker and Kubernetes do at the node level is built from the kernel features in this chapter.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

A container is not a VM. It's an ordinary process with three kernel features applied: **namespaces** (what it can see), **cgroups** (how much it can use) and a separate **root filesystem** (usually an overlayfs of image layers), plus security restrictions (capabilities, seccomp, LSM). There's one shared kernel — which is why a kernel exploit can escape a container, and why `uname -r` inside shows the host kernel.

<p align="center"><img src="assets/15-containers-vs-vms.svg" alt="Container vs VM" width="760"></p>

| Namespace | Isolates | Effect inside |
|---|---|---|
| pid | Process IDs | App sees itself as PID 1 |
| net | Interfaces, routes, iptables, ports | Own eth0 (a veth pair to a host bridge), own localhost |
| mnt | Mount table | Own root filesystem |
| uts | Hostname | Own hostname |
| ipc | Shared memory, semaphores | Separate IPC |
| user | UID/GID mapping | Root inside = unprivileged user outside (rootless containers) |
| cgroup | cgroup view | Sees own cgroup as root |
| time | Boot/monotonic clocks | Rarely used |

**Build a "container" by hand**

```bash
$ sudo unshare --pid --fork --mount-proc --uts --net bash
# hostname box ; ps aux      # you are PID 1; only your processes visible
# ip addr                    # only a DOWN loopback: new network namespace
# From another terminal on the host:
$ lsns                       # list namespaces
$ sudo nsenter -t <PID> -n ss -ltn   # run host's ss INSIDE a container's net namespace (debug distroless images!)
```

## cgroups v2

Control groups put processes in a hierarchy (under `/sys/fs/cgroup`) and apply limits and accounting per group. systemd creates one per service (`system.slice/api.service`); Kubernetes one per pod and container.

| File | Meaning |
|---|---|
| `cpu.max` | `quota period`, e.g. `150000 100000` = 1.5 CPUs; `max` = unlimited |
| `cpu.weight` | Relative share under contention (1–10000, default 100). K8s requests map here |
| `cpu.stat` | usage_usec, nr_throttled, throttled_usec |
| `memory.max` / `memory.high` | Hard limit (OOM kill) / soft throttle-and-reclaim limit |
| `memory.current`, `memory.stat` | Usage now; breakdown (anon, file, …) |
| `memory.events` | Counts of high, max, oom, oom_kill |
| `io.max`, `pids.max` | I/O bandwidth/IOPS limits; max process count (fork-bomb protection) |

**Inspect a service or pod's cgroup**

```bash
$ systemd-cgls ; systemd-cgtop                  # tree / top by cgroup
$ CG=/sys/fs/cgroup/system.slice/api.service
$ cat $CG/memory.current $CG/memory.max $CG/memory.events
$ cat $CG/cpu.max $CG/cpu.stat
```

> [!TIP]
> **Memory in containers:** `memory.current` includes page cache. Kubernetes evicts/kills based on **working set** = usage − inactive file cache. A container doing heavy file I/O can look "near limit" without being in danger, because cache is reclaimed before OOM.

### Deep dive: what a container runtime actually does

```mermaid
flowchart TD
    K["kubelet / docker CLI"] --> CR["containerd (CRI)"]
    CR --> SH["containerd-shim"]
    SH --> RC["runc (OCI runtime)"]
    RC --> NS["clone() with CLONE_NEWPID, NEWNS, NEWNET, NEWUTS, NEWIPC, NEWUSER"]
    RC --> CG["create cgroup /sys/fs/cgroup/kubepods/.../{id}<br/>write cpu.max, memory.max, pids.max"]
    RC --> FS["mount overlayfs (image layers + upper dir),<br/>pivot_root into it, mount /proc /sys /dev"]
    RC --> SEC["drop capabilities, apply seccomp filter,<br/>AppArmor/SELinux label, no_new_privs"]
    RC --> NET["CNI plugin: veth pair, IP, routes, iptables/eBPF"]
    NS --> EX["execve(entrypoint) -> your app is PID 1 in its namespace"]
    CG --> EX
    FS --> EX
    SEC --> EX
    NET --> EX
```

```mermaid
flowchart TD
    R["/sys/fs/cgroup (root)"] --> S1["system.slice"]
    R --> S2["user.slice"]
    R --> KP["kubepods.slice"]
    S1 --> A1["sshd.service"]
    S1 --> A2["api.service<br/>memory.max=2G, cpu.max=150000 100000"]
    KP --> B1["burstable / besteffort / guaranteed pods"]
    B1 --> P1["pod-abc<br/>cpu.weight from requests"]
    P1 --> C1["container app<br/>memory.max from limits"]
    P1 --> C2["container sidecar"]
```

> [!IMPORTANT]
> **Interview check — chapter 14**
>
> **Q: How does a container get network access?** The runtime creates a net namespace and a **veth pair**: one end becomes the container's eth0, the other attaches to a host bridge (docker0, cni0) or is routed by a CNI plugin. Outbound traffic is SNAT/MASQUERADEd to the host IP by iptables; published ports use DNAT rules. In Kubernetes, the CNI (Calico, Cilium, AWS VPC CNI) decides whether pod IPs are routable natively or overlaid (VXLAN).
>
> **Q: Inside a container, `free` shows the host's memory. Why?** `/proc/meminfo` isn't namespaced; tools read host values. The real limit is the cgroup's `memory.max`. Older JVMs sized heaps from host RAM and got OOM-killed; modern ones are container-aware. LXCFS can fake per-container /proc views.

---

[← Previous](13-kernel-internals.md) · [Index](README.md) · [Next →](15-troubleshooting-methodology.md)
