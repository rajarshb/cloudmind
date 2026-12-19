[← Back to index](../README.md)

# 1.2 Linux namespaces (what a process can SEE)

## Understanding namespaces (plain English)

**In plain English:** A *namespace* is a Linux feature that gives a process **its own private view** of one kind of resource. Programs in different namespaces literally cannot see each other's stuff.

> **Analogy: virtual-reality headset.** Imagine each container wears a VR headset showing a pretend world in which it is the only program, has its own hostname, its own network card, and its own file system. The real world (the host) still exists behind the headset, but the container does not see it.

**The problem it solves:** If two programs both want to listen on port 80, or both want a file at `/etc/config`, they would clash on one shared machine. With namespaces, each gets its own isolated "port 80" and its own `/etc/config`.

**Each namespace type, in simple words:**
| Namespace | What is private | Example of the effect |
|---|---|---|
| **PID** | The list of process IDs | Inside, your app is PID 1 and `ps` shows only a few processes; outside, the same app has a big PID like 4010 |
| **Network (net)** | Network cards, IP addresses, routes, firewall rules, ports | The container has its own `eth0` with its own IP. **This is the foundation of Pod networking** |
| **Mount (mnt)** | The file system tree | The container sees its own `/`, built from the image |
| **UTS** | Hostname | `hostname` inside = Pod name |
| **IPC** | Shared memory and message queues | Containers in the same Pod can share memory |
| **User** | Mapping of user IDs | "root" inside can be a harmless normal user outside |
| **Cgroup / Time** | View of resource groups / clocks | Less commonly discussed |

**Key fact for Kubernetes:** Containers in the **same Pod share one network namespace** (so they share one IP address and can talk over `localhost`), but each has its own PID and mount namespace.

**Watch out:** "PID 1" is special. The kernel does not apply default signal handling to PID 1. If your app is PID 1 and does not handle `SIGTERM`, `docker stop` / Kubernetes will wait until the timeout and then kill it brutally. Also PID 1 must "reap" (clean up) dead child processes, or zombies pile up.

**Try it (any Linux machine):** run the commands below. After `unshare`, run `ps aux` and `ip a`: you will see almost nothing; you have just created two namespaces by hand.


| Namespace | Isolates | K8s relevance |
|---|---|---|
| `pid` | Process IDs. Container's first process is PID 1 | `shareProcessNamespace`, zombie reaping, PID 1 signal handling |
| `net` | Interfaces, routing tables, iptables, ports, sockets | **Each Pod has one net namespace** shared by its containers |
| `mnt` | Mount points / filesystem view | Each container has own rootfs |
| `uts` | Hostname | Pod hostname = pod name |
| `ipc` | SysV IPC, POSIX queues | Shared in a Pod (containers in same Pod can use shared memory) |
| `user` | UID/GID mapping | `hostUsers: false` in Pod spec (user namespaces for pods; GA/beta in recent versions **[verify]**) |
| `cgroup` | View of the cgroup tree | Hides host cgroup paths |
| `time` | Boot/monotonic clocks | Rarely used |

Try it yourself (Linux host, root):
```bash
# New PID + mount + UTS + net namespaces; remount /proc so ps works
sudo unshare --pid --fork --mount-proc --uts --net bash
hostname container-demo
ps aux            # only bash and ps visible, bash is PID 1
ip a              # only 'lo' (DOWN). No network! Fresh net namespace.
exit

# List namespaces of a running process
ls -l /proc/<PID>/ns/
# Enter another process's namespaces
sudo nsenter -t <PID> -n ip addr        # net ns only
sudo nsenter -t <PID> -a bash           # all namespaces
```

```
HOST                                       
 ┌────────────────────────────────────────────────────────────────┐
 │ init (PID 1)                                                   │
 │  ├─ containerd (PID 812)                                       │
 │  │   └─ containerd-shim (PID 4001)                             │
 │  │        └─ app process  ← host PID 4010                      │
 │  │                          container sees itself as PID 1     │
 │  └─ ...                                                        │
 └────────────────────────────────────────────────────────────────┘
  Same process, two PIDs: 4010 (host's view), 1 (container's pid ns view)
```

---

[← Previous: 1.1 What problem do containers solve?](../01_foundations/01_what_problem_do_containers_solve.md) | [Index](../README.md) | [Next: 1.3 cgroups (what a process can USE) →](../01_foundations/03_cgroups_what_a_process_can_use.md)
