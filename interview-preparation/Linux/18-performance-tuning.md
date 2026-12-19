# 18 · Tuning: limits and sysctls

[← Previous](17-security.md) · [Index](README.md) · [Next →](19-interview-scenarios.md)

## Start from zero: what "tuning" actually changes

The kernel has thousands of adjustable settings (**tunables** or **sysctls**): queue lengths, buffer sizes, timeouts, memory thresholds. Each one is exposed as a file under `/proc/sys/`, and the dotted name maps to the path: `net.core.somaxconn` is `/proc/sys/net/core/somaxconn`. Reading the file shows the current value; writing it changes the running kernel immediately, until the next reboot. Files in `/etc/sysctl.d/` are re-applied at every boot.

Separately, each process has **resource limits** (*rlimits*): maximum open files, processes, locked memory, core-file size. Each limit has a **soft** value (what is enforced now; the process may raise it) and a **hard** value (the ceiling; only root can raise it). Children inherit their parent's limits, which is why where you set them (shell, PAM, systemd unit, container runtime) matters so much.

Defaults are conservative because they must work on a Raspberry Pi and a 2 TB server alike. Tuning means adapting them to your workload — but only after measurement shows a specific limit is being hit.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## File descriptor limits — three levels

1. **System-wide**: `fs.file-max` / `fs.nr_open` (per-process ceiling). Usage: `cat /proc/sys/fs/file-nr`.
2. **Per process**: soft and hard `RLIMIT_NOFILE`. Shell: `ulimit -n` (soft), `ulimit -Hn` (hard). Login sessions: `/etc/security/limits.conf` via PAM. Services: `LimitNOFILE=` in the unit (limits.conf does **not** apply to systemd services). Containers: runtime's `--ulimit`.
3. **Verify what's actually applied**: `cat /proc/PID/limits` — the only source of truth.

Every socket is an fd, so a busy proxy with 50k connections needs a limit well above 50k. Symptom: `EMFILE: Too many open files` in logs; accept() failing.

## sysctls worth knowing (and why)

| Setting | Default-ish | When to change |
|---|---|---|
| `net.core.somaxconn` | 4096 (older: 128) | Accept-queue ceiling for busy listeners; app's backlog must be raised too |
| `net.ipv4.tcp_max_syn_backlog` | varies | Half-open connection queue under bursts |
| `net.ipv4.ip_local_port_range` | 32768 60999 | Many outbound connections → widen (e.g. 10240 65535) |
| `net.ipv4.tcp_tw_reuse` | 2 (loopback only) | 1 lets outbound connections reuse TIME_WAIT sockets safely |
| `net.core.rmem_max`/`wmem_max`, `tcp_rmem`/`tcp_wmem` | small | High bandwidth × latency links need bigger buffers |
| `net.netfilter.nf_conntrack_max` | RAM-based | NAT gateways, K8s nodes |
| `vm.swappiness` | 60 | Lower (1–10) on DB/latency servers to prefer dropping cache over swapping anon memory |
| `vm.dirty_ratio`/`dirty_background_ratio` | 20 / 10 % | Large RAM → huge dirty bursts and write stalls; use `dirty_bytes` limits |
| `vm.max_map_count` | 65530 | Elasticsearch/OpenSearch need 262144 |
| `kernel.pid_max` | 4194304 on 64-bit (often) | Thread-heavy hosts |

**Apply safely**

```bash
$ sysctl net.core.somaxconn                       # read
$ sudo sysctl -w net.core.somaxconn=8192          # runtime only, lost on reboot
$ echo 'net.core.somaxconn=8192' | sudo tee /etc/sysctl.d/90-web.conf
$ sudo sysctl --system                            # load all files
```

Senior framing: change one thing at a time, measure before/after, roll out with config management (Ansible, Chef, Puppet, image bake) to a canary first, and document why. Never cargo-cult a tuning list from a blog.

## Transparent Huge Pages and other knobs

THP (`/sys/kernel/mm/transparent_hugepage/enabled`) reduces TLB misses but its background compaction can cause latency spikes; Redis, MongoDB and many DBs recommend `madvise` or `never`. CPU frequency governor (`cpupower frequency-info`) set to `performance` for latency-sensitive hosts.

---

[← Previous](17-security.md) · [Index](README.md) · [Next →](19-interview-scenarios.md)
