# 19 · Interview scenarios, solved end to end

[← Previous](18-performance-tuning.md) · [Index](README.md) · [Next →](20-memory-internals.md)

## Start from zero: how to answer an open-ended interview question

Scenario questions ("the site is slow", "the disk is full") have no single right answer. Interviewers grade **how you think**. A structure that works for every one of them:

1. **Clarify.** What exactly is the symptom, for whom, since when, and what changed? ("Is it all users or one region? Any deploy in the last hour?")
2. **Assess impact and stabilise.** Check the dashboards; if users are suffering, say how you would mitigate first (roll back, drain the host, fail over) before deep debugging.
3. **Form hypotheses and test the cheapest first.** Say what you would run, what output you expect for each hypothesis, and what you'd conclude. ("If vmstat shows high *b* and *wa*, I'd suspect I/O and move to iostat.")
4. **Narrow down to the root cause.** From host-level resources to the process, to the function or query or packet.
5. **Fix and prevent.** The permanent fix, plus monitoring, alerting, capacity or design changes so it can't recur silently, and a blameless postmortem.

Think aloud the whole time, state your assumptions, and when you don't know a command's exact flags, say what you're trying to learn from it — that's worth more than silent recall.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

These are the open-ended "debug this" rounds. Each answer shows the structure graders look for: clarify, check impact, gather data from broad to narrow, mitigate, root-cause, prevent.

## A. "What happens when you type `ls -l` and press Enter?"

#### Step-by-step: what happens when you type ls -l

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
flowchart TD
    A["Keypresses"] --> B["Terminal emulator -> pty -> bash readline"]
    B --> C["Parse: alias ls='ls --color=auto',<br/>expand vars/globs, hash lookup in $PATH"]
    C --> D["fork(): child is a CoW copy of bash"]
    D --> E["execve(/usr/bin/ls): kernel checks x permission,<br/>maps ELF, ld-linux.so, libc (from page cache)"]
    E --> F["openat('.') + getdents64()<br/>VFS -> dentry cache -> filesystem"]
    F --> G["statx() per entry (inode cache)<br/>NSS lookup of uid/gid names"]
    G --> H["write(1, ...) to the pty<br/>terminal renders text"]
    H --> I["exit_group(0) -> zombie"]
    I --> J["bash wait4() reaps it, sets $?=0,<br/>prints the next prompt"]
```

1. **Terminal → shell** — Each keypress goes through the terminal emulator → pseudo-terminal (pty) → bash, which uses readline for editing. Enter sends the line.
2. **Parse and expand** — bash tokenizes, checks for aliases (on many systems `ls` is an alias for `ls --color=auto`), expands variables and globs, and searches $PATH for `ls` (with a hash table cache).
3. **fork + exec** — bash forks a child, the child execve()s /usr/bin/ls. The kernel checks execute permission, reads the ELF header, maps segments, loads ld-linux.so which maps libc.so (from page cache, so it's fast) and resolves symbols.
4. **ls does its work** — openat(".") → getdents64() returns directory entries (names + inode numbers) through the VFS from the dentry/inode cache or disk. For -l it calls statx() per entry (inode metadata), and looks up uid/gid names through NSS (/etc/passwd, /etc/group or SSSD).
5. **Output** — ls formats lines and write()s to fd 1, the pty; the terminal renders them.
6. **Exit and reap** — ls exits with status 0, becomes a zombie briefly; bash's wait() reaps it, sets $?, prints a new prompt. Mention permissions checks, caching (dentry/inode/page cache), and the syscall boundary — that's what lifts the answer to senior level.

## B. "What happens when you curl https://example.com?" (from the Linux host's view)

1. **Name resolution**: curl calls `getaddrinfo()` → glibc reads `/etc/nsswitch.conf` → `/etc/hosts` → DNS via `/etc/resolv.conf` (UDP 53, TCP fallback for large replies) → recursive resolution if not cached (see chapter 12).
2. **Socket**: `socket(AF_INET, SOCK_STREAM)` gets an fd. `connect()`: kernel picks an ephemeral source port, looks up the route (`ip route get`), resolves the next-hop MAC via ARP, conntrack/iptables OUTPUT and POSTROUTING rules apply.
3. **TCP handshake** SYN / SYN-ACK / ACK — one RTT.
4. **TLS handshake** (TLS 1.3: one RTT): ClientHello with SNI, server certificate chain verified against `/etc/ssl/certs` CA store, key exchange, session keys.
5. **HTTP request** over the encrypted stream; packets go through the qdisc, NIC driver, NIC DMA; responses arrive as interrupts → softirq → TCP reassembly → socket receive buffer → curl's `read()`.
6. **Close**: FIN exchange; curl (active closer) holds TIME_WAIT.

Bonus depth for IC6: page cache isn't involved, but the socket buffers are; Nagle/delayed-ACK interplay; TCP slow start means the first RTTs carry little data (why connection reuse matters); kernel TLS offload exists.

## C. "The website is slow." (the classic open question)

1. **Clarify**: slow for everyone or some users/regions? Since when? Any deploys, config changes, traffic spike? Which metric (p50 vs p99)? This alone narrows half the space.
2. **Check impact** on dashboards: error rate, latency, traffic, saturation (the four golden signals). Is it one host or all?
3. **If one host**: run the 60-second checklist. Example find: `vmstat` shows r=30 on 8 CPUs, `mpstat` high `us`, `pidstat` shows java at 780%. → `perf top`/flame graph or a JVM thread dump shows a regex in a hot loop from today's deploy.
4. **Mitigate**: take the host out of the LB, roll back the deploy, scale out.
5. **Root cause and prevent**: canary deployments with latency SLO gates, load tests in CI, alert on saturation not just errors.

## D. "Disk is 100% full on a production host."

**Walkthrough**

```bash
$ df -hT ; df -i                           # which mount? blocks or inodes?
$ sudo du -xh --max-depth=1 / | sort -rh | head      # drill down level by level
$ sudo lsof +L1                            # deleted-but-open files (if du total ≪ df used)
$ sudo journalctl --disk-usage
$ sudo find /var/log -type f -size +1G -exec ls -lh {} +
# Mitigate safely: truncate (don't rm) an active log:  sudo truncate -s 0 /var/log/app/huge.log
# or compress/move old rotated files; vacuum journal; clean package cache (apt clean / dnf clean all); docker system prune (carefully)
```

Then prevent: logrotate with size limits, journald `SystemMaxUse`, alert at 80% *and* on fill rate ("full in 4 hours"), separate `/var/log` volume so logs can't kill the root FS.

## E. "I can't SSH into a server."

Work outside-in: **Is it up?** (cloud console status, serial console). **Network path?** `ping` (ICMP may be blocked), `nc -vz host 22`: refused → sshd down or wrong port; timeout → firewall/security group/routing or host hung. **Auth?** `ssh -vvv`: publickey denied → keys/permissions; "connection closed" right after auth → user shell invalid, home missing, disk full (can't write lastlog), PAM limits, `/etc/nologin` exists. **Host resource exhaustion?** fork failures (pid limit), OOM, 100% disk. Use the serial console or out-of-band access, or a rescue/recovery boot, to inspect.

## F. "A process is using 100% CPU." / "A process is hung."

100% CPU: `top -H -p PID` to find the hot thread → convert TID to hex for JVM thread dumps (`printf %x TID`) → `perf top -p PID` or `py-spy dump` / `jstack` / `gdb -p` for the stack. Distinguish `us` (app logic) vs `sy` (syscall storm: `strace -c -p PID`).

Hung (0% CPU, not responding): check state. `S` → it's waiting on something: `strace -p PID` shows the blocking syscall (e.g. `futex` = lock, `read` on a socket = waiting on a peer → `ls -l /proc/PID/fd` + `ss -p` to identify the peer). `D` → stuck in kernel: `cat /proc/PID/stack`, dmesg for "blocked for more than 120 seconds", NFS server/disk health.

## G. "Kubernetes pod keeps restarting with exit code 137."

137 = 128 + 9 → SIGKILL. Most often the OOM killer: `kubectl describe pod` shows `Reason: OOMKilled`; node `dmesg` shows "Memory cgroup out of memory". Compare working set to the limit; check for leaks or a heap sized larger than the limit (JVM `-Xmx` must leave room for metaspace, threads, direct buffers). Other 137 causes: liveness probe failure → kubelet kills after the grace period; manual eviction. Exit 143 = SIGTERM handled with graceful exit.

## H. "Intermittent connection timeouts between services."

Intermittent = look for limits that are hit only at peaks. Check: accept queue overflows (`nstat ListenOverflows`), conntrack table full (dmesg), ephemeral port exhaustion (`ss -tan state time-wait` to that destination), retransmits (`nstat TcpRetransSegs`, `tcpretrans`), DNS timeouts (UDP drops; Kubernetes conntrack race on parallel A/AAAA queries — fixed with `single-request-reopen` or NodeLocal DNSCache), MTU black holes (big responses hang; test with `ping -M do -s 8972`), CPU throttling of the server pod, LB idle timeouts shorter than app keep-alive. Capture with tcpdump on both sides to see where packets vanish.

---

[← Previous](18-performance-tuning.md) · [Index](README.md) · [Next →](20-memory-internals.md)
