# 7 · Processes: programs that are running

[← Previous](06-users-groups-sudo.md) · [Index](README.md) · [Next →](08-boot-systemd-logs.md)

## Start from zero: from a program on disk to a running process

A **program** is a file: instructions the CPU can execute, plus some initial data. A **process** is that program *while it is running*, together with everything the kernel tracks for it. The same program file (`/usr/bin/python3`) can be running as 50 separate processes at once, each with its own memory and state.

When the kernel starts a program, it builds a private memory layout for it:

<p align="center"><img src="assets/05-process-memory-layout.svg" alt="Memory layout of a process" width="760"></p>

*Figure: Low addresses at the bottom: the program's code, then global data, then the heap growing upward. Libraries and mapped files sit in the middle; the stack grows downward from the top. Each process has its own copy of this picture (chapter 9 explains how).*

**How 200 processes share 8 CPU cores.** Each core can execute only one thread at a time. The kernel's **scheduler** gives each runnable thread a short turn (a few milliseconds), then saves its CPU registers, loads another thread's registers and lets that one run — a **context switch**. This happens thousands of times per second, so every program appears to run continuously. Threads that are waiting (for a keypress, a network packet, a disk read) don't take turns at all; they sleep until the event arrives. That's why a server with 500 processes can be 95% idle. How the scheduler decides who goes next — priorities, nice values and real-time classes — is explained in full in [chapter 10](10-cpu-scheduling-load.md).

**Every process has a parent.** Processes are created by other processes (that's fork/exec, below), so they form a family tree with PID 1 (systemd) at the top. That tree is why "who started this?" is always answerable (`ps -ef --forest`), and why parents are responsible for collecting their children's exit status.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

A **program** is a file on disk. A **process** is a running instance: its own virtual memory, open file descriptors, a PID, a parent PID (PPID), credentials, and one or more **threads** (threads share memory; in Linux each thread is a "task" with its own TID). PID 1 is the init system (systemd); it's the ancestor of everything.

## How a process is born: fork → exec → wait

#### Step-by-step: how a process is born (fork → exec → wait)

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
sequenceDiagram
    autonumber
    participant B as bash (PID 1000)
    participant K as Kernel
    participant C as child (PID 1001)
    B->>B: read line "ls -l", parse, expand, search $PATH
    B->>K: clone() / fork()
    K-->>C: new task, copy-on-write memory, same fds
    K-->>B: returns 1001
    C->>C: apply redirections (dup2), reset signals
    C->>K: execve("/usr/bin/ls", ["ls","-l"], env)
    K-->>C: old image discarded, ELF + ld-linux.so + libc mapped
    C->>K: openat / getdents64 / statx / write(1, ...)
    C->>K: exit_group(0)
    K-->>B: SIGCHLD (child is now a zombie)
    B->>K: wait4(1001)
    K-->>B: status 0, zombie reaped, $? = 0
```

1. **Shell waits for input** — bash (PID 1000) reads the line `ls -l`, parses it, expands globs and variables, and finds `/usr/bin/ls` on $PATH.
2. **fork() / clone()** — bash calls fork(). The kernel creates child PID 1001: a copy of bash with the same memory (shared copy-on-write), same open fds, same cwd. Fork returns twice: 1001 to the parent, 0 to the child.
3. **Child sets up** — The child applies redirections (e.g. dup2 for `> out.txt`), resets signal handlers, and (in containers) would join namespaces/cgroups.
4. **execve()** — The child calls execve("/usr/bin/ls", ["ls","-l"], env). The kernel throws away the bash memory image, loads the ELF binary, maps the dynamic loader (ld-linux.so) which loads libc, then jumps to main(). Same PID 1001, new program.
5. **Running** — ls makes syscalls: openat(".") , getdents64() to read directory entries, statx() on each file for the long format, write(1, …) to the terminal.
6. **exit()** — ls finishes and calls exit_group(0). The kernel frees its memory and fds but keeps a small record with the exit status: the process is now a zombie (Z).
7. **wait()** — bash was blocked in wait4(). It receives SIGCHLD, collects the status (0), and the kernel removes the zombie. `$?` is now 0 and bash prints the next prompt.

Why split it into fork and exec? Between the two, the child can rearrange itself — redirect fds (that's how `> file` works), change directory, drop privileges, join cgroups/namespaces — without the new program having to know. Fork is cheap thanks to **copy-on-write**: parent and child share the same physical pages, marked read-only; a page is copied only when one side writes to it.

## Process states

<p align="center"><img src="assets/06-process-state-machine.svg" alt="Process state diagram" width="760"></p>

*Figure: The yellow dot is one process's life: it waits in the run queue, runs, sleeps on a read, wakes, blocks on disk (D), runs again and exits into a zombie until its parent calls wait().*

> **Animation:** A yellow dot walks one process through its life: queued (runnable), running, sleeping on a read, back to runnable, blocked in D state on disk I/O, running again, then exiting into a zombie. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

| STAT | Meaning | What it tells you |
|---|---|---|
| R | Running or runnable | Wants CPU. Many R → CPU saturation |
| S | Interruptible sleep | Normal idle state (waiting on network, timer, lock) |
| D | Uninterruptible sleep | Stuck in kernel waiting on I/O. Can't be killed, not even by SIGKILL, until I/O returns. Many D → storage or NFS problem. Counts toward load average! |
| Z | Zombie | Finished; only the exit status remains for the parent. Uses no memory, just a PID slot |
| T / t | Stopped / traced | Ctrl+Z, SIGSTOP, or a debugger attached |
| I | Idle kernel thread | Ignore |

Extra STAT letters: `s` session leader, `l` multi-threaded, `+` foreground, `<` high priority, `N` low priority (niced).

### Zombies and orphans

**Zombie:** child exited, parent hasn't called `wait()`. You can't kill a zombie (it's already dead). Fix the *parent*: send it SIGCHLD, or kill/restart it — then the zombies get re-parented to PID 1 (or a subreaper) which reaps them. A few zombies are harmless; thousands can exhaust `pid_max` and block new processes. **Orphan:** parent died first; the child is adopted by PID 1 and keeps running. In containers, your app may be PID 1 and must reap children — that's why `tini` or `docker run --init` exist.

## Reading `ps`

**ps aux --sort=-%cpu \| head -4**

```text
USER  ①  PID ②%CPU ③%MEM ④   VSZ ⑤  RSS ⑥TTY ⑦ STAT ⑧START  TIME ⑨COMMAND
app      2231 187.3 12.4 8123456 2031840 ?      Ssl  Dec18 1501:12 java -Xmx2g -jar api.jar
mysql    1402  35.0 30.1 4502100 4931220 ?      Ssl  Dec01 9120:44 /usr/sbin/mysqld
root      812   0.4  0.1  289412   18200 ?      D    09:10   0:31 rsync -a /data /mnt/nfs
```

**What each numbered field means:**

- **①** **USER** effective user.
- **②** **%CPU** = CPU time ÷ elapsed time *since process start* (not the last second — use top/pidstat for current). Can exceed 100% for multi-threaded processes: 187% ≈ almost two full cores.
- **③** **%MEM** = RSS ÷ total RAM.
- **④** **VSZ** (KiB) virtual size: all address space mapped, including untouched reservations and shared libs. Usually big and mostly meaningless for pressure.
- **⑤** **RSS** (KiB) resident set: pages actually in RAM now, *including shared pages* (libraries), so summing RSS overcounts. For accurate per-process memory use **PSS** (`smem`, or `/proc/PID/smaps_rollup`).
- **⑥** **TTY** controlling terminal. `?` = daemon with none.
- **⑦** **STAT** see table above. The rsync in `D` is waiting on NFS.
- **⑧** **START** start time; **TIME** total CPU time consumed (mm:ss or hh:mm).
- **⑨** **COMMAND** with arguments. `[brackets]` = kernel thread.

**More ps you'll use**

```bash
$ ps -ef --forest                  # tree with PPID: who started whom
$ pstree -p                        # compact tree
$ ps -eo pid,ppid,stat,ni,pri,rss,etime,cmd --sort=-rss | head
$ ps -eLf | grep java | wc -l      # thread count (one line per thread)
$ ps -eo stat= | sort | uniq -c    # how many in each state (watch D and Z)
$ ps -o ppid= -p <zombie_pid>       # find the parent that isn't reaping
$ pgrep -af nginx ; pidof sshd
```

## Reading `top` line by line

**top (press 1 for per-CPU, M sort by mem, P by CPU, H threads, c full command)**

```text
top - 10:42:13 up 17 days,  3:02,  2 users,  ①load average: 6.12, 4.80, 2.31
②Tasks: 312 total,   5 running, 306 sleeping,   0 stopped,   1 zombie
③%Cpu(s): 62.1 us,  9.4 sy,  0.0 ni, 21.0 id,  6.3 wa,  0.0 hi,  0.8 si,  0.4 st
④MiB Mem :  15890.2 total,    412.6 free,  11021.4 used,   4456.2 buff/cache
⑤MiB Swap:   2048.0 total,   1650.0 free,    398.0 used.   4210.8 avail Mem

    PID USER  PR  NI    VIRT    RES    SHR S  %CPU  %MEM     TIME+ COMMAND
   2231 app   20   0 7932.3m   1.9g  21.4m S 187.0  12.4   1501:12 java
       ⑥      ⑦   ⑧                      ⑨
```

**What each numbered field means:**

- **①** **Load average** over 1, 5, 15 minutes. Rising (6.1 &gt; 4.8 &gt; 2.3) = getting worse. Compare against CPU count (`nproc`). Chapter 10 explains it properly.
- **②** **Tasks**: running = R count now; zombie should be ~0.
- **③** **CPU split** (sums to 100% of all CPUs):<br> `us` user code · `sy` kernel (syscalls, network stack, page faults) · `ni` user code of niced processes · `id` idle · `wa` iowait: idle *while* some I/O was outstanding — a hint of disk wait, not a measure of disk load · `hi`/`si` hard/soft interrupts (high si = heavy network packet processing) · `st` steal: a hypervisor gave your vCPU's time to another VM (noisy neighbour; above a few % matters).
- **④** **Memory**: low `free` is normal — Linux uses spare RAM as cache. Look at `avail Mem`.
- **⑤** **Swap used** isn't alarming by itself; swap *activity* (vmstat `si/so`) is. **avail Mem** = estimate of memory available for new work without swapping.
- **⑥** **PR** (priority as top displays it) and **NI** (nice). For normal tasks PR = 20 + nice, so 0–39, default 20; lower = bigger CPU share. Real-time tasks show negative PR or `rt`. The full 140-level scale is explained in [chapter 10](10-cpu-scheduling-load.md).
- **⑦** **VIRT / RES / SHR**: virtual, resident, shared (part of RES that's shareable, e.g. libraries).
- **⑧** **S** state.
- **⑨** **%CPU** over the last refresh interval; 100% = one full core (Irix mode; press `I` to toggle).

## Signals

A signal is an asynchronous notification sent to a process. The process can run a handler, ignore it, or take the default action — except SIGKILL and SIGSTOP, which can't be caught or ignored.

| # | Name | Default | Typical use |
|---|---|---|---|
| 1 | SIGHUP | terminate | Terminal closed; daemons use it to "reload config" (nginx -s reload) |
| 2 | SIGINT | terminate | Ctrl+C |
| 3 | SIGQUIT | core dump | Ctrl+\ ; JVM prints thread dump |
| 9 | SIGKILL | terminate | Can't be caught: no cleanup, no flush. Last resort. Also what the OOM killer sends |
| 11 | SIGSEGV | core dump | Invalid memory access (bug) |
| 13 | SIGPIPE | terminate | Wrote to a pipe/socket with no reader |
| 15 | SIGTERM | terminate | Polite "please exit". Default for `kill`, `systemctl stop`, Kubernetes pod termination |
| 17 | SIGCHLD | ignore | Child changed state; parent should wait() |
| 19/20 | SIGSTOP/SIGTSTP | stop | Pause (SIGSTOP uncatchable; TSTP = Ctrl+Z) |
| 18 | SIGCONT | continue | Resume |

Correct shutdown: `kill -TERM pid`, wait (grace period, like K8s's 30 s), then `kill -KILL pid` only if needed. `kill -0 pid` sends nothing but tests if the process exists and you may signal it.

## /proc/PID: a process's insides

**Explore any process**

```bash
$ P=$(pgrep -o nginx)
$ cat /proc/$P/status | egrep 'State|PPid|Threads|VmRSS|VmSwap|voluntary'
$ tr '\0' ' ' < /proc/$P/cmdline; echo       # exact command line
$ sudo ls -l /proc/$P/fd | head             # open files & sockets
$ sudo cat /proc/$P/limits                  # ulimits actually applied
$ sudo cat /proc/$P/environ | tr '\0' '\n'  # env at start
$ sudo cat /proc/$P/stack                   # kernel stack: WHERE a D-state proc is stuck
$ cat /proc/$P/cgroup                       # which cgroup/container
$ readlink /proc/$P/cwd /proc/$P/exe
```

`voluntary_ctxt_switches` high = it often waits (I/O, locks); `nonvoluntary_ctxt_switches` high = it keeps getting preempted (CPU contention or throttling).

## Priority: nice and renice

Quick reference here; [chapter 10](10-cpu-scheduling-load.md) explains all 140 priority levels, the weights behind nice, and real-time scheduling.

`nice -n 10 ./batch.sh` starts at lower priority; `renice -n 5 -p PID` changes it. Only root can raise priority (negative nice). For I/O priority: `ionice -c3 cmd` (idle class). Nice affects the CPU share under contention; it doesn't cap usage when the CPU is free (cgroups do that).

### Deep dive: process state machine (as the kernel sees it)

```mermaid
stateDiagram-v2
    [*] --> Runnable: fork/clone
    Runnable --> Running: scheduler picks task
    Running --> Runnable: preempted / time slice used
    Running --> Sleeping_S: wait on event (read socket, sleep, futex)
    Sleeping_S --> Runnable: event / signal
    Running --> Disk_D: block I/O, NFS, some locks
    Disk_D --> Runnable: I/O completes (signals ignored meanwhile)
    Running --> Stopped_T: SIGSTOP / SIGTSTP / ptrace
    Stopped_T --> Runnable: SIGCONT
    Running --> Zombie_Z: exit()
    Zombie_Z --> [*]: parent wait() reaps
```

Inside the kernel, every thread is a `struct task_struct`. `R` corresponds to `TASK_RUNNING` (both on-CPU and queued), `S` to `TASK_INTERRUPTIBLE`, `D` to `TASK_UNINTERRUPTIBLE`, `Z` to `EXIT_ZOMBIE`. Load average samples the count of tasks in `TASK_RUNNING` + `TASK_UNINTERRUPTIBLE`, which is why D-state inflates load.

---

[← Previous](06-users-groups-sudo.md) · [Index](README.md) · [Next →](08-boot-systemd-logs.md)
