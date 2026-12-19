# 21 · Deep dive: concurrency internals

[← Previous](20-memory-internals.md) · [Index](README.md) · [Next →](22-filesystem-internals.md)

## Start from zero: concurrency, races and locks

**Concurrency** means several tasks are in progress at the same time (taking turns or overlapping); **parallelism** means they literally execute at the same instant on different cores. Servers use both: many threads, many cores.

The danger is **shared data**. Consider two threads each running `counter = counter + 1` on the same variable. That line is really three steps: read the value, add one, write it back. If both threads read 41 before either writes, both write 42 — one increment is lost. That is a **race condition**, and it produces bugs that appear only under load and vanish when you add logging.

A **lock** (mutex) prevents this: a thread must acquire the lock before touching the shared data and release it afterwards, so only one thread is ever inside the "critical section". Locks bring their own problems:

- **Contention**: threads spend time waiting for the lock instead of working, so adding threads stops helping.
- **Deadlock**: thread 1 holds lock A and waits for B, thread 2 holds B and waits for A — both wait forever.
- **Priority inversion**: a low-priority thread holds a lock a high-priority thread needs.

The other half of server concurrency is **waiting for I/O**: a server with 10,000 connections can't afford 10,000 threads each blocked on one socket. Event-driven designs (one thread watching many sockets, via epoll) and asynchronous I/O (io_uring) solve that. This chapter shows how Linux implements threads, locks and event notification underneath.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## Threads are tasks

Linux has no separate "thread" object. `pthread_create()` calls `clone()` with flags that make the new task *share* things with its creator: `CLONE_VM` (same address space), `CLONE_FILES` (same fd table), `CLONE_FS`, `CLONE_SIGHAND`, and `CLONE_THREAD` (same thread group). Every thread is a full kernel task with its own TID, scheduled independently; the "PID" you see is the **thread group ID** (TGID), equal to the first thread's TID. This is the 1:1 model (NPTL). Go goroutines and Java virtual threads are M:N: many user-level threads multiplexed by a runtime onto a few kernel tasks.

**ps -L -o pid,tid,nlwp,psr,stat,pcpu,comm -p $(pgrep -o java) \| head -5**

```text
  PID ①  TID ②NLWP ③PSR ④STAT %CPU COMMAND
 2231  2231   87   3 Ssl   0.0 java
 2231  2240   87  12 Sl   14.2 GC Thread#0
 2231  2302   87   5 Rl   96.1 http-nio-8080-e
 2231  2310   87  40 Sl    0.0 C2 CompilerThre
```

**What each numbered field means:**

- **①** **PID** = TGID, the same for every thread of the process. `kill` to this number signals the whole process.
- **②** **TID**: the kernel task ID of each thread. `/proc/2231/task/2302/` holds its own stat, stack, sched info. JVM thread dumps show it in hex as `nid=0x8fe` (`printf '%x' 2302`).
- **③** **NLWP**: number of threads ("light-weight processes"). Thread count creeping up over days = a thread leak; it ends at `pids.max`, `kernel.threads-max` or the user's `ulimit -u` ("Resource temporarily unavailable" on fork/pthread_create).
- **④** **PSR**: the CPU the thread last ran on. Threads of one process bouncing across sockets hurt cache and NUMA locality.

## Futexes: how locks really work

A **futex** ("fast userspace mutex") is a 32-bit integer in shared memory plus a kernel wait queue keyed by its address. The trick: the kernel is involved *only when there's contention*.

<p align="center"><img src="assets/18-futex-fast-and-slow-path.svg" alt="Futex fast path and slow path" width="760"></p>

*Figure: Uncontended locking never enters the kernel. Contention turns into FUTEX_WAIT / FUTEX_WAKE syscalls and context switches, which is what you see in strace, perf and pidstat -w.*

**sudo strace -f -T -e trace=futex -p 2231 (excerpt)**

```text
[pid  2302] futex(①0x7f3a2c0012a8, FUTEX_WAIT_PRIVATE, ②2, NULL) = 0 ③<0.842311>
[pid  2299] futex(0x7f3a2c0012a8, FUTEX_WAKE_PRIVATE, 1) = ④1 <0.000014>
[pid  2310] futex(0x7f3a2c0045c0, FUTEX_WAIT_BITSET_PRIVATE|FUTEX_CLOCK_REALTIME, 0, {tv_sec=1797684800, tv_nsec=0}, FUTEX_BITSET_MATCH_ANY) = -1 ⑤ETIMEDOUT (Connection timed out) <1.000102>
```

**What each numbered field means:**

- **①** **Address of the lock word.** Many threads waiting on the same address = one hot lock.
- **②** **Expected value.** glibc mutexes use 0 = unlocked, 1 = locked, 2 = locked with waiters. The kernel only sleeps if the word still equals this value (prevents a lost wake-up race).
- **③** **Time blocked**: 842 ms waiting for the lock. That's the contention cost the request paid.
- **④** **Threads woken** by the unlock (1).
- **⑤** **Timed wait expiring**: usually a condition variable with a timeout (idle worker pool polling). Normal, not a problem.

Better production tools than strace for lock contention: `perf lock contention -a -b` (BPF-based, recent perf), bcc's `offcputime` (where threads block), language profilers (async-profiler lock mode for JVM, Go's mutex profile). Symptoms: high `cswch/s` in `pidstat -w`, CPU not saturated, throughput flat as you add threads. Related: **priority inversion** (a low-priority thread holds a lock a high-priority one needs; PI futexes boost the holder) and **lock convoys**.

## epoll: one thread, many connections

<p align="center"><img src="assets/19-epoll-vs-io-uring.svg" alt="epoll and io_uring" width="760"></p>

*Figure: epoll tells you when an fd is ready; you still do the I/O. io_uring takes the I/O itself through two shared-memory rings and tells you when it is done.*

> **Animation:** Dashed lines flow from the epoll ready list to epoll_wait, and around the io_uring submission and completion rings. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

- **Level-triggered** (default): `epoll_wait` keeps reporting an fd while data remains. **Edge-triggered** (`EPOLLET`): reports only on new arrivals, so you must read until `EAGAIN` or you'll stall forever.
- **Thundering herd**: many worker processes waiting on one listening socket all wake for one connection. Fixes: `EPOLLEXCLUSIVE`, or `SO_REUSEPORT` giving each worker its own listen queue (nginx `reuseport`).
- **Regular files** are always "readable" to epoll, so a slow disk read still blocks the event loop. That's why nginx has `aio threads`, libuv (Node.js) has a thread pool, and why io_uring matters.

**io_uring** (5.1+) shares a submission ring and a completion ring between app and kernel. The app queues many operations, makes one `io_uring_enter()` (or none with kernel-side polling, SQPOLL), and reaps results. It handles files and sockets uniformly, supports registered buffers and fds to skip per-op setup, and gives large gains for high-IOPS storage. Caveat: it has been a large source of kernel CVEs, so some environments restrict it — newer kernels have `kernel.io_uring_disabled` (0 on, 1 restricted to a group, 2 off), and some container runtimes' default seccomp profiles block its syscalls. Check before assuming an app can use it.

**Observe event loops**

```bash
$ sudo strace -f -e trace=epoll_wait,epoll_ctl -p $(pgrep -o nginx) 2>&1 | head
$ sudo ls -l /proc/PID/fd | grep -c 'anon_inode:\[eventpoll\]'   # epoll instances
$ sudo cat /proc/PID/fdinfo/FD                                  # for an epoll fd: one 'tfd:' line per watched fd
$ sysctl kernel.io_uring_disabled 2>/dev/null
```

> [!IMPORTANT]
> **Interview check — chapter 21**
>
> **Q: How does Linux implement threads?** As tasks created with `clone()` flags that share the address space, fd table, filesystem info and signal handlers, grouped by `CLONE_THREAD` under a TGID. The scheduler sees each thread as an independent task. `getpid()` returns the TGID, `gettid()` the task ID.
>
> **Q: Why are uncontended mutexes so cheap on Linux?** Futexes: lock and unlock are single atomic instructions on a user-space integer. Only when the CAS fails does the thread call `futex(FUTEX_WAIT)` to sleep, and the unlocker calls `FUTEX_WAKE` only if the word says there are waiters. Cost: ~20 ns uncontended vs microseconds plus a context switch when contended.
>
> **Q: epoll vs io_uring?** epoll is readiness-based: it says which sockets can be read or written without blocking; the app then performs the syscalls and still blocks on regular-file I/O. io_uring is completion-based: the kernel performs batched asynchronous operations on files and sockets via shared rings, cutting syscalls and copies. epoll is mature and universally available; io_uring is faster for heavy I/O but newer and sometimes disabled for security.

---

[← Previous](20-memory-internals.md) · [Index](README.md) · [Next →](22-filesystem-internals.md)
