[← Back to index](../README.md)

# 0.4 Linux basics you must know

Containers and Kubernetes run on **Linux**. You do not need to be an expert, but these ideas appear everywhere.

## Processes
A **process** is a running program. Each has a **PID** (process ID, a number). PID 1 is the first process; it is special: it is the "parent of all" and gets special treatment for signals. Inside a container, *your application usually becomes PID 1*.
```bash
ps aux          # list all processes
top             # live view of CPU/memory per process (press q to quit)
kill 1234       # politely ask process 1234 to stop (sends SIGTERM)
kill -9 1234    # force-kill it instantly (SIGKILL)
```

## Signals and exit codes
A **signal** is a message the operating system sends to a process.
| Signal | Meaning | Can the program handle it? |
|---|---|---|
| `SIGTERM` (15) | "Please shut down cleanly." Kubernetes sends this first. | Yes (should do cleanup) |
| `SIGKILL` (9) | "You are being killed right now." | **No**, cannot be caught |
| `SIGINT` (2) | Ctrl+C | Yes |
When a process ends, it returns an **exit code**: `0` = success, anything else = failure. Special ones you will see constantly: **137** = killed by SIGKILL (128 + 9; often "out of memory" or "didn't stop in time"), **143** = ended by SIGTERM (128 + 15), **1** = generic error, **127** = command not found.

## Files, users, permissions
Everything is a file in one tree starting at `/` (root). Important places: `/etc` (config), `/var/log` (logs), `/tmp` (scratch), `/proc` (live kernel/process info as pretend files), `/sys` (kernel settings). The **root user** (UID 0) can do anything. Running programs as root is dangerous, so containers should run as a normal user.

## Kernel vs user space
The **kernel** is the core of the operating system: it controls hardware, memory, and networking. Normal programs ("user space") ask the kernel to do things via **system calls** (e.g., "open this file", "send this packet"). **All containers on a machine share the same kernel.** That is the key difference from VMs.

## Environment variables
Named values passed to a program when it starts (`DB_HOST=db.example.com`). The standard way to configure containers.

## Services and logs on a server
`systemd` is the program that starts/stops background services (like `kubelet`). Commands: `systemctl status kubelet`, `systemctl restart kubelet`, `journalctl -u kubelet -f` (read its logs).

## Ports and sockets (preview)
A program that wants to receive network traffic **listens** on a **port** (a number, 0-65535). Example: a web server listens on port 80. See `ss -tlnp` (what is listening).

---

[← Previous: 0.3 Ten mental models to carry through the whole guide](../00_beginner_primer/03_ten_mental_models_to_carry_through_the_whole.md) | [Index](../README.md) | [Next: 0.5 Networking basics from zero →](../00_beginner_primer/05_networking_basics_from_zero.md)
