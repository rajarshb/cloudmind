[← Back to index](../README.md)

# 1.8 Security primitives inside a container

## Understanding container security basics (plain English)

Because containers share the host's kernel, a compromised container *might* attack the host. Several kernel features reduce this risk:

- **Capabilities.** Traditionally "root" could do everything. Linux splits that power into ~40 small permissions called *capabilities* (e.g., "change network settings", "load kernel modules"). Containers get only a handful by default; a good practice is to **drop all and add back only what you need**.
- **seccomp.** A filter on *system calls* (requests to the kernel). `RuntimeDefault` blocks risky calls that normal apps never use.
- **AppArmor / SELinux.** Extra rule systems saying which files and actions a program may touch.
- **Non-root user, read-only filesystem, no privilege escalation.** Run as an ordinary user; make the container's root filesystem read-only so malware cannot write; block gaining extra rights.
- **`privileged: true`.** Disables most isolation. Treat a privileged container as **root on the host**. Avoid it unless you are running something like a CNI or storage driver that truly needs it.

> **Analogy:** a hotel guest key card. The default card opens your room and the gym. `privileged` is the master key. Capabilities/seccomp are the rules about which doors your card opens.

- **Capabilities**: root's powers are split into ~40 capabilities (`CAP_NET_ADMIN`, `CAP_SYS_ADMIN`...). Containers get a reduced default set. Best practice: `drop: ["ALL"]`, add only what's needed.
- **seccomp**: syscall filter. `RuntimeDefault` blocks ~40+ dangerous syscalls.
- **AppArmor / SELinux**: mandatory access control.
- **Read-only root filesystem**, **no privilege escalation** (`allowPrivilegeEscalation: false` sets `no_new_privs`).
- `privileged: true` ≈ almost all isolation removed (all capabilities, all devices). Treat as host root.

---

[← Previous: 1.7 Hand-build a "container" (understand there is no magic)](../01_foundations/07_hand_build_a_container_understand_there_is_no.md) | [Index](../README.md) | [Next: Check yourself (Part 1) →](../01_foundations/09_check_yourself_part_1.md)
