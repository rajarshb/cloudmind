[← Back to index](../README.md)

# 1.1 What problem do containers solve?

<p align="center">
  <img src="../assets/container_vs_vm.svg" alt="Virtual machines versus containers: stacks compared" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> Virtual machines vs containers</sub></p>


<p align="center">
  <img src="../assets/container_anatomy.svg" alt="Anatomy of a container: namespaces, cgroups, layered filesystem, capabilities around one process" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> Anatomy of a container: four tricks around one process</sub></p>


## Understanding this section (plain English)

**What is a container?** A container is just **a normal program (process) running on a Linux machine, but wrapped in rules** so that it:
1. **Thinks it is alone** on the machine (it cannot see other programs, other files, or other networks), and
2. **Cannot use more than its fair share** of CPU and memory, and
3. **Brings its own files** (libraries, tools, config) packaged with it.

It is **not** a small computer. There is no second operating system inside. That is why containers start in milliseconds and use almost no extra memory.

> **Analogy: apartments vs houses.**
> A **virtual machine** is a separate *house* for every family: its own walls, plumbing, electrical wiring (its own operating system). Strong separation, but expensive and slow to build.
> A **container** is an *apartment* in one building: every family has a private locked home, but the **plumbing and electrical systems (the kernel) are shared**. Cheaper, faster to set up, much denser. The trade-off: if there is a serious flaw in the shared plumbing, every apartment may be affected (this is why container security needs care).

**Why this matters for Kubernetes:** Kubernetes does not run "applications." It runs **containers**. Understanding that a container is "a restricted process" will make every later topic (resource limits, networking, security, why a container crashed) much easier.

**The four tricks that make a container** (you will learn each below):
| Trick | What it controls | Everyday comparison |
|---|---|---|
| Namespaces | What the process can **see** | Wearing blinkers: you only see your own room |
| cgroups | What the process can **use** | A prepaid meter: you can only use so much electricity/water |
| Image + overlay filesystem | What **files** it has | A packed suitcase with everything it needs |
| Capabilities / seccomp | What it is **allowed to do** | A visitor badge with limited access |


**Diagram: What a container really is**

```mermaid
flowchart LR
  NS["Namespaces: what it SEES<br/>pid net mnt uts ipc user cgroup time"] --> C["Container = a restricted Linux process"]
  CG["cgroups: what it can USE<br/>cpu memory io pids"] --> C
  FS["Overlay filesystem: its ROOTFS<br/>built from image layers"] --> C
  SEC["Capabilities, seccomp, AppArmor/SELinux<br/>what it can DO"] --> C
  C --> K["ONE shared host kernel"]
```


Before containers: "works on my machine". Apps depend on OS libraries, language runtimes, config. VMs solved isolation but are heavy (each runs a full guest OS kernel).

```
 VIRTUAL MACHINES                          CONTAINERS
 +-------+ +-------+ +-------+             +-------+ +-------+ +-------+
 | App A | | App B | | App C |             | App A | | App B | | App C |
 | Libs  | | Libs  | | Libs  |             | Libs  | | Libs  | | Libs  |
 | Guest | | Guest | | Guest |             +-------+ +-------+ +-------+
 |  OS   | |  OS   | |  OS   |             +---------------------------+
 +-------+ +-------+ +-------+             | Container runtime         |
 +---------------------------+             +---------------------------+
 |        Hypervisor         |             |   Host OS (ONE kernel)    |
 +---------------------------+             +---------------------------+
 |        Host hardware      |             |      Host hardware        |
 +---------------------------+             +---------------------------+
 Isolation: hardware-level (strong)        Isolation: kernel features (namespaces,
 Boot: seconds-minutes, GBs                cgroups, seccomp...). Boot: ms, MBs.
```

**KEY FACT**: A container is **not** a mini-VM. A container is **a normal Linux process (or process tree) that the kernel has been told to restrict** using:
1. **Namespaces** → what it can *see*
2. **cgroups** → what it can *use*
3. **Union/overlay filesystem** → its *root filesystem* (from an image)
4. **Capabilities, seccomp, AppArmor/SELinux** → what it can *do*

All containers on a host **share one kernel**. A kernel exploit can break out of all of them. This is why multi-tenant security needs extra layers (gVisor, Kata, separate nodes).

---

[← Previous: 0.7 Glossary (A to Z)](../00_beginner_primer/07_glossary_a_to_z.md) | [Index](../README.md) | [Next: 1.2 Linux namespaces (what a process can SEE) →](../01_foundations/02_linux_namespaces_what_a_process_can_see.md)
