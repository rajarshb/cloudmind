[← Back to index](../README.md)

# 0.2 The story: why Docker and Kubernetes exist

**Diagram: The road to Kubernetes (approximate years)**

```mermaid
timeline
    title Road to Kubernetes
    1979 : chroot arrives in Unix
    2000 : FreeBSD jails
    2002-2008 : Linux namespaces and cgroups mature
    2008 : LXC combines them
    2013 : Docker makes containers easy
    2014 : Kubernetes is open-sourced
    2015 : Kubernetes 1.0 : CNCF and OCI are founded
    2022 : dockershim removed in Kubernetes 1.24
    2023 : Gateway API reaches v1.0
```


Read this like a story. It explains the whole reason these tools exist.

**Chapter 1: "It works on my machine."**
You write a program on your laptop. It needs Python 3.12, a specific library version, and a certain config file. You copy it to a server. The server has Python 3.8, a different library version, and no config file. The program crashes. Every team has lived this pain: **the program depends on the environment around it, and environments differ.**

**Chapter 2: Virtual machines (the heavy fix).**
Someone says: "Let's ship the *entire computer*." A **virtual machine (VM)** is a pretend computer running inside a real one. It has its own operating system. This fixes the "different environment" problem, but a VM is heavy: gigabytes in size, takes minutes to boot, and wastes memory because each VM runs a full copy of an operating system.

**Chapter 3: Containers (the light fix).**
Someone realizes: "We don't need a whole pretend computer. We only need to **package the program together with everything it needs** (libraries, config, runtime), and run it as an *isolated process* on the machine's existing operating system." That package is a **container image**; when it runs, it is a **container**. It is small (megabytes), starts in a fraction of a second, and runs the same on a laptop, a test server, or the cloud. **Docker** is the tool that made this easy for everyone.

**Chapter 4: Too many containers.**
Your company now has 500 containers across 40 servers. New questions appear:
- Which server should each container run on?
- A container crashed at 3 a.m. Who restarts it?
- A server died. Who moves its containers elsewhere?
- Traffic doubled. Who starts more copies?
- You release a new version. How do you update without any downtime?
- Container A needs to talk to container B, but B's address changes every time it restarts. How does A find B?
- Where does the database's data live when its container is replaced?

Doing this by hand is impossible. You need a **manager** that watches everything and fixes things automatically. That manager is **Kubernetes** (often written **K8s**: "K", then 8 letters, then "s").

> **Analogy: a shipping port.**
> A **container** is a standard shipping box: whatever is inside, every crane and ship can handle it the same way. **Docker** is the box and the packing process. **Kubernetes** is the **port authority**: it decides which ship (server) carries which box, replaces damaged boxes, adds more boxes when demand grows, tells everyone where each box is, and keeps the schedule running even when a ship breaks down.

```mermaid
flowchart LR
  A["Laptop: works here"] --> B["Server: breaks<br/>different environment"]
  B --> C["Virtual machines<br/>works but heavy and slow"]
  C --> D["Containers<br/>light, fast, identical everywhere"]
  D --> E["Hundreds of containers<br/>who manages them?"]
  E --> F["Kubernetes<br/>automatic scheduling, healing, scaling, updates"]
```

**What Kubernetes is NOT:** it is not a cloud provider, not a container builder (Docker/BuildKit builds images), not a database, and not magic. It is a **robot manager that follows your written instructions** and keeps trying to make the real world match them.

---

[← Previous: 0.1 How every concept in this guide is explained](../00_beginner_primer/01_how_every_concept_in_this_guide_is_explained.md) | [Index](../README.md) | [Next: 0.3 Ten mental models to carry through the whole guide →](../00_beginner_primer/03_ten_mental_models_to_carry_through_the_whole.md)
