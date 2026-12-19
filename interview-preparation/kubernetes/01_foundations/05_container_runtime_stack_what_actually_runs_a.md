[← Back to index](../README.md)

# 1.5 Container runtime stack (what actually runs a container)

## Understanding the runtime stack (plain English)

**The question:** "I type `docker run nginx`. What actually creates the container?" Answer: **a chain of programs, each doing one job.** Kubernetes uses the same chain, just without the Docker command line at the top.

> **Analogy: a restaurant.** The *customer's order* is "run this container." The *waiter* (kubelet) takes the order and tells the *kitchen manager* (containerd), who prepares ingredients (downloads the image, prepares the filesystem) and tells the *cook* (runc) to actually cook (create the isolated process). The cook finishes the dish and leaves; the dish (the container process) keeps running by itself.

| Piece | Job | Notes |
|---|---|---|
| **Docker CLI / `kubectl`** | What a human types | Docker CLI talks to the Docker engine; kubectl talks to the Kubernetes API |
| **kubelet** | Node agent that wants Pods running | Talks to the runtime over **CRI** |
| **CRI (Container Runtime Interface)** | A *standard language* (API) between kubelet and any runtime | Because it is a standard, Kubernetes can use containerd, CRI-O, etc. |
| **containerd / CRI-O** | "High-level runtime": pulls images, stores them, creates and supervises containers | Docker itself uses containerd internally |
| **shim** | A tiny supervisor process per container | Lets containerd restart without killing containers |
| **OCI** | A *standard* describing what an image and a runtime config look like | Any OCI image runs on any OCI runtime |
| **runc** (low-level runtime) | Actually calls the Linux kernel to create namespaces + cgroups and starts the process, then exits | Alternatives: crun, gVisor (extra isolation), Kata (tiny VM per container) |

**The famous "Docker removal" explained.** Early Kubernetes talked directly to Docker through a built-in adapter called *dockershim*. Docker was never designed as a Kubernetes component, so maintaining the adapter was a burden. In Kubernetes **1.24** the adapter was removed. **This did not break your images**: Docker-built images are standard OCI images and run perfectly on containerd. What changed is only that nodes no longer need the Docker *engine*. (You still use Docker on your laptop to build images.)

**Why does `crictl` exist?** On a Kubernetes node there may be no `docker` command. `crictl` is the debugging tool that talks CRI directly: `crictl ps` lists containers, `crictl logs` reads logs.


**Diagram: Runtime stack from kubelet to process**

```mermaid
flowchart TD
  KL["kubelet"] -->|"CRI gRPC"| CD["containerd or CRI-O"]
  DK["Docker CLI"] --> DD["dockerd"] --> CD
  CD -->|"OCI runtime spec"| SH["containerd-shim"]
  SH --> RC["runc / crun / gVisor runsc / Kata"]
  RC --> NSCG["creates namespaces + cgroups, then execs process"]
  NSCG --> APP["container process"]
  CD -->|"CNI ADD"| CNI["CNI plugin: pod networking"]
```


```
 kubectl / Docker CLI
        │
        ▼
 ┌─────────────────────┐
 │  kubelet (K8s node  │    talks CRI (gRPC)
 │  agent)             │──────────────────────────┐
 └─────────────────────┘                          ▼
                                       ┌───────────────────────┐
  (Docker Engine path, legacy)         │ High-level runtime    │
  dockerd ───────────► containerd ◄────│ containerd  or CRI-O  │  image pull, snapshots,
                                       └──────────┬────────────┘  sandbox + container mgmt
                                                  │ OCI runtime spec (config.json + rootfs)
                                                  ▼
                                       ┌───────────────────────┐
                                       │ containerd-shim-runc  │ one per pod/container; keeps
                                       └──────────┬────────────┘ running if containerd restarts
                                                  ▼
                                       ┌───────────────────────┐
                                       │ Low-level runtime     │  runc (default): creates
                                       │ runc / crun / gVisor  │  namespaces, cgroups, execs
                                       │ (runsc) / Kata        │  process, then exits
                                       └───────────────────────┘
```
- **CRI** (Container Runtime Interface): gRPC API between kubelet and runtime (`RuntimeService`, `ImageService`).
- **dockershim** (the in-kubelet Docker adapter) was **removed in Kubernetes 1.24**. Docker-built images still work (OCI-compliant); only the Docker *Engine as runtime* was dropped. Nodes use **containerd** or **CRI-O**.
- **OCI**: Open Container Initiative: Image spec, Runtime spec, Distribution spec.
- **RuntimeClass**: choose per-pod runtime (e.g. `gvisor`, `kata`) for stronger isolation.
- **crictl**: debug CLI for CRI on a node: `crictl ps`, `crictl pods`, `crictl logs`, `crictl inspect`, `crictl images`.

---

[← Previous: 1.4 Union / overlay filesystems & images](../01_foundations/04_union_overlay_filesystems_and_images.md) | [Index](../README.md) | [Next: 1.6 Docker essentials (hands-on) →](../01_foundations/06_docker_essentials_hands_on.md)
