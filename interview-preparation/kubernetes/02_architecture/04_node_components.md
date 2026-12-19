[← Back to index](../README.md)

# 2.4 Node components

## 2.4.1 kubelet

**In plain English:** the **kubelet** is the **agent running on every worker node**. It is the node's "site supervisor." It watches the API server for "Pods assigned to my node" and makes sure those Pods are running.

**Its jobs:**
1. Pull images and start containers by instructing the runtime (containerd) over CRI.
2. Ask the CNI plugin to set up the Pod's network and IP.
3. Mount volumes into the Pod.
4. Run **health probes** (startup / liveness / readiness) and restart containers that fail liveness.
5. Report Pod and node status back (CPU, memory, conditions).
6. Enforce resource limits via cgroups and **evict** Pods if the node is running out of memory or disk.
7. Send a heartbeat every ~10 seconds (by updating a small `Lease` object). If heartbeats stop, the control plane assumes the node is dead.

**Static Pods:** the kubelet can also run Pods directly from YAML files in a directory (`/etc/kubernetes/manifests`) without the API server. That is how a kubeadm cluster starts its own control plane (a chicken-and-egg solution).

**What happens when a node dies (read the timeline diagram):** heartbeats stop → after ~40-50 s the node is marked `Unknown/NotReady` → taints are added → Pods are evicted after a further 300 s (default toleration) → controllers create replacements elsewhere. That gap (several minutes) is something SREs tune for faster failover.


**Diagram: Node failure and pod eviction timeline**

```mermaid
sequenceDiagram
  participant K as kubelet
  participant API as apiserver
  participant NC as node lifecycle controller
  participant CM as ReplicaSet controller
  K->>API: renew Lease every 10s
  Note over K: node dies
  NC->>API: no heartbeat for grace period, about 40 to 50s
  NC->>API: Node Ready Unknown, add taints unreachable and not-ready NoExecute
  Note over API: pods tolerate these taints for 300s by default
  NC->>API: evict pods after tolerationSeconds
  CM->>API: create replacement pods, scheduler places them on healthy nodes
```

The node agent. **Watches the API server for Pods assigned to its node** (also static pod manifests dir `/etc/kubernetes/manifests`) and makes reality match:
- Pulls images, asks the runtime (CRI) to create the **pod sandbox** (pause container → net namespace → CNI called) then containers.
- Runs **probes**, reports **status**, mounts volumes (with CSI), manages cgroups (**cgroup driver should be `systemd`** on systemd hosts, and must match the runtime), garbage-collects images/containers, enforces **eviction** thresholds, handles **graceful node shutdown**.
- **Node heartbeats**: `Lease` object in `kube-node-lease` namespace renewed every ~10s (cheap) + NodeStatus updates (less often). Node controller marks node `NotReady`/`Unknown` after grace period (`node-monitor-grace-period`, ~40-50s depending on version) and adds taints `node.kubernetes.io/unreachable` / `not-ready`; pods are evicted after `tolerationSeconds` (default **300 s** added by admission).
- Static pods: control plane components in kubeadm clusters run as static pods; mirror pods appear in the API.

**Pod startup sequence on a node:**
```mermaid
sequenceDiagram
  participant U as kubectl
  participant API as API Server
  participant E as etcd
  participant S as Scheduler
  participant K as kubelet
  participant C as containerd (CRI)
  participant N as CNI plugin
  U->>API: POST Deployment
  API->>E: persist
  Note over API: Deployment ctrl → ReplicaSet → Pod (nodeName empty)
  S->>API: watch unscheduled pods
  S->>API: Bind pod → node-1
  K->>API: watch pods for node-1
  K->>C: RunPodSandbox (pause container, netns)
  C->>N: CNI ADD (create veth, assign IP)
  N-->>C: IP result
  K->>C: Pull image, Create/Start container(s) (init → app)
  K->>API: Status: Running, PodIP, conditions
  Note over K: probes start → Ready → Endpoints updated
```

## 2.4.2 kube-proxy

**In plain English:** Pods are mortal and their IP addresses change. A **Service** offers one stable virtual IP in front of many Pods. **kube-proxy** is the program on every node that makes that virtual IP work: it programs the node's networking rules (iptables / IPVS / nftables) so that traffic sent to the virtual IP is redirected ("DNAT") to one of the real Pod IPs.

It is **not** in the data path. It only writes rules; the Linux kernel does the actual redirecting at high speed. Some CNIs (Cilium) replace kube-proxy entirely with eBPF. Details and packet walks are in §8.8-8.10.


**Diagram: How Services are programmed**

```mermaid
flowchart LR
  API["API: Services and EndpointSlices"] --> KP["kube-proxy watches"]
  KP --> IPT["iptables mode: chains, O of n"]
  KP --> IPVS["IPVS mode: kernel hash table"]
  KP --> NFT["nftables mode: sets and maps, GA in 1.33"]
  API --> CIL["Cilium agent"] --> EBPF["eBPF maps and socket LB: no kube-proxy needed"]
```

Programs **Service** virtual IP → pod IP translation on each node (DNAT). Modes: **iptables** (default historically), **ipvs** (kernel L4 LB, O(1) lookups, more algorithms; **deprecated in favor of nftables as of recent releases [verify]**), **nftables** (GA in 1.33), and **none** (when CNI like Cilium replaces it with eBPF). Details in Part 8.

## 2.4.3 Container runtime (containerd / CRI-O), CNI plugin, CSI node plugin, and node-level add-ons (node-exporter, log agent as DaemonSets).

---

[← Previous: 2.3 Control plane components in depth](../02_architecture/03_control_plane_components_in_depth.md) | [Index](../README.md) | [Next: 2.5 Extension interfaces: the three "I"s →](../02_architecture/05_extension_interfaces_the_three_i_s.md)
