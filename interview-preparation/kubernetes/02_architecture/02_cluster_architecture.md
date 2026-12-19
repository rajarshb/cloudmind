[← Back to index](../README.md)

# 2.2 Cluster architecture

<p align="center">
  <img src="../assets/k8s_big_picture.svg" alt="Kubernetes in one picture: control plane, worker nodes, objects and add-ons" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> Kubernetes in one picture</sub></p>


<p align="center">
  <img src="../assets/kubectl_apply_flow.svg" alt="Animated walk through kubectl apply across the control plane and a worker node" width="900">
</p>
<p align="center"><sub><b>Animated:</b> What happens after `kubectl apply -f deployment.yaml`</sub></p>


## Understanding the architecture (plain English)

A Kubernetes **cluster** is a group of machines split into two roles:

1. **The control plane ("the brain").** Decides what should happen and records it. It does **not** run your applications (in normal setups).
2. **Worker nodes ("the muscle").** Machines that actually run your containers.

> **Analogy: a big restaurant.** The **manager's office** (control plane) keeps the order book (etcd), takes orders at the front desk (API server), assigns tables to waiters (scheduler), and checks that everything matches the orders (controllers). The **kitchen stations / dining halls** (nodes) do the actual work, each with a site supervisor (kubelet) who follows the manager's instructions and reports status back.

**A complete story of "I create a Deployment":**
1. You run `kubectl apply -f app.yaml`. kubectl sends the request to the **API server**.
2. The API server checks who you are, whether you're allowed, whether the request is valid, then saves it in **etcd**.
3. The **Deployment controller** notices the new Deployment and creates a ReplicaSet, which creates Pod *records* (Pods that exist only as database entries and have no node yet).
4. The **scheduler** notices Pods with no node and picks a node for each, writing the choice back.
5. The **kubelet** on the chosen node notices "a Pod was assigned to me," asks the container runtime to pull the image and start the containers, and calls the CNI plugin to give the Pod an IP.
6. The kubelet reports "Running" back to the API server.
Notice: **nobody commands anybody directly.** Each component watches the API server and reacts. This loose coupling is why Kubernetes is so resilient.

**Golden rule:** every component talks **only to the API server**; only the API server talks to etcd.


**Diagram: Cluster architecture**

```mermaid
flowchart TB
  U["kubectl / CI / GitOps"] -->|"HTTPS 6443"| API
  subgraph CP["Control plane"]
    API["kube-apiserver"] <-->|"gRPC 2379"| ETCD[("etcd Raft")]
    SCH["kube-scheduler"] --> API
    CM["kube-controller-manager"] --> API
    CCM["cloud-controller-manager"] --> API
  end
  subgraph N1["Worker node 1"]
    K1["kubelet"] --> CRI1["containerd"]
    KP1["kube-proxy"]
    CNI1["CNI agent"]
    P1["Pods"]
  end
  subgraph N2["Worker node 2"]
    K2["kubelet"] --> CRI2["containerd"]
    KP2["kube-proxy"]
    P2["Pods"]
  end
  K1 --> API
  K2 --> API
  KP1 --> API
  KP2 --> API
  CCM --> CLOUD["Cloud API: LB, routes, VMs"]
```


```
                         ┌────────────────────── CONTROL PLANE ──────────────────────┐
  kubectl / CI / GitOps  │                                                           │
  ─────────HTTPS────────►│  ┌────────────────────┐        ┌────────────────────┐     │
                         │  │   kube-apiserver   │◄──────►│       etcd         │     │
                         │  │  (stateless, only  │  gRPC  │ (Raft KV store,    │     │
                         │  │   component that   │        │  only source of    │     │
                         │  │   talks to etcd)   │        │  truth)            │     │
                         │  └───▲────▲────▲──────┘        └────────────────────┘     │
                         │      │    │    │ watch/list/update via API                │
                         │  ┌───┴─┐ ┌┴─────────────┐ ┌──────────────────────────┐    │
                         │  │sched│ │ controller-  │ │ cloud-controller-manager │    │
                         │  │uler │ │ manager      │ │ (LB, routes, node mgmt)  │    │
                         │  └─────┘ └──────────────┘ └──────────────────────────┘    │
                         └───────────────────────────────────────────────────────────┘
                                         ▲  (nodes ONLY talk to the apiserver)
        ┌────────────────────────────────┼────────────────────────────────────┐
        │                                │                                    │
 ┌──────┴────────── WORKER NODE 1 ──┐ ┌───┴──────────── WORKER NODE 2 ─┐  ...
 │ kubelet  ◄──CRI──► containerd    │ │ kubelet ◄─CRI─► containerd     │
 │ kube-proxy (Service rules)       │ │ kube-proxy                     │
 │ CNI plugin (pod networking)      │ │ CNI plugin                     │
 │ ┌─────┐ ┌─────┐ ┌─────┐          │ │ ┌─────┐ ┌─────┐                │
 │ │Pod A│ │Pod B│ │Pod C│          │ │ │Pod D│ │Pod E│                │
 │ └─────┘ └─────┘ └─────┘          │ │ └─────┘ └─────┘                │
 └──────────────────────────────────┘ └────────────────────────────────┘
```

## Default ports (memorize)

**What is a port number doing here?** Each component listens on a known port so others can find it (like extension numbers in a company). You will see them in firewall rules and troubleshooting: for example, if nodes cannot reach `6443` on the control plane, they can never join or report status.

| Port | Component |
|---|---|
| 6443 | kube-apiserver (HTTPS) |
| 2379 / 2380 | etcd client / peer |
| 10250 | kubelet API (exec/logs/metrics; **never expose publicly**) |
| 10257 / 10259 | kube-controller-manager / kube-scheduler (secure ports) |
| 10256 | kube-proxy health |
| 30000-32767 | default NodePort range |
| 53 (UDP/TCP) | CoreDNS |

---

[← Previous: 2.1 What is Kubernetes?](../02_architecture/01_what_is_kubernetes.md) | [Index](../README.md) | [Next: 2.3 Control plane components in depth →](../02_architecture/03_control_plane_components_in_depth.md)
