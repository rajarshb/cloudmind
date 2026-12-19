[← Back to index](../README.md)

# 0.7 Glossary (A to Z)

| Term | Plain meaning |
|---|---|
| **Admission controller** | A checkpoint inside the API server that can reject or modify requests (e.g., "no container may run as root") |
| **API server** | The single front door of Kubernetes; everything talks to it |
| **cgroup** | Linux feature that limits/measures how much CPU, memory, etc. a group of processes may use |
| **CNI** | Container Network Interface: the plug-in standard that gives Pods network connectivity |
| **ClusterIP** | A virtual internal IP of a Service |
| **Cluster** | A set of machines managed together by Kubernetes |
| **ConfigMap** | An object that stores non-secret configuration |
| **Container** | A running, isolated process created from an image |
| **containerd** | The program that actually pulls images and manages containers on a node |
| **Control plane** | The "brain" components (API server, etcd, scheduler, controllers) |
| **Controller** | A loop that makes actual state match desired state |
| **CRD** | Custom Resource Definition: teach Kubernetes a new object type |
| **CSI** | Container Storage Interface: plug-in standard for storage |
| **DaemonSet** | Runs exactly one Pod on every (matching) node |
| **Deployment** | Manages identical, replaceable Pods with rolling updates |
| **Desired state** | What you declared you want |
| **Docker** | Popular tool to build and run containers |
| **etcd** | The database holding all cluster state |
| **Image** | A read-only package (app + dependencies) that containers start from |
| **Ingress / Gateway** | Rules routing outside HTTP traffic to Services |
| **Init container** | A container that must finish before the main ones start |
| **Job / CronJob** | Run-to-completion task / the same on a schedule |
| **kubectl** | The command-line tool to talk to Kubernetes |
| **kubelet** | The agent on each node that runs Pods |
| **kube-proxy** | Program on each node that makes Service addresses work |
| **Label / Selector** | A tag on an object / a query that finds objects by tag |
| **Namespace (K8s)** | A named "folder" to separate objects/teams inside a cluster |
| **Namespace (Linux)** | Kernel feature that gives a process its own private view of something (network, processes, ...) |
| **Node** | One machine (VM or physical) in the cluster that runs Pods |
| **Operator** | A custom controller that automates running a complex app |
| **Pod** | Smallest deployable unit: one or more containers sharing a network identity |
| **PV / PVC** | PersistentVolume (actual storage) / PersistentVolumeClaim (a request for storage) |
| **RBAC** | Role-Based Access Control: who may do what |
| **ReplicaSet** | Keeps N identical Pods alive (used by Deployments) |
| **Registry** | A server storing images (Docker Hub, ECR, GCR) |
| **Secret** | An object for sensitive values (passwords, keys) |
| **Service** | Stable virtual address and load balancer in front of Pods |
| **ServiceAccount** | An identity for programs (Pods) talking to the API |
| **Sidecar** | A helper container running next to the main one |
| **StatefulSet** | Like Deployment, but with stable names and storage per Pod |
| **StorageClass** | A template describing how to create storage on demand |
| **Taint / Toleration** | "Keep away" mark on a node / permission for a Pod to ignore it |
| **veth pair** | A virtual network cable with two ends |
| **Volume** | Storage mounted into a container |
| **YAML** | The text format used to write Kubernetes objects |

---

[← Previous: 0.6 YAML and JSON basics](../00_beginner_primer/06_yaml_and_json_basics.md) | [Index](../README.md) | [Next: 1.1 What problem do containers solve? →](../01_foundations/01_what_problem_do_containers_solve.md)
