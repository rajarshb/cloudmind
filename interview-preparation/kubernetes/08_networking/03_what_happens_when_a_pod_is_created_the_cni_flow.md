[← Back to index](../README.md)

# 8.3 What happens when a Pod is created: the CNI flow

## Understanding the CNI (plain English)

**What problem does CNI solve?** Kubernetes needs *someone* to connect each new Pod to the network, but different environments need different solutions (cloud VPC, on-prem, overlay, eBPF). So Kubernetes defines a **plug-in standard** called **CNI (Container Network Interface)**: "when a Pod is created, call this program with the Pod's details, and it will set up the networking."

**Who calls the CNI plug-in?** Not Kubernetes core directly: the **container runtime** (containerd) does, when the kubelet asks it to create the Pod's *sandbox*.

**Step by step, in plain words:**
1. The kubelet tells containerd: "create a sandbox for Pod X." containerd starts a tiny **pause container**, whose only job is to *own the Pod's network namespace* (so it stays alive even if app containers restart).
2. containerd reads the CNI config from `/etc/cni/net.d/` and runs the plug-in program from `/opt/cni/bin/`, passing details in environment variables (command `ADD`, container ID, path to the network namespace, interface name `eth0`) plus the config as JSON.
3. The plug-in **creates a veth pair**, puts one end in the Pod's namespace as `eth0`, the other in the host.
4. It asks an **IPAM** (IP Address Management) component for a free IP from this node's Pod range, e.g., `10.244.1.7/24`.
5. It sets the IP and default route inside the Pod, and on the host attaches the other end to the bridge or adds a route; it may also program firewall/policy.
6. It prints a result (the assigned IP, routes) back to containerd. The Pod now has networking and the app containers start.
When the Pod is deleted, the same plug-in is called with `DEL` to clean up and free the IP.

**Where it breaks (and symptoms):**
- No CNI config → node stays `NotReady` ("cni config uninitialized").
- CNI agent Pod crashing → new Pods stuck in `ContainerCreating` with "failed to setup network for sandbox."
- Ran out of IPs (small subnet, or AWS ENI limits) → Pods stuck creating.

**Why most CNIs also run a DaemonSet:** the thin CNI binary is only invoked at Pod creation; a long-running **agent** on each node watches the API for Pods, policies, and nodes and programs the dataplane (routes, tunnels, eBPF maps, iptables).

**What is IPAM and who owns the address ranges?** The cluster has a Pod CIDR (e.g., `10.244.0.0/16`), and each node usually gets a slice (e.g., `10.244.1.0/24` = 256 IPs, about 110 Pods max by default). Node 1's CNI hands out addresses only from node 1's slice; that's how routing between nodes can be simple ("anything in 10.244.2.0/24 lives on node 2").


**Diagram: CNI ADD sequence**

```mermaid
sequenceDiagram
  participant K as kubelet
  participant R as containerd
  participant P as CNI plugin binary
  participant I as IPAM plugin
  participant N as pod netns
  K->>R: RunPodSandbox
  R->>N: create pause container and netns
  R->>P: exec ADD with CNI_NETNS, CNI_IFNAME, CNI_ARGS and JSON config on stdin
  P->>N: create veth pair, move one end in as eth0
  P->>I: request IP
  I-->>P: 10.244.1.7/24 and routes
  P->>N: set IP and default route
  P->>P: attach host end to bridge or add /32 route, program policy
  P-->>R: result JSON on stdout
  R-->>K: sandbox ready
  K->>R: create containers
```


```
 kubelet ─CRI RunPodSandbox─► containerd
                               │ 1. create pause container → new NETNS (e.g. /var/run/netns/cni-1234)
                               │ 2. read /etc/cni/net.d/*.conflist (first file, lexical order)
                               │ 3. exec CNI plugin binary from /opt/cni/bin with:
                               │      ENV: CNI_COMMAND=ADD CNI_CONTAINERID=<id> CNI_NETNS=<path>
                               │           CNI_IFNAME=eth0 CNI_ARGS=K8S_POD_NAME=..;K8S_POD_NAMESPACE=.. CNI_PATH=/opt/cni/bin
                               │      STDIN: network config JSON
                               ▼
                       CNI plugin (e.g. calico, cilium-cni, bridge, vpc-cni)
                         a. create veth pair
                         b. move one end into pod netns, rename → eth0
                         c. call IPAM plugin (host-local / calico-ipam / cilium operator / ENI) → allocate pod IP
                         d. set IP, default route inside pod netns
                         e. host side: attach to bridge OR add /32 route to host end; program policy/dataplane
                         f. print result JSON to STDOUT {ips, routes, dns, interfaces}
```
- **CNI spec operations**: `ADD`, `DEL`, `CHECK`, `VERSION` (+ `GC` in newer spec). Plugins can be **chained** (`.conflist`: main plugin + `portmap` + `bandwidth` + `tuning`).
- Typical config `/etc/cni/net.d/10-flannel.conflist`:
```json
{ "name":"cbr0","cniVersion":"1.0.0","plugins":[
  {"type":"flannel","delegate":{"hairpinMode":true,"isDefaultGateway":true}},
  {"type":"portmap","capabilities":{"portMappings":true}} ]}
```
- **If no CNI config exists, node stays `NotReady`** (`network plugin not ready: cni config uninitialized`) and pods stick in `ContainerCreating` (`failed to set up sandbox container ... network plugin`).
- Most CNIs run a **DaemonSet agent** (watches API for pods/policies/nodes, programs dataplane) + the thin CNI binary invoked by the runtime. The agent is critical: if Calico/Cilium agent is crash-looping, new pods can't get IPs.
- **IPAM**: Pod CIDR per node (e.g., node1: 10.244.1.0/24 ← `kube-controller-manager --allocate-node-cidrs`, `node.spec.podCIDR`), or cluster-pool/ENI-based/VPC-native alias IPs.

---

[← Previous: 8.2 Linux networking building blocks (must know cold)](../08_networking/02_linux_networking_building_blocks_must_know_cold.md) | [Index](../README.md) | [Next: 8.4 Pod-to-Pod on the SAME node →](../08_networking/04_pod_to_pod_on_the_same_node.md)
