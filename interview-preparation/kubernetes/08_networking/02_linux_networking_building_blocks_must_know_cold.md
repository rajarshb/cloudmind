[← Back to index](../README.md)

# 8.2 Linux networking building blocks (must know cold)

**Diagram: Where packets pass through netfilter (iptables / nftables)**

```mermaid
flowchart LR
  IN["Packet arrives<br/>NIC or veth"] --> PRE["PREROUTING<br/>DNAT: Service rewrite"]
  PRE --> RT{"For this node?"}
  RT -->|"yes"| INPUT["INPUT filter"] --> LOCAL["Local process"]
  RT -->|"no: forward to a Pod or node"| FWD["FORWARD filter<br/>NetworkPolicy"] --> POST["POSTROUTING<br/>SNAT / MASQUERADE"] --> OUT["Leaves via NIC or veth"]
  LOCAL --> OUTPUT["OUTPUT"] --> POST
```


## The building blocks explained from scratch

Everything in Kubernetes networking is made from a few Linux features. Learn each with an analogy.

**1. Network namespace (netns)**
*What:* a **private copy of the entire network stack**: its own network interfaces, IP addresses, routing table, firewall rules, and port numbers.
*Analogy:* a **separate telephone exchange** for each apartment: it has its own phone lines and its own list of extension numbers.
*In Kubernetes:* **each Pod gets its own network namespace**. That is why each Pod has its own IP and can use port 80 without clashing with another Pod. All containers in a Pod share it.
*Initially empty:* a brand-new namespace has only a loopback interface (`lo`), which is down. It has no way to reach anything until you connect it.

**2. veth pair (virtual Ethernet cable)**
*What:* a virtual cable with **two ends**. Whatever enters one end comes out the other.
*Analogy:* a **pneumatic tube** between two rooms: drop a message in one end, it pops out of the other.
*In Kubernetes:* one end is placed **inside the Pod's namespace** and named `eth0`; the other end stays in the **host's namespace** (names like `vethab12cd` / `calixxxx` / `lxcxxxx`). This is *the* link between a Pod and the node. "How does a Pod's network connect to the node?" → "Through a veth pair."
*Trick to find the pair:* in the Pod, `ip a` shows `eth0@if23`: the `23` is the *interface index of the other end* on the host; `ip link | grep '^23:'` finds it.

**3. Linux bridge**
*What:* a **software network switch**. Interfaces plugged into it can talk to each other at layer 2 (using MAC addresses).
*Analogy:* an **office network switch** that all the desk computers plug into.
*In Kubernetes:* some CNIs (Flannel, the basic `bridge` plug-in) plug every Pod's veth into a bridge called `cni0`, so Pods on the same node can reach each other through it.

**4. Routing table**
*What:* rules saying "to reach network X, send via Y." The default route sends everything unknown to a gateway.
*In Kubernetes:* other CNIs (Calico, Cilium) skip the bridge: the host adds **one route per Pod** ("Pod 10.244.1.2 is reachable through veth `cali123`"). Between nodes, routes say "Pod network 10.244.2.0/24 is reachable through node 2 (10.0.0.12)."

**5. iptables / nftables and conntrack**
*What:* the Linux firewall and packet-rewriting engine. Packets pass through **chains** of rules; rules can accept, drop, or **rewrite** addresses (NAT). **conntrack** remembers each connection so replies are rewritten back.
*In Kubernetes:* kube-proxy writes iptables rules that implement Services (DNAT), and CNIs use them for NetworkPolicy and masquerading.

**6. Tunnels / overlay networks (VXLAN, IPIP, WireGuard)**
*What:* wrap a packet **inside another packet** so it can cross a network that doesn't know about the inner addresses.
*Analogy:* putting a letter (addressed to a private apartment number nobody outside knows) **inside a courier envelope** addressed to the building's public address; at the other end the courier opens the envelope and delivers the inner letter.
*In Kubernetes:* when the physical network can't route Pod IPs, nodes wrap Pod packets in node-to-node packets (VXLAN uses UDP, adding ~50 bytes). Costs: slight CPU/overhead and **MTU** problems.

**7. eBPF**
*What:* a way to run small, safe programs **inside the Linux kernel** at network hooks, doing routing, load balancing and filtering very fast without long chains of iptables rules. Cilium is built on it.

**8. MTU**
The biggest packet a link will carry (usually 1500 bytes). Tunnels add headers so the *inner* MTU must be smaller (e.g., 1450 for VXLAN). Wrong MTU symptom: small requests work, large responses hang.

| Primitive | What it is |
|---|---|
| **Network namespace (netns)** | Isolated copy of the network stack: interfaces, routing table, iptables, sockets |
| **veth pair** | Virtual Ethernet "cable": two ends; packet in one end pops out the other. Usually one end in pod netns, one in host netns |
| **Linux bridge** | Software L2 switch (learns MACs); `cni0`/`docker0` |
| **Routing table / `ip route`** | L3 forwarding decisions |
| **iptables/nftables + conntrack** | Packet filtering, NAT (DNAT/SNAT/MASQUERADE), connection tracking (stateful NAT reverse mapping) |
| **VXLAN / IPIP / GRE / WireGuard** | Tunnels: encapsulate pod packets inside node-to-node packets |
| **ARP / NDP** | IP→MAC resolution |
| **eBPF** | In-kernel programs attached at hooks (tc, XDP, socket, cgroup) to do forwarding/policy/LB without iptables |
| **MTU** | Max packet size; encapsulation reduces usable MTU (VXLAN −50 B) |

---

[← Previous: 8.1 The Kubernetes network model (the 4 rules)](../08_networking/01_the_kubernetes_network_model_the_4_rules.md) | [Index](../README.md) | [Next: 8.3 What happens when a Pod is created: the CNI flow →](../08_networking/03_what_happens_when_a_pod_is_created_the_cni_flow.md)
