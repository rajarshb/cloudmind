[← Back to index](../README.md)

# Part 8: Networking Deep Dive

## How to learn this part (read this first)

Networking is where most people get lost. Go in this order and **do not skip the basics**:
1. Review the networking primer in **§0.5** (IP, port, subnet, NAT, DNS, routing, bridge).
2. **§8.1** the rules Kubernetes demands of any network.
3. **§8.2** the Linux building blocks (network namespace, veth, bridge, route, iptables, VXLAN), each explained from scratch.
4. **§8.3-8.7** how a Pod gets an IP and how Pods talk to each other and to the internet.
5. **§8.8-8.10** how **Services** work and the full journey of a packet.
6. **§8.11-8.15** Ingress/Gateway, DNS, NetworkPolicy, troubleshooting, service mesh.
If you understand §8.2 and §8.8, you understand 80% of Kubernetes networking.

---

[← Previous: Check yourself (Parts 6-7)](../07_autoscaling/07_check_yourself_parts_6_7.md) | [Index](../README.md) | [Next: 8.1 The Kubernetes network model (the 4 rules) →](../08_networking/01_the_kubernetes_network_model_the_4_rules.md)
