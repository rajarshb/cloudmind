[← Back to index](../README.md)

# Check yourself (Part 8)

1. *What are the Kubernetes network model's rules?* → Pod has own IP; any Pod can reach any Pod without NAT; node agents reach Pods.
2. *What is a veth pair and where are its ends?* → Virtual cable; one end `eth0` in Pod netns, the other in the host netns (bridge or routed).
3. *What does the CNI plug-in do on `ADD`?* → Creates veth, allocates IP via IPAM, configures routes, connects host end, returns result.
4. *Explain overlay vs native routing.* → Wrap Pod packets in node packets (works anywhere, MTU cost) vs underlay routes Pod CIDRs (fast, needs cooperation).
5. *Why can't you ping a ClusterIP?* → It's a virtual IP that exists only as NAT rules; no ICMP handling.
6. *Where does the Service load balancing happen and per what?* → In each node's kernel (kube-proxy rules / eBPF), per connection.
7. *Explain ndots:5 and its cost.* → Names with fewer than 5 dots try search domains first, multiplying queries.
8. *What happens after you apply a default-deny NetworkPolicy and forget DNS egress?* → Name resolution fails; everything seems to time out.
9. *Pod can't reach Service: first three checks?* → DNS, endpoints, direct Pod IP.

---

[← Previous: 8.15 Service mesh (Istio, Linkerd, Cilium mesh)](../08_networking/15_service_mesh_istio_linkerd_cilium_mesh.md) | [Index](../README.md) | [Next: Part 9 Overview →](../09_storage/00_overview.md)
