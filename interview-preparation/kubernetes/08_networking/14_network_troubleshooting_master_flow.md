[← Back to index](../README.md)

# 8.14 Network troubleshooting master flow

**How to use this:** troubleshoot like peeling an onion, from the application outward. For "Pod A can't reach Service X": (1) can the name be resolved? (2) does the Service have endpoints? (3) can I reach a Pod IP *directly* (bypassing the Service)? If yes → the Service layer (kube-proxy) is the problem; if no → CNI/network/policy. (4) is the app listening on `0.0.0.0` (not `127.0.0.1`)? (5) do small requests work but large ones hang (MTU)? (6) look at node-level limits: conntrack full, SNAT exhaustion, security groups, cloud load balancer idle timeouts. Each step *eliminates a whole layer*.


**Diagram: Network troubleshooting flow**

```mermaid
flowchart TD
  S["Client pod cannot reach service X"] --> D{"DNS resolves?"}
  D -->|"no"| DD["Use the DNS decision tree"]
  D -->|"yes"| E{"Service has endpoints?"}
  E -->|"no"| E1["Selector mismatch, pods not Ready, wrong targetPort or namespace"]
  E -->|"yes"| P{"curl PodIP:port works?"}
  P -->|"no"| P1["CNI, overlay, MTU, NetworkPolicy, security groups, node routes, UDP 8472 or 4789"]
  P -->|"yes"| P2["Service layer: kube-proxy rules, port mapping"]
  P1 --> L{"App bound to 0.0.0.0?"}
  L -->|"no"| L1["Bind 0.0.0.0, not 127.0.0.1"]
  L -->|"yes"| M{"Small requests ok, large payload hangs?"}
  M -->|"yes"| M1["MTU black hole: lower MTU, MSS clamping"]
  M -->|"no"| N1["conntrack full, SNAT port exhaustion, cloud SG, NACL, LB idle timeout"]
```

```
 Symptom: Client pod can't reach service X
 1. Name resolution OK?        nslookup/dig (8.12)
 2. Service has endpoints?      kubectl get endpointslices -l kubernetes.io/service-name=X ; describe svc X
      └─ none → selector/labels mismatch, pods not Ready (readiness probe), wrong namespace, targetPort wrong
 3. Pod directly reachable?     curl PODIP:PORT from client pod   (bypasses Service)
      ├─ fails → CNI/overlay/MTU/NetworkPolicy/security group/route problem (node↔node connectivity, UDP 8472/4789 allowed?)
      └─ works → Service layer issue: kube-proxy not running/rules stale; `iptables-save | grep SVC`, `ipvsadm -Ln`, kube-proxy logs; port/targetPort mismatch
 4. App listening on 0.0.0.0 (not 127.0.0.1)?   `ss -tlnp` in pod. Binding 127.0.0.1 → reachable only inside pod.
 5. NetworkPolicy?              kubectl get netpol -n ns ; Cilium: `hubble observe --verdict DROPPED`
 6. MTU black hole? small requests work, large payloads/TLS handshakes hang → `ping -M do -s 1400 PODIP`, lower pod MTU / enable MSS clamping
 7. Node-level: conntrack table full (`nf_conntrack: table full, dropping packet` in dmesg) → raise `nf_conntrack_max`; 
    ephemeral port/SNAT exhaustion (many outbound connections to the same dest via a single node IP) → NAT gateway / more IPs / connection reuse
 8. Cloud: security groups/NACLs between nodes, source/dest check, route tables, LB health checks, idle timeouts (e.g. NLB 350 s, ALB 60 s) vs app keepalive
 9. Packet capture at each hop: pod eth0 → host veth → node eth0 (+ outer VXLAN) → remote node → remote veth → remote pod
```
Useful tools: `nicolaka/netshoot` (tcpdump, dig, curl, iperf3, mtr, ss, nmap), `kubectl debug`, `ksniff`, Hubble (Cilium), `calicoctl`, `cilium connectivity test`, `traceroute`, `ip -s link` (drops/errors), `ethtool -S`, `conntrack -S`, `nstat -az`.

---

[← Previous: 8.13 NetworkPolicy](../08_networking/13_networkpolicy.md) | [Index](../README.md) | [Next: 8.15 Service mesh (Istio, Linkerd, Cilium mesh) →](../08_networking/15_service_mesh_istio_linkerd_cilium_mesh.md)
