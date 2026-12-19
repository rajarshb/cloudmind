[← Back to index](../README.md)

# 0.5 Networking basics from zero

<p align="center">
  <img src="../assets/cidr_blocks.svg" alt="CIDR blocks: pod CIDR split into per-node /24 ranges" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> CIDR in pictures: how the cluster slices its IP address space</sub></p>


**Diagram: TCP handshake, TLS, then HTTP**

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Server
  C->>S: SYN
  S-->>C: SYN-ACK
  C->>S: ACK
  Note over C,S: TCP connection established
  C->>S: TLS ClientHello
  S-->>C: ServerHello and certificate
  C->>S: key exchange and Finished
  S-->>C: Finished
  Note over C,S: encrypted channel
  C->>S: HTTP GET /
  S-->>C: 200 OK
```


**Diagram: How DNS finds an address (recursive resolution)**

```mermaid
sequenceDiagram
  participant App
  participant R as Resolver
  participant Root as Root server
  participant TLD as .com server
  participant Auth as Authoritative server
  App->>R: shop.example.com ?
  R->>Root: who handles .com ?
  Root-->>R: ask the .com servers
  R->>TLD: who handles example.com ?
  TLD-->>R: ask ns1.example.com
  R->>Auth: IP of shop.example.com ?
  Auth-->>R: 203.0.113.10 with TTL 300 s
  R-->>App: 203.0.113.10 and cache it for the TTL
```


**Diagram: NAT: why replies find their way back**

```mermaid
flowchart LR
  A["Pod 10.244.1.2<br/>private address"] -->|"src 10.244.1.2"| NAT["Node or NAT gateway<br/>SNAT rewrites source to 203.0.113.5"]
  NAT -->|"src 203.0.113.5"| NET["Server on the internet"]
  NET -.->|"reply to 203.0.113.5"| NAT
  NAT -.->|"conntrack maps it back to 10.244.1.2"| A
```


**Diagram: Layers: what L4 and L7 mean**

```mermaid
flowchart TB
  L7["Layer 7: HTTP, gRPC, DNS<br/>paths, headers, hostnames<br/>Ingress, Gateway, service mesh"]
  L4["Layer 4: TCP and UDP<br/>IP address + port<br/>Service, NodePort, NLB"]
  L3["Layer 3: IP<br/>routing, Pod IPs, NAT, NetworkPolicy"]
  L2["Layer 2: Ethernet and MAC<br/>bridge, veth, VXLAN"]
  L7 --> L4 --> L3 --> L2
```


Kubernetes networking (Part 8) is the hardest topic for beginners because it assumes this vocabulary. Learn it here once.

## IP address
A number that identifies a machine on a network, like a house address. IPv4 looks like `10.244.1.7` (four numbers 0-255). Every Pod in Kubernetes gets its own IP.

## Port
If the IP is the building's address, the **port** is the apartment number. One machine can run many programs; the port says *which* program should receive the traffic. `10.244.1.7:8080` = "building 10.244.1.7, apartment 8080."

## Network interface
The "plug" a machine uses to connect to a network. `eth0` is typically the main network card. `lo` (loopback, `127.0.0.1`, name `localhost`) is a special interface that only talks to the machine itself.

## Subnet and CIDR notation (`/24`, `/16`)
A **subnet** is a block of addresses that belong together (like all houses on one street). **CIDR** writes it as `address/number`.
- The number after `/` says **how many bits are fixed** (the "street name"); the rest are free for hosts (the "house numbers"). An IPv4 address has 32 bits in total.
- `10.244.1.0/24` → 24 bits fixed → 8 bits free → **256 addresses**: `10.244.1.0` to `10.244.1.255`.
- `10.244.0.0/16` → 16 bits fixed → **65,536 addresses**: `10.244.0.0` to `10.244.255.255`.
- `/32` → exactly **one** address.
- Formula: addresses = 2^(32 − number).
Why Kubernetes cares: the cluster reserves a big block for Pods (e.g., `10.244.0.0/16`) and gives each node a slice (e.g., node 1 gets `10.244.1.0/24`). Overlapping ranges cause outages.
**Private ranges** (not routable on the public internet, used inside companies/clouds): `10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`.

## TCP vs UDP
- **TCP**: reliable, ordered, with a handshake (like a phone call: connect, talk, hang up). Web (HTTP), databases, most things.
- **UDP**: fire-and-forget (like postcards). Fast, no guarantee. DNS queries mostly use it.

## DNS (Domain Name System)
Humans prefer names (`google.com`); computers need IPs. **DNS is the phone book** that converts a name into an IP. Inside Kubernetes there is a built-in DNS (CoreDNS) so Pods can say `http://payments` instead of remembering IPs.

## Routing and gateway
A **route** is a rule: "to reach network X, send the packet to neighbor Y." The **default route / default gateway** is "for anything else, send it to this machine, it will figure out the rest" (like handing a letter to the post office).

## Switch / bridge
A device (or software) connecting machines on the *same* network segment, forwarding traffic by hardware addresses (**MAC addresses**). A **Linux bridge** is a software switch. Kubernetes nodes often use one to connect local Pods.

## NAT (Network Address Translation)
Rewriting the address inside a packet as it passes through. Think of a company receptionist: employees call out using the company's main number; the receptionist remembers who called so replies get routed back to the right person.
- **SNAT / masquerade**: rewrite the **source** (so private Pod IPs appear as a public IP when going to the internet).
- **DNAT**: rewrite the **destination** (so a request to a virtual address is redirected to a real one). Kubernetes Services use DNAT heavily.
- **conntrack** (connection tracking): the kernel's memory of "this reply belongs to that original request," so NAT can be reversed on the way back.

## Firewall and iptables
A **firewall** allows or blocks traffic by rules. On Linux, **iptables** (and the newer **nftables**) are the tools. They also perform NAT. Kubernetes' `kube-proxy` writes iptables rules.

## Load balancer and proxy
- **Load balancer (LB)**: spreads incoming requests over several identical servers so none is overloaded and failures are hidden.
- **Proxy**: a middleman that receives a request and forwards it to someone else.
- **Layer 4 (L4)** balancing looks only at IP and port (fast, simple). **Layer 7 (L7)** understands the actual protocol, e.g., HTTP paths and headers (`/api` goes here, `/images` goes there).

## Packet, MTU
Data travels in small chunks called **packets**. **MTU** is the largest packet size a link allows (usually 1500 bytes). Wrapping packets inside other packets (tunnels) adds overhead, so you must lower the inner size; get it wrong and large requests mysteriously hang.

## What happens when you open `https://shop.example.com`
```mermaid
sequenceDiagram
  participant B as Browser
  participant D as DNS
  participant S as Server
  B->>D: What is the IP of shop.example.com?
  D-->>B: 203.0.113.10
  B->>S: TCP handshake to 203.0.113.10 port 443
  B->>S: TLS handshake: prove identity, agree encryption keys
  B->>S: HTTP request GET /products
  S-->>B: HTTP response 200 OK plus HTML
```

## HTTP status codes you will see
`200` OK; `301/302` redirect; `400` bad request; `401` not logged in; `403` forbidden (logged in but not allowed); `404` not found; `429` too many requests; `500` server bug; `502` bad gateway (the proxy could not get a valid reply from the backend); `503` service unavailable (no healthy backend); `504` gateway timeout (the backend took too long).

---

[← Previous: 0.4 Linux basics you must know](../00_beginner_primer/04_linux_basics_you_must_know.md) | [Index](../README.md) | [Next: 0.6 YAML and JSON basics →](../00_beginner_primer/06_yaml_and_json_basics.md)
