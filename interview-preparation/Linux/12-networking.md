# 12 · Networking: the biggest interview area

[← Previous](11-storage-and-io.md) · [Index](README.md) · [Next →](13-kernel-internals.md)

## Start from zero: how computers talk

Data crosses a network in small chunks called **packets** (typically up to 1,500 bytes). A 10 MB download is several thousand packets, each travelling independently and reassembled at the other end. To deliver them, every packet needs addresses at several levels, a bit like a letter with a building address, a floor and a person's name.

| Address | Identifies | Example | Used by |
|---|---|---|---|
| **MAC address** | A network card, on the local network only | `0a:1b:2c:3d:4e:5f` | Switches (layer 2) |
| **IP address** | A machine's interface, globally routable | `10.0.12.34`, `2001:db8::5` | Routers (layer 3) |
| **Port** | A program on that machine (0–65535) | 443 = HTTPS, 22 = SSH | The kernel's TCP/UDP code (layer 4) |

A connection is identified by five things: protocol, source IP, source port, destination IP, destination port (the **5-tuple**). Your browser's connection might be `TCP 192.168.1.20:51522 → 93.184.215.14:443`; the random source port (an *ephemeral port*) lets the reply find the right tab.

### Layers: each one wraps the one above

<p align="center"><img src="assets/12-packet-encapsulation.svg" alt="Packet encapsulation" width="760"></p>

*Figure: Sending wraps data in headers from the top down; receiving unwraps from the bottom up. Each device only reads the layer it cares about: a switch reads the Ethernet header, a router reads the IP header, the destination kernel reads TCP and hands the data to the program on that port.*

### IP addresses and subnets, worked through in binary

An IPv4 address is 32 bits, written as four numbers 0–255. The **prefix length** after the slash says how many leading bits name the *network*; the rest name the *host* within it. Take `10.0.12.34/20`:

**10.0.12.34/20 in binary**

```text
address   00001010.00000000.00001100.00100010   = 10.0.12.34
mask /20  11111111.11111111.11110000.00000000   = 255.255.240.0  (20 ones)
network   00001010.00000000.00000000.00000000   = 10.0.0.0       (address AND mask)
broadcast 00001010.00000000.00001111.11111111   = 10.0.15.255    (host bits all 1)
hosts     2^(32-20) = 4096 addresses, 4094 usable (minus network and broadcast)
```

Why it matters: when sending, the kernel checks "is the destination inside my network?" (same network bits). If yes, it delivers directly on the local link, finding the MAC address with **ARP** ("who has 10.0.12.40? tell 10.0.12.34"). If not, it sends the packet to the **default gateway** (a router) and lets it forward. Wrong masks and wrong gateways are among the most common real-world networking faults.

### Why TCP exists, and when UDP is used instead

IP is **best effort**: packets can be lost, duplicated, delayed or arrive out of order. **TCP** builds a reliable, ordered byte stream on top: it numbers every byte, the receiver acknowledges what it got, lost data is retransmitted, and flow control and congestion control stop a fast sender from overwhelming the receiver or the network. The price is a setup handshake and some latency. **UDP** just sends individual datagrams with ports and a checksum — no setup, no retransmission — which suits DNS lookups, video, games and QUIC (HTTP/3), which implements its own reliability.

**DNS** exists because humans remember names and computers route numbers: it's the distributed phone book that turns `api.example.com` into an IP address. Nearly every "the site is down" investigation touches DNS, TCP or routing — which is why this chapter is the longest.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## The layers you'll debug

| Layer | What | Linux tools | Typical failure |
|---|---|---|---|
| L1/L2 link | Cable/NIC, MAC addresses, ARP, VLAN | `ip link`, `ethtool`, `ip neigh` | Link down, drops, duplex, MTU mismatch |
| L3 network | IP addresses, routing | `ip addr`, `ip route`, `ping`, `traceroute`/`mtr` | No route, wrong gateway, asymmetric routing |
| L4 transport | TCP/UDP ports, connections | `ss`, `nc`, `tcpdump`, `nstat` | Refused, timeout, retransmits, port exhaustion |
| Filtering | Firewall, NAT, conntrack | `iptables`/`nft`, `conntrack` | Silent drops, table full |
| L7 app | DNS, HTTP, TLS | `dig`, `curl -v`, `openssl s_client` | NXDOMAIN, 5xx, cert expiry |

## Reading `ip addr` and `ip route`

**ip addr show eth0**

```text
2: eth0: <BROADCAST,MULTICAST,①UP,LOWER_UP> ②mtu 9001 qdisc mq state UP group default qlen 1000
    link/ether ③0a:1b:2c:3d:4e:5f brd ff:ff:ff:ff:ff:ff
    inet ④10.0.12.34/20 brd 10.0.15.255 scope global dynamic eth0
       valid_lft 3214sec preferred_lft 3214sec
    inet6 fe80::81b:2cff:fe3d:4e5f/64 scope link
```

**What each numbered field means:**

- **①** **UP** = admin enabled; **LOWER_UP** = physical link detected. UP without LOWER_UP = cable/virtual link problem. `NO-CARRIER` is the same story.
- **②** **MTU**: max packet size. 1500 standard; 9001 jumbo frames in AWS VPC. Mismatches (e.g. through a VPN/tunnel) cause small requests to work and large ones to hang.
- **③** MAC address (L2).
- **④** IPv4 address with **CIDR prefix** /20: first 20 bits are network → 4096 addresses, 10.0.0.0–10.0.15.255. `dynamic` = from DHCP.

**ip route**

```text
default via 10.0.0.1 dev eth0 proto dhcp src 10.0.12.34 metric 100   # everything else → gateway
10.0.0.0/20 dev eth0 proto kernel scope link src 10.0.12.34          # local subnet: send directly
172.17.0.0/16 dev docker0 proto kernel scope link src 172.17.0.1     # docker bridge
$ ip route get 8.8.8.8      # which route/interface/source a packet would use: the fastest routing check
```

Routing uses **longest prefix match**: the most specific route wins; `default` (0.0.0.0/0) is the least specific. For local-subnet destinations the kernel ARPs for the target's MAC directly; otherwise it ARPs for the gateway's MAC. `ip neigh` shows the ARP cache (`FAILED`/`INCOMPLETE` = neighbour not answering).

## DNS resolution step by step

#### Step-by-step: DNS resolution

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
sequenceDiagram
    autonumber
    participant App as curl
    participant G as glibc getaddrinfo
    participant S as systemd-resolved 127.0.0.53
    participant R as Recursive resolver
    participant Root as Root server
    participant TLD as .com TLD
    participant Auth as example.com authoritative
    App->>G: resolve api.example.com
    G->>G: nsswitch.conf - check /etc/hosts first
    G->>S: UDP query (A / AAAA)
    alt cached and TTL valid
        S-->>G: answer from cache
    else cache miss
        S->>R: forward query
        R->>Root: api.example.com?
        Root-->>R: referral to .com NS
        R->>TLD: api.example.com?
        TLD-->>R: referral to example.com NS
        R->>Auth: api.example.com?
        Auth-->>R: CNAME api.lb.example.net, then A 203.0.113.10 TTL 60
        R-->>S: answer, cached per TTL
        S-->>G: answer
    end
    G-->>App: sockaddr list, then connect()
```

1. **App calls getaddrinfo()** — curl asks glibc to resolve api.example.com. glibc reads /etc/nsswitch.conf: `hosts: files dns` → check /etc/hosts first.
2. **Local stub / cache** — Not in /etc/hosts. glibc sends a UDP query to the nameserver in /etc/resolv.conf, e.g. 127.0.0.53 (systemd-resolved), which answers from its cache if the TTL hasn't expired.
3. **Recursive resolver** — Cache miss: the stub forwards to the recursive resolver (VPC resolver 169.254.169.253, corporate DNS, 8.8.8.8). If it has a cached answer it replies; otherwise it resolves iteratively:
4. **Root servers** — Resolver asks a root server (one of 13 named sets, anycast) for api.example.com. Root replies: "I don't know, ask the .com TLD servers" (a referral with NS records).
5. **TLD servers** — The .com servers reply with a referral to example.com's authoritative name servers (e.g. ns1.example-dns.net).
6. **Authoritative server** — The authoritative server answers: api.example.com CNAME api.lb.example.net, then the resolver resolves that to an A record 203.0.113.10, TTL 60.
7. **Back to the app** — The resolver caches each answer for its TTL and returns it to the stub, which caches it and returns it to glibc. getaddrinfo() hands curl a sockaddr; curl calls connect(). Negative answers (NXDOMAIN) are cached too, per the SOA record.

**dig api.example.com**

```text
;; ->>HEADER<<- opcode: QUERY, ①status: NOERROR, id: 4120
;; flags: qr rd ra; QUERY: 1, ANSWER: 2, AUTHORITY: 0, ADDITIONAL: 1
;; ANSWER SECTION:
api.example.com.     ②300  IN  CNAME  api.lb.example.net.
api.lb.example.net.   60  IN  ③A      203.0.113.10
;; Query time: ④23 msec
;; SERVER: ⑤127.0.0.53#53(127.0.0.53) (UDP)
```

**What each numbered field means:**

- **①** **status**: `NOERROR` ok; `NXDOMAIN` name doesn't exist; `SERVFAIL` resolver couldn't get an answer (upstream down, DNSSEC failure); `REFUSED` not allowed to ask this server.
- **②** **TTL** seconds the answer may be cached. Low TTL = fast failover but more queries. Remember TTLs when planning migrations.
- **③** Record type: A (IPv4), AAAA (IPv6), CNAME (alias), MX, TXT, NS, SRV, PTR (reverse).
- **④** Query time. 0–1 ms = cached locally.
- **⑤** Which resolver answered. 127.0.0.53 = systemd-resolved stub; the real upstream is in `resolvectl status`.

**DNS toolkit**

```bash
$ dig +short api.example.com ; dig @8.8.8.8 api.example.com   # compare resolvers
$ dig +trace api.example.com    # walk root → TLD → authoritative yourself
$ dig -x 203.0.113.10           # reverse lookup
$ getent hosts api.example.com  # what APPS see: follows /etc/nsswitch.conf (files → /etc/hosts first, then dns)
$ cat /etc/resolv.conf          # nameserver, search domains, options ndots:5 (Kubernetes!)
```

> [!TIP]
> **Why `dig` works but the app fails:** dig talks to DNS directly; apps use glibc's resolver which reads `/etc/hosts` and `nsswitch.conf` first. Always test with `getent hosts`. In Kubernetes, `ndots:5` plus search domains turn one lookup of `api.example.com` into several queries for `api.example.com.ns.svc.cluster.local` etc. — a known source of latency and conntrack load.

## TCP: the handshake and the teardown

<p align="center"><img src="assets/13-tcp-handshake-and-teardown.svg" alt="TCP three-way handshake and four-way close" width="760"></p>

*Figure: Whoever closes first ends in TIME_WAIT. A side stuck in CLOSE_WAIT received the peer's FIN but its application never called close() — almost always an application bug (leaked connections).*

> **Animation:** A yellow dot bounces between client and server, tracing SYN, SYN-ACK, ACK, data and the four-step FIN/ACK teardown in order. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

| State seen in bulk | Means | Action |
|---|---|---|
| Many **SYN_RECV** | Handshakes not completing: SYN flood, or client ACKs lost | SYN cookies (`net.ipv4.tcp_syncookies=1`), check firewall/LB health checks |
| Many **SYN_SENT** on a client | Server unreachable or dropping SYNs silently (firewall) | Check route, security groups, server backlog |
| Many **TIME_WAIT** | Lots of short connections closed by this side. Normal, cheap; problem only when it exhausts ephemeral ports to one destination | Use keep-alive/pooling; widen `ip_local_port_range`; `tcp_tw_reuse=1` for outgoing. Never use the removed `tcp_tw_recycle` |
| Many **CLOSE_WAIT** | App isn't closing sockets after peer closed | Fix the app (connection leak); restart as stopgap |
| Recv-Q grows on ESTAB | App not reading fast enough | App is slow/blocked |
| Send-Q grows on ESTAB | Peer/network not accepting data | Slow client, congestion, zero window |

## Reading `ss` (replaces netstat)

**ss -ltnp (listening TCP, numeric, with process)**

```text
State   Recv-Q ①Send-Q ②  Local Address:Port ③  Peer Address:Port  Process
LISTEN  129    128           0.0.0.0:8080            0.0.0.0:*      users:(("java",pid=2231,fd=45))
LISTEN  0      4096        127.0.0.1:5432            0.0.0.0:*      users:(("postgres",pid=1402,fd=6))
```

**What each numbered field means:**

- **①** For **LISTEN** sockets, Recv-Q = connections fully established but **not yet accept()ed** by the app (the accept queue).
- **②** For LISTEN, Send-Q = the accept queue's **maximum** (backlog, capped by `net.core.somaxconn`). Recv-Q ≥ Send-Q (129 vs 128) means the queue is **full**: new connections are dropped or SYN-ACK retried → clients see timeouts. The app is too slow to accept or the backlog is too small. Confirm with `nstat -az | grep -i ListenOverflows`.
- **③** 0.0.0.0 = all interfaces; 127.0.0.1 = only reachable from this host (a classic "works locally, not remotely" cause).

**ss you'll use daily**

```bash
$ ss -s                                  # summary counts by state
$ ss -tan state time-wait | wc -l
$ ss -tan | awk 'NR>1{c[$1]++} END{for(s in c) print c[s], s}' | sort -rn
$ ss -tnp dst 10.0.5.20:5432               # connections to the DB
$ ss -ti dst :443                         # -i: rtt, cwnd, retrans per connection
$ nstat -az | grep -E 'Retrans|ListenOverflows|ListenDrops|TCPTimeouts'
$ cat /proc/sys/net/ipv4/ip_local_port_range   # 32768 60999 by default ≈ 28k ports per dst ip:port
```

## "Connection refused" vs "timed out"

<p align="center"><img src="assets/14-refused-vs-timeout.svg" alt="Refused vs timeout" width="760"></p>

## curl: timing every phase

**Where does the time go?**

```bash
$ curl -o /dev/null -s -w 'dns:%{time_namelookup} tcp:%{time_connect} tls:%{time_appconnect} ttfb:%{time_starttransfer} total:%{time_total} code:%{http_code}\n' https://example.com
dns:0.012 tcp:0.045 tls:0.120 ttfb:0.890 total:0.902 code:200
# cumulative times. tcp-dns = network RTT; tls-tcp = TLS handshake; ttfb-tls = SERVER processing time (here 0.77s: the app is slow, not the network)
$ curl -v https://api/health            # shows DNS result, connect, TLS cert, request/response headers
$ curl --resolve api.example.com:443:10.0.5.7 https://api.example.com/  # test one backend bypassing DNS/LB
$ openssl s_client -connect api:443 -servername api </dev/null | openssl x509 -noout -dates -subject
```

## tcpdump: the truth on the wire

**sudo tcpdump -i eth0 -nn 'tcp port 443 and host 10.0.5.7'**

```text
10:41:02.100 IP ①10.0.12.34.51522 > 10.0.5.7.443: Flags ②[S], seq 1203, win 62727, options [mss 8961,…], length 0
10:41:02.101 IP 10.0.5.7.443 > 10.0.12.34.51522: Flags [S.], seq 9910, ack 1204, win 62643, length 0
10:41:02.101 IP 10.0.12.34.51522 > 10.0.5.7.443: Flags [.], ack 9911, length 0
10:41:02.103 IP 10.0.12.34.51522 > 10.0.5.7.443: Flags [P.], seq 1204:1721, ack 9911, ③length 517
10:41:07.400 IP 10.0.5.7.443 > 10.0.12.34.51522: Flags ④[R.], seq 9911, length 0
```

**What each numbered field means:**

- **①** src IP.port &gt; dst IP.port. `-nn` disables name and port lookups (faster, unambiguous).
- **②** Flags: `S` SYN, `.` ACK, `P` PUSH (data), `F` FIN, `R` RST. `[S.]` = SYN-ACK.
- **③** Payload length (517 bytes = TLS ClientHello).
- **④** Server reset the connection 5 s later with no response: the app or an LB idle timeout killed it. The gap between timestamps is your latency evidence.

Useful filters: `-w cap.pcap` to save for Wireshark, `-c 100` stop after 100 packets, `'tcp[tcpflags] & tcp-rst != 0'` only resets, `port 53` DNS, `-i any` all interfaces.

## Firewalls, netfilter and conntrack

Netfilter is the kernel's packet-filtering framework; `iptables` and its successor `nftables` (`nft`) configure it. Packets traverse hooks: PREROUTING → (routing decision) → INPUT (to local process) or FORWARD (routed through) → POSTROUTING; locally generated go OUTPUT → POSTROUTING. Tables: `filter` (accept/drop), `nat` (DNAT in PREROUTING — how Docker port publishing and kube-proxy Services work; SNAT/MASQUERADE in POSTROUTING), `mangle`, `raw`.

**Inspect firewall and conntrack**

```bash
$ sudo iptables -L -n -v --line-numbers   # pkts/bytes counters show which rule is hitting
$ sudo iptables -t nat -S | head
$ sudo nft list ruleset
$ sudo conntrack -C ; cat /proc/sys/net/netfilter/nf_conntrack_max
$ dmesg | grep "nf_conntrack: table full"   # → new connections silently DROPPED
```

**conntrack** tracks every connection's state for stateful rules and NAT. When the table fills (busy NAT gateways, K8s nodes, DNS over UDP), new packets are dropped — looks like random timeouts. Fix: raise `nf_conntrack_max` (and hash size), shorten timeouts, or exempt traffic with NOTRACK in the raw table.

### Deep dive: the full TCP state machine

```mermaid
stateDiagram-v2
    [*] --> CLOSED
    CLOSED --> LISTEN: listen()
    CLOSED --> SYN_SENT: connect() / send SYN
    LISTEN --> SYN_RECV: recv SYN / send SYN-ACK
    SYN_SENT --> ESTABLISHED: recv SYN-ACK / send ACK
    SYN_RECV --> ESTABLISHED: recv ACK (moved to accept queue)
    ESTABLISHED --> FIN_WAIT_1: close() / send FIN (active close)
    ESTABLISHED --> CLOSE_WAIT: recv FIN / send ACK (passive close)
    FIN_WAIT_1 --> FIN_WAIT_2: recv ACK
    FIN_WAIT_1 --> CLOSING: recv FIN (simultaneous close)
    CLOSING --> TIME_WAIT: recv ACK
    FIN_WAIT_2 --> TIME_WAIT: recv FIN / send ACK
    TIME_WAIT --> CLOSED: 2*MSL timeout (60s on Linux)
    CLOSE_WAIT --> LAST_ACK: app calls close() / send FIN
    LAST_ACK --> CLOSED: recv ACK
```

### Deep dive: SYN queue and accept queue

```mermaid
flowchart LR
    C["Client SYN"] --> SQ["SYN queue (half-open)<br/>size ~ tcp_max_syn_backlog<br/>SYN cookies if full"]
    SQ -->|"SYN-ACK sent, final ACK received"| AQ["Accept queue (established)<br/>size = min(backlog, somaxconn)<br/>ss: Recv-Q / Send-Q on LISTEN"]
    AQ -->|"app calls accept()"| APP["Application socket fd"]
    AQ -. "full: ListenOverflows,<br/>ACK dropped, client retries" .-> DROP["Timeouts at the client"]
```

> [!IMPORTANT]
> **Interview check — chapter 12**
>
> **Q: What's the difference between TCP and UDP? When does an SRE care?** TCP: connection-oriented, ordered, reliable, flow and congestion control, handshake costs an RTT. UDP: datagrams, no handshake, no retransmit, no ordering. DNS (mostly), QUIC/HTTP3, video, metrics (statsd) use UDP. You care because UDP loss is silent (check `nstat` UdpRcvbufErrors), and TCP's retransmits show up as latency.
>
> **Q: Why might a server have 30,000 TIME_WAIT sockets, and is that bad?** It's the active closer of many short-lived connections (e.g. a proxy calling backends without keep-alive). Each costs little memory. It becomes a problem when outgoing connections to the same destination IP:port run out of ephemeral ports (~28k default), causing `EADDRNOTAVAIL`. Fix with connection pooling/keep-alive first, then `tcp_tw_reuse` and a wider port range.

---

[← Previous](11-storage-and-io.md) · [Index](README.md) · [Next →](13-kernel-internals.md)
