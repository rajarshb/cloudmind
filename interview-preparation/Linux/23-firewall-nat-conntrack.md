# 23 · Deep dive: writing firewall rules, NAT and conntrack

[← Previous](22-filesystem-internals.md) · [Index](README.md) · [Next →](24-virtual-networking-lab.md)

## Start from zero: firewalls and NAT

A **firewall** is a set of rules that decides, packet by packet, what is allowed in, out or through a machine. Each rule is a **match** ("TCP to port 22 from 10.20.0.0/16") plus an **action** (accept, drop, reject, log). Rules are checked in order; the first matching rule with a final action decides, and a **default policy** handles anything left over.

- **Stateless** firewalls judge each packet alone, so you must write rules for both directions of every conversation.
- **Stateful** firewalls (Linux, via **conntrack**) remember connections. Once a connection is allowed, its return traffic is recognised automatically ("established"), so rules can say only who may *start* a connection. That is both simpler and safer.

**NAT** (Network Address Translation) rewrites addresses in packets as they pass through. It exists mainly because IPv4 has only ~4 billion addresses: homes, offices, cloud VPCs and container hosts use private ranges (10.x, 172.16–31.x, 192.168.x) internally, and a NAT gateway rewrites the **source** to its own public IP on the way out (SNAT/masquerade) and back on the way in. The reverse, rewriting the **destination** (DNAT), is how port forwarding, load balancers and Kubernetes Services send traffic for one address to a hidden backend. In Linux, both firewalling and NAT are done by the kernel's **netfilter** framework, configured with nftables or iptables.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Chapter 12 named the netfilter hooks. Here you build a real ruleset step by step, add NAT, and follow one connection through every hook and the connection-tracking table.

<p align="center"><img src="assets/22-netfilter-hooks-and-nat.svg" alt="Netfilter hooks and where NAT happens" width="760"></p>

*Figure: The yellow dot is a forwarded packet (for example a port-forward to a backend): PREROUTING (DNAT) → routing → FORWARD → POSTROUTING → out. Traffic for the host itself goes routing → INPUT; locally generated traffic starts at OUTPUT.*

> **Animation:** A yellow dot follows a forwarded packet through PREROUTING (DNAT), routing, FORWARD and POSTROUTING and out of the box. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Build a host firewall with nftables, one step at a time

nftables (`nft`) replaces iptables on current distros; `iptables` on RHEL 9 / Debian 12 is usually the `iptables-nft` compatibility layer writing nftables rules underneath. Goal: a web server that allows SSH only from the office network, HTTP/HTTPS from anywhere, essential ICMP, and drops the rest.

**/etc/nftables.conf**

```bash
#!/usr/sbin/nft -f
flush ruleset

table inet filter {                          # 'inet' = one table for IPv4 AND IPv6
  set admin_nets { type ipv4_addr; flags interval; elements = { 10.20.0.0/16, 192.0.2.10 } }

  chain input {
    type filter hook input priority filter; policy drop;   # default deny

    ct state established,related accept      # 1. replies to connections we allowed: fast path for most packets
    ct state invalid counter drop             # 2. garbage / out-of-window packets
    iif "lo" accept                           # 3. loopback

    ip protocol icmp icmp type { echo-request, destination-unreachable, time-exceeded } limit rate 20/second accept
    ip6 nexthdr icmpv6 icmpv6 type { echo-request, nd-neighbor-solicit, nd-neighbor-advert, nd-router-advert, packet-too-big } accept
                                              # 4. never drop 'unreachable'/'packet-too-big': PMTU discovery breaks

    tcp dport 22 ip saddr @admin_nets ct state new limit rate 10/minute accept   # 5. SSH: admins only, rate limited
    tcp dport { 80, 443 } accept              # 6. web from anywhere

    counter log prefix "nft-drop: " limit rate 5/second   # 7. log a sample of what the policy will drop
  }

  chain forward { type filter hook forward priority filter; policy drop; }
  chain output  { type filter hook output priority filter; policy accept; }
}
```

**Apply it without locking yourself out**

```bash
$ sudo nft -c -f /etc/nftables.conf          # syntax check only
$ sudo nft list ruleset > /root/rules.bak
$ echo "nft -f /root/rules.bak" | sudo at now + 5 minutes   # dead-man switch: auto-revert in 5 min
$ sudo nft -f /etc/nftables.conf
# open a NEW ssh session to prove you can still get in, then cancel the revert:
$ sudo atq ; sudo atrm <job>
$ sudo systemctl enable --now nftables         # load at boot
```

Order matters: rules are evaluated top to bottom and the first terminal verdict (accept/drop) wins. Putting `ct state established,related accept` first means only the *first* packet of each connection walks the whole list.

**sudo nft list chain inet filter input (after some traffic)**

```text
table inet filter {
  chain input {
    type filter hook input priority filter; policy drop;
    ct state established,related accept
    ct state invalid counter ①packets 312 bytes 18720 drop
    ...
    counter ②packets 5841 bytes 350460 log prefix "nft-drop: " limit rate 5/second
  }
}
```

**What each numbered field means:**

- **①** **Counters** show which rules are hit. A rule that never counts is dead or mis-ordered; a growing invalid count can mean asymmetric routing or a conntrack table that was flushed.
- **②** 5841 packets reached the end and were dropped by policy. `journalctl -k | grep nft-drop` shows samples: source, destination, port — usually enough to spot a missing allow rule.

### The same policy in iptables syntax

**iptables equivalent (IPv4 only; ip6tables needs its own copy)**

```bash
$ sudo iptables -P INPUT DROP
$ sudo iptables -A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
$ sudo iptables -A INPUT -m conntrack --ctstate INVALID -j DROP
$ sudo iptables -A INPUT -i lo -j ACCEPT
$ sudo iptables -A INPUT -p icmp -j ACCEPT
$ sudo iptables -A INPUT -p tcp --dport 22 -s 10.20.0.0/16 -m conntrack --ctstate NEW -j ACCEPT
$ sudo iptables -A INPUT -p tcp -m multiport --dports 80,443 -j ACCEPT
$ sudo iptables -A INPUT -m limit --limit 5/s -j LOG --log-prefix "ipt-drop: "
$ sudo iptables-save > /etc/iptables/rules.v4    # persist (Debian: iptables-persistent)
```

> [!TIP]
> **DROP vs REJECT.** DROP silently discards, so clients wait for a timeout. REJECT sends a TCP RST or ICMP unreachable, so clients fail fast. Use DROP at the internet edge (gives scanners less information) and REJECT inside your network so misconfigured clients fail quickly and visibly.

## NAT: a gateway and a port forward

**Linux box as NAT gateway for 10.0.0.0/24 and port-forward :8080 → 10.0.0.5:80**

```bash
$ sudo sysctl -w net.ipv4.ip_forward=1        # routing between interfaces is OFF by default

table ip nat {
  chain prerouting {
    type nat hook prerouting priority dstnat;
    iifname "eth0" tcp dport 8080 dnat to 10.0.0.5:80    # inbound: rewrite destination
  }
  chain postrouting {
    type nat hook postrouting priority srcnat;
    oifname "eth0" ip saddr 10.0.0.0/24 masquerade      # outbound: rewrite source to eth0's IP
  }
}
table inet filter {
  chain forward {
    type filter hook forward priority filter; policy drop;
    ct state established,related accept
    iifname "eth1" oifname "eth0" accept                  # LAN → internet
    ct status dnat accept                                 # allow whatever our DNAT rules forwarded
  }
}
```

`masquerade` uses whatever address the outgoing interface has (good for DHCP); `snat to 203.0.113.10` is a fixed, slightly cheaper equivalent. NAT rules are evaluated **only for the first packet** of a connection; conntrack applies the same translation to every later packet in both directions.

## Following one connection through NAT and conntrack

#### Step-by-step: one connection through DNAT and conntrack

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client 198.51.100.7
    participant GW as Gateway (netfilter + conntrack)
    participant B as Backend 10.0.0.5
    C->>GW: SYN to 203.0.113.10:8080
    GW->>GW: PREROUTING - conntrack NEW, record original tuple
    GW->>GW: nat prerouting - DNAT to 10.0.0.5:80, store reply tuple
    GW->>GW: routing -> FORWARD (ct status dnat accept) -> POSTROUTING, entry confirmed
    GW->>B: SYN to 10.0.0.5:80 (source unchanged)
    B-->>GW: SYN-ACK from 10.0.0.5:80
    GW->>GW: matches reply tuple - no NAT rules run, source rewritten automatically
    GW-->>C: SYN-ACK from 203.0.113.10:8080
    Note over C,B: every later packet reuses the same conntrack entry (ESTABLISHED, ASSURED)
```

1. **Client sends SYN** — 198.51.100.7:50112 → 203.0.113.10:8080 arrives on eth0 of the gateway.
2. **PREROUTING: conntrack** — No existing entry, so conntrack creates one in state NEW, recording the original tuple (client → 203.0.113.10:8080). It is "unconfirmed" until the packet leaves the box.
3. **PREROUTING: DNAT** — Because this is the first packet, the nat prerouting chain runs and the rule "tcp dport 8080 dnat to 10.0.0.5:80" rewrites the destination. Conntrack stores the expected reply tuple: 10.0.0.5:80 → 198.51.100.7:50112.
4. **Routing + FORWARD** — The new destination 10.0.0.5 is not local, so the packet is routed toward eth1 and passes the filter forward chain ("ct status dnat accept").
5. **POSTROUTING** — The source stays as is (no masquerade matches traffic going to the LAN). The packet leaves on eth1 and the conntrack entry is confirmed into the table.
6. **Reply comes back** — 10.0.0.5:80 → 198.51.100.7:50112 arrives on eth1. Conntrack matches the stored reply tuple, so no NAT rules run: the source is automatically rewritten back to 203.0.113.10:8080. The state becomes ESTABLISHED.
7. **Rest of the connection** — Every later packet in both directions matches the same entry and is translated the same way. When the connection closes, the entry moves through TCP close states and expires after its timeout; conntrack -L shows it the whole time.

**sudo conntrack -L -p tcp --dport 8080**

```text
①tcp      6 ②431987 ③ESTABLISHED ④src=198.51.100.7 dst=203.0.113.10 sport=50112 dport=8080 ⑤src=10.0.0.5 dst=198.51.100.7 sport=80 dport=50112 ⑥[ASSURED] mark=0 use=1
```

**What each numbered field means:**

- **①** Protocol name and number (6 = TCP, 17 = UDP).
- **②** **Seconds until this entry expires** if no packet is seen. Established TCP defaults to 432000 (5 days, `nf_conntrack_tcp_timeout_established`). Lowering it reclaims space from dead connections faster on busy NAT boxes.
- **③** **Conntrack's view of TCP state** (SYN_SENT, ESTABLISHED, TIME_WAIT…). UDP shows no state, just timeouts.
- **④** **Original direction** tuple: exactly what the client sent — to our public IP 203.0.113.10:8080.
- **⑤** **Reply direction** tuple: what the reply will look like. It comes from 10.0.0.5:80, which proves DNAT happened. Reply packets matching this tuple are translated back automatically.
- **⑥** **ASSURED**: traffic seen in both directions; such entries are not evicted early when the table is full. `use` is a reference count.

**Debugging toolkit**

```bash
$ sudo conntrack -S                         # per-CPU stats: insert_failed, drop, early_drop (table pressure)
$ sudo conntrack -C ; sysctl net.netfilter.nf_conntrack_max
$ sudo conntrack -E -p tcp --dport 8080     # live events: NEW, UPDATE, DESTROY
$ sudo conntrack -D -s 198.51.100.7         # delete entries (forces new NAT decision)
# Trace a packet through every rule (nftables):
$ sudo nft add table inet trace
$ sudo nft add chain inet trace pre '{ type filter hook prerouting priority -350; }'
$ sudo nft add rule inet trace pre tcp dport 8080 meta nftrace set 1
$ sudo nft monitor trace                    # shows each table/chain/rule the packet hits and the verdict
$ sudo nft delete table inet trace          # clean up
```

Typical `nft monitor trace` output names every chain the packet traverses and ends with lines like `inet filter input rule tcp dport { 80, 443 } accept (verdict accept)` or `inet filter input policy drop` — the fastest way to answer "which rule ate my packet?".

> [!IMPORTANT]
> **Interview check — chapter 23**
>
> **Q: Why put `ct state established,related accept` as the first rule?** Correctness and speed. Once the first packet of a connection is allowed, all later packets in both directions (including replies to outbound connections) are accepted by one cheap lookup instead of walking every rule. Without it you'd need explicit rules for return traffic.
>
> **Q: You added a DNAT rule but existing clients still reach the old backend. Why?** NAT is decided on the first packet of a connection and stored in conntrack; existing (and for UDP, recently active) flows keep their old mapping until the entry expires. Delete the entries with `conntrack -D` or wait them out.
>
> **Q: How does Kubernetes use this?** kube-proxy in iptables mode writes DNAT rules in the nat table (KUBE-SERVICES → KUBE-SVC → KUBE-SEP chains) that pick a backend pod at random for each new connection to a Service IP, plus masquerade rules for some traffic. Every Service connection therefore lives in conntrack — which is why conntrack exhaustion and UDP DNS races are classic Kubernetes problems, and why IPVS and eBPF (Cilium) modes exist.

---

[← Previous](22-filesystem-internals.md) · [Index](README.md) · [Next →](24-virtual-networking-lab.md)
