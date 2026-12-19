# 24 · Hands-on: bridges, veth, network namespaces, VLANs and bonding

[← Previous](23-firewall-nat-conntrack.md) · [Index](README.md) · [Next →](25-time-sync.md)

## Start from zero: switches, routers and why virtual versions exist

A **switch** connects machines on the same local network (layer 2). It learns which MAC address lives behind which port and forwards frames only where needed. All machines on one switch (or set of connected switches) form a **broadcast domain**: an ARP "who has this IP?" reaches all of them. A **router** connects different networks (layer 3) and forwards packets by IP address, using its routing table.

Linux can be both, in software:

- A **bridge** is a virtual switch inside the kernel; VMs and containers plug into it.
- A **veth pair** is a virtual cable with two ends; whatever goes in one end comes out the other.
- A **network namespace** is a completely separate network stack — its own interfaces, IP addresses, routes, firewall rules and ports — so two containers can both listen on port 80.
- Enable IP forwarding and Linux routes between its interfaces like a router; add NAT and it becomes a home-style gateway.

Two physical-network techniques complete the picture. A **VLAN** splits one physical network into several isolated logical networks by tagging frames with a number, so storage, management and production traffic can share cables but not see each other. **Bonding** joins two or more network cards into one logical interface, for redundancy (a cable or switch can fail) and, with LACP, more total bandwidth.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Every container network is built from a handful of virtual devices. Build them yourself once and Docker, Kubernetes CNIs and VM networking stop being magic. Use a throwaway VM: these commands change networking.

<p align="center"><img src="assets/23-netns-veth-bridge-lab.svg" alt="Two network namespaces connected by veth pairs to a bridge with NAT" width="760"></p>

*Figure: This is exactly Docker's default bridge network: each container is a network namespace, connected to the docker0 bridge by a veth pair, with masquerade for outbound traffic. The dot is a packet from "red" going out to the internet.*

> **Animation:** A yellow dot leaves the red namespace through its veth pair, crosses the bridge, is masqueraded, and exits through eth0. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Lab 1: two namespaces, a bridge, and internet access

**Build it**

```bash
$ sudo ip netns add red ; sudo ip netns add blue
$ sudo ip link add br0 type bridge
$ sudo ip addr add 10.10.0.1/24 dev br0 ; sudo ip link set br0 up
$ for ns in red blue; do
    sudo ip link add veth-$ns type veth peer name eth0 netns $ns   # one end on host, other end inside ns
    sudo ip link set veth-$ns master br0 up                       # plug host end into the bridge
    sudo ip -n $ns link set lo up ; sudo ip -n $ns link set eth0 up
  done
$ sudo ip -n red  addr add 10.10.0.2/24 dev eth0 ; sudo ip -n red  route add default via 10.10.0.1
$ sudo ip -n blue addr add 10.10.0.3/24 dev eth0 ; sudo ip -n blue route add default via 10.10.0.1
$ sudo ip netns exec red ping -c2 10.10.0.3          # red → blue across the bridge
$ sudo sysctl -w net.ipv4.ip_forward=1
$ sudo nft add table ip lab
$ sudo nft add chain ip lab post '{ type nat hook postrouting priority srcnat; }'
$ sudo nft add rule ip lab post ip saddr 10.10.0.0/24 oifname "eth0" masquerade
$ sudo ip netns exec red ping -c2 1.1.1.1             # red → internet (if a forward policy drops it, allow br0 → eth0)
$ sudo ip netns exec red ss -ltn ; sudo ip netns exec red ip route   # everything is per-namespace
```

**ip -br link ; bridge link**

```text
lo               UNKNOWN        00:00:00:00:00:00 <LOOPBACK,UP,LOWER_UP>
eth0             UP             0a:1b:2c:3d:4e:5f <BROADCAST,MULTICAST,UP,LOWER_UP>
br0              UP             9e:41:0c:77:aa:01 <BROADCAST,MULTICAST,UP,LOWER_UP>
veth-red①@if2     UP             d2:6a:11:9c:03:4e <BROADCAST,MULTICAST,UP,LOWER_UP>
veth-blue@if2    UP             3e:90:5b:02:c1:7f <BROADCAST,MULTICAST,UP,LOWER_UP>

5: veth-red@if2: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu 1500 ②master br0 state ③forwarding priority 32 cost 2
```

**What each numbered field means:**

- **①** **@if2**: the peer's interface index — in another namespace, so it's "eth0" index 2 inside red. To find which container owns a veth on a Docker host: run `cat /sys/class/net/eth0/iflink` inside the container and match it to the host's `ip link` index.
- **②** **master br0**: this port is plugged into the bridge.
- **③** **Bridge port state**: `forwarding` is normal; `blocking`/`listening` come from the spanning tree protocol if it's enabled. `bridge fdb show br br0` lists learned MAC → port mappings.

> [!TIP]
> **Fault injection for practice:** `sudo ip netns exec red tc qdisc add dev eth0 root netem delay 100ms 20ms loss 2%` adds latency, jitter and packet loss inside one namespace. Then watch retransmits with `ss -ti` and see how curl timings change. Remove with `tc qdisc del dev eth0 root`. Clean up the whole lab: `sudo ip netns del red; sudo ip netns del blue; sudo ip link del br0; sudo nft delete table ip lab`.

## Lab 2: VLANs (802.1Q)

A VLAN splits one physical network into separate L2 networks by adding a 4-byte tag with a 12-bit VLAN ID to each frame. The switch port must be configured as a trunk carrying those VLANs.

**Tagged sub-interfaces**

```bash
$ sudo ip link add link eth1 name eth1.100 type vlan id 100   # storage VLAN
$ sudo ip link add link eth1 name eth1.200 type vlan id 200   # management VLAN
$ sudo ip addr add 172.16.100.5/24 dev eth1.100 ; sudo ip link set eth1.100 up
$ ip -d link show eth1.100
```

**ip -d link show eth1.100**

```text
7: eth1.100@eth1: <BROADCAST,MULTICAST,UP,LOWER_UP> mtu ①1500 qdisc noqueue state UP
    link/ether 0a:1b:2c:3d:4e:61 brd ff:ff:ff:ff:ff:ff
    ②vlan protocol 802.1Q id 100 <REORDER_HDR>
```

**What each numbered field means:**

- **①** The VLAN tag adds 4 bytes on the wire. The parent NIC and switch must allow that (most do); with jumbo frames make sure every hop agrees on MTU.
- **②** **vlan id 100** on parent eth1. If nothing on VLAN 100 answers ARP, the switch port probably isn't trunking that VLAN — the most common VLAN problem. Verify tags on the wire with `tcpdump -e -i eth1 vlan 100`.

## Lab 3: bonding (link aggregation)

| Mode | Name | Behaviour | Switch config |
|---|---|---|---|
| 1 | active-backup | One link carries traffic; the other takes over on failure | None — the safest default |
| 4 | 802.3ad (LACP) | Links negotiated as one aggregate; flows hashed across links | LACP port-channel on the switch (or MLAG pair) |
| 0 | balance-rr | Packets round-robin across links | Static aggregation; reorders TCP — rarely a good idea |
| 5 / 6 | balance-tlb / alb | Adaptive transmit (and receive) balancing | None |

**Active-backup bond**

```bash
$ sudo ip link add bond0 type bond mode active-backup miimon 100
$ sudo ip link set eth1 down ; sudo ip link set eth1 master bond0
$ sudo ip link set eth2 down ; sudo ip link set eth2 master bond0
$ sudo ip link set bond0 up ; sudo ip addr add 10.0.20.5/24 dev bond0
$ cat /proc/net/bonding/bond0
# persist with netplan (Ubuntu), NetworkManager/nmcli (RHEL) or systemd-networkd; LACP: mode 802.3ad xmit_hash_policy layer3+4
```

**cat /proc/net/bonding/bond0**

```text
Bonding Mode: ①fault-tolerance (active-backup)
Currently Active Slave: ②eth1
MII Status: up
MII Polling Interval (ms): ③100

Slave Interface: eth1
MII Status: up
Speed: 25000 Mbps
Duplex: full
Link Failure Count: 0

Slave Interface: eth2
MII Status: ④down
Speed: Unknown
Link Failure Count: ⑤3
```

**What each numbered field means:**

- **①** Mode in use. For LACP this section also shows the aggregator ID and partner MAC — if members have different aggregator IDs, the switch side isn't bundled correctly.
- **②** Which link is carrying traffic right now.
- **③** **miimon**: link checked every 100 ms. Without it (or ARP monitoring) a failed link isn't noticed.
- **④** **A member is down**: you have no redundancy left. Alert on this; the service still works, which is why it goes unnoticed.
- **⑤** **Link Failure Count** going up = flapping cable, optic or switch port.

**Key interview point:** with LACP, a single TCP flow is hashed onto one member link, so one connection never exceeds one link's speed. Two 25 Gb links give 50 Gb aggregate across many flows, not 50 Gb for one transfer.

> [!IMPORTANT]
> **Interview check — chapter 24**
>
> **Q: Explain exactly how a Docker container on the default bridge reaches the internet.** The container's process runs in its own network namespace with an eth0 that is one end of a veth pair. The other end is attached to the docker0 bridge on the host, whose IP is the container's default gateway. The host routes the packet (ip_forward=1) out of its real interface, and a MASQUERADE rule in POSTROUTING rewrites the source to the host's IP, recording the mapping in conntrack so replies are translated back and delivered over the bridge and veth into the namespace.
>
> **Q: Bonded 2 × 10 Gb links, but a single file copy only reaches ~9.4 Gb/s. Bug?** No. Link aggregation hashes each flow (by MAC, IP or IP+port, depending on `xmit_hash_policy`) onto one member link to avoid reordering. Aggregate throughput across many flows can reach 20 Gb; one flow is capped at one link. Use multiple streams (parallel transfer, `nconnect`, multipath) for more.

---

[← Previous](23-firewall-nat-conntrack.md) · [Index](README.md) · [Next →](25-time-sync.md)
