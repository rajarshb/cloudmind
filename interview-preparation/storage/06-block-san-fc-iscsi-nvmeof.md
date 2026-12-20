# 06 · Block Storage Networking: Fibre Channel, iSCSI, FCoE, NVMe-oF

> **Level:** Intermediate → IC6
> **Goal:** Understand SAN fabrics end to end: addressing, zoning, login flow, protocols, design rules and troubleshooting.

---

## 0. Start from zero: why storage needs its own network, and how a block read travels over a SAN

### 0.1 The problem SANs solve

A local disk connects to its server by a short internal cable. But we wanted **many servers to use one big, protected pool of disks** (chapter 01). That means the "cable" between server and disk has to become a **network**, and this network has demanding requirements that ordinary office networks did not originally meet:

1. **It must never lose a request.** A dropped packet on a web page is retried; a dropped disk write can corrupt a database.
2. **It must be fast and predictable** (microseconds, not "usually fast").
3. **It must carry the disk language**, not web traffic.

A **SAN (Storage Area Network)** is a dedicated network that carries *block* storage traffic between servers and storage arrays.

### 0.2 The language: SCSI (and its modern sibling NVMe)

Computers and disks talk using a command protocol. The classic one is **SCSI** (Small Computer System Interface). Its vocabulary is small:

| SCSI command | Meaning |
|---|---|
| `READ(16)`  LBA=1000, length=8 | "Give me 8 blocks starting at block 1000" |
| `WRITE(16)` | "Store these blocks at this address" |
| `INQUIRY` | "Who are you? (vendor, model)" |
| `REPORT LUNS` | "Which volumes do you offer me?" |
| `TEST UNIT READY` | "Are you alive?" (used by multipath checks) |

Roles:
- **Initiator** = the one who asks (the server's adapter).
- **Target** = the one who answers (the storage array's port).
- **LUN (Logical Unit Number)** = one volume that the target offers (like "disk #3 on that array"). One target port can present hundreds of LUNs.

The *same SCSI commands* can ride on different "carriers". That one sentence explains the whole chapter:

```
            SCSI commands (READ/WRITE...)
   ┌───────────────┬──────────────────┬────────────────────┐
   │ over Fibre    │ over TCP/IP      │ (NVMe commands     │
   │ Channel (FCP) │ (iSCSI)          │ replace SCSI:      │
   │               │                  │ NVMe/FC, NVMe/TCP) │
   └───────────────┴──────────────────┴────────────────────┘
```

### 0.3 Fibre Channel: a network built for storage

Fibre Channel (FC) is a separate network with its own cards, cables, switches and addressing, designed so that **frames are never dropped**. It achieves this with **credits**:

> **Analogy: a parking-lot attendant who only lets in as many cars as there are free spaces.** A sender may transmit a frame only if it holds a "buffer credit" meaning the receiver has promised room for it. When the receiver processes the frame, it returns a credit. Nothing is ever sent into a full buffer, so nothing is ever dropped.

(The downside: one slow receiver that returns credits slowly makes traffic pile up *behind* it across the network. This **slow-drain** problem is a classic FC outage cause.)

**Addresses:** every FC port has a burnt-in 64-bit name, the **WWPN** (like a MAC address, e.g. `21:00:00:24:ff:aa:bb:cc`). When it connects to a switch, the switch hands it a short 24-bit routing address.

### 0.4 What happens when a server first connects (the login story)

```
1. FLOGI  (Fabric Login)    Server port → switch: "Hi, I'm WWPN 21:00:..., give me an address."
                            Switch: "You are 01:0a:00."
2. Name server registration The switch records who is plugged in (like a phone book).
3. Discovery                Server asks the switch: "Who else is here?"
                            Switch answers ONLY with ports allowed by ZONING (see below).
4. PLOGI  (Port Login)      Server → array port: "Let's set up a session."
5. PRLI   (Process Login)   They agree: "We will speak SCSI over FC."
6. SCSI discovery           REPORT LUNS → array lists the LUNs this server may use.
7. Normal I/O               READ/WRITE commands flow.
```

### 0.5 Zoning: the guest list

By default everything on a fabric could talk to everything else. That's dangerous: Server A could see (and corrupt) Server B's disks. **Zoning** is a rule on the switch: *"these specific ports may talk to each other, and nobody else."*

> **Analogy: a party guest list.** Zone "server1_to_array" says: guest server1-HBA0 may talk to array-port-1a. Everyone else is turned away at the door.

Best practice is **single-initiator zones**: one zone per server port, containing that port plus the array ports it needs. That keeps one misbehaving server from disturbing others.

There's a *second* layer of control on the array itself, **LUN masking** (also called igroups / host groups): "LUN 5 may only be seen by the server whose WWPN is X." Zoning decides *who can reach the array*; masking decides *which volumes they see*. Both are needed.

### 0.6 Why two fabrics

Servers and arrays connect to **two completely separate networks** (Fabric A and Fabric B). If a switch fails, or an administrator makes a zoning mistake on A, B is untouched. The server's **multipath** software (chapter 04) treats the paths as one disk and moves traffic to the survivor.

### 0.7 iSCSI: the same SCSI, on ordinary Ethernet

Instead of a special network, **iSCSI** wraps each SCSI command in a **TCP/IP** packet and sends it over Ethernet:

```
[Ethernet][IP][TCP][iSCSI header][SCSI command: READ LBA 1000 x8]
```
- Cheap: normal NICs, switches, cables, familiar skills.
- Trade-off: Ethernet may drop packets (TCP retransmits them, adding delay), so you must engineer the network carefully: **dedicated VLANs, jumbo frames (MTU 9000) end to end, no congestion, two independent paths**.
- Naming: an iSCSI initiator/target has an **IQN** (`iqn.1994-05.com.redhat:server01`), the equivalent of a WWPN.

**Why jumbo frames?** A standard Ethernet frame carries 1,500 bytes. An 8 KB database block would need 6 frames; with MTU 9000 it fits in one. Fewer frames = less CPU, less overhead. But **every device on the path** must support it, or packets get dropped silently (a classic "works for small things, hangs for big ones" bug).

### 0.8 NVMe over Fabrics: the modern replacement

Chapter 02 showed NVMe's many-queue design for local flash. **NVMe-oF** extends it across a network so a remote flash array feels almost local: NVMe/FC (over FC), NVMe/TCP (over ordinary Ethernet), NVMe/RoCE (over lossless Ethernet with RDMA). Same ideas (initiator, target, multipath) with new names: an **NQN** replaces the IQN, a **namespace** replaces the LUN, and **ANA** replaces ALUA.

### 0.9 ALUA: telling the server which path is the best one

Most arrays have two controllers. A given LUN is *owned* by one controller. A server can reach the LUN through either controller, but going through the non-owner means the request must be forwarded internally, which is slower.

- **Active/Optimised path:** straight to the owning controller. Use these.
- **Active/Non-optimised path:** works, but via the other controller. Use only if needed.

**ALUA** is how the array *tells* the server which paths are which. Multipath software reads this and prefers the optimised ones. Forgetting this is a common cause of silent slowness.

### 0.10 Worked example: one database read, end to end

1. Postgres on Linux asks for block 777 of its data file.
2. The filesystem (XFS) converts it to a device block, say LBA 6,216,000 on `/dev/mapper/mpatha` (multipath device).
3. Multipath picks an optimised path: HBA0 → Fabric A → array port 1a.
4. The HBA sends an FCP `READ(16) LBA=6216000 len=16` frame (8 KB). Buffer credits allow the frame; the switch routes it by FCID.
5. The array's controller finds the blocks (in cache or on SSD) and sends data frames back.
6. The HBA hands data to the OS, which stores a copy in the page cache and returns it to Postgres.
Total time: maybe 0.3 ms. Every step is something you can measure and break.

---

## 1. SCSI model (reference section)


- **Initiator** (host HBA) sends commands to a **target** (array port); the command addresses a **LUN**.
- Commands: `READ(10/16)`, `WRITE`, `INQUIRY`, `TEST UNIT READY`, `REPORT LUNS`, `UNMAP`, `SYNCHRONIZE CACHE`, `WRITE SAME`, and `COMPARE_AND_WRITE` (VMware ATS).
- **Sense data** (e.g. `NOT READY`, `UNIT ATTENTION`) reports errors; multipath uses it to decide failover.
- **Persistent Reservations (PR)** – clustering locks (Windows failover cluster, Pacemaker fencing).

## 2. Fibre Channel (FC)

FC is a **lossless, credit-based**, purpose-built storage network (8/16/32/64/128 GFC; 32G and 64G common today).

### 2.1 Addressing
- **WWNN / WWPN** – 64-bit World Wide Node/Port Name (like a MAC address). e.g. `10:00:00:90:fa:12:34:56`.
- **FCID (N_Port ID)** – 24-bit address assigned at login (Domain ID . Area . Port).

### 2.2 Login sequence (know this)
1. **FLOGI** – N_Port logs into the fabric (switch) → gets an FCID.
2. **PLOGI** – Initiator logs into the target N_Port.
3. **PRLI** – Process login: negotiate FCP (SCSI-over-FC) parameters.
4. Name server registration (FC Name Server / FCNS) lets devices discover each other (subject to **zoning**).

### 2.3 Zoning

![Dual-fabric FC SAN with ALUA paths](assets/03-fc-dual-fabric-alua.svg)
Restricts which ports can see each other.

| Type | Description |
|---|---|
| **WWPN (soft) zoning** | Members identified by WWPN – the standard. Portable across switch ports |
| Port (hard) zoning | By switch port – rare |
| **Single-initiator zoning** | One zone per initiator with its target ports – best practice |
| **Peer zoning / smart zoning** | One zone with initiator/target roles – fewer zones, less RSCN noise (Cisco "smart zoning") |

```
# Cisco MDS example
zone name esx01_hba0_netapp_n1 vsan 10
  member pwwn 21:00:00:24:ff:aa:bb:cc      ! host HBA
  member pwwn 20:01:d0:39:ea:12:34:56      ! NetApp LIF
zoneset name fabric_A vsan 10
  member esx01_hba0_netapp_n1
zoneset activate name fabric_A vsan 10
```
**Two independent fabrics (A and B)** – each host has ≥ 2 HBA ports, one per fabric, so a switch/firmware/zoning mistake can't take down the whole SAN. *Never* cross-connect fabrics A and B.

### 2.4 NPIV / N-port virtualization
- **NPIV:** one physical port presents multiple virtual WWPNs (VMs, **ONTAP FC LIFs** use NPIV so a LIF can move between ports during failover without rezoning).
- **NPV:** an edge switch passes logins to the core switch (reduces domain IDs).

### 2.5 Flow control: buffer-to-buffer credits
FC does not drop frames: sender needs a **BB credit** to send, returned when the receiver frees a buffer. Long links need more credits: roughly 1 credit per km for every 2 Gb/s of link speed with full-size frames (about 4 per km at 8G, 8 per km at 16G, 16 per km at 32G).
- **Slow-drain device:** a host that returns credits slowly (stuck HBA, overloaded CPU) causes congestion that **spreads backwards** through the fabric, blocking unrelated traffic. Symptoms: `tx_credit_zero`/`TxWt 2.5ms` counters, timeouts. Fix: Fabric Performance Impact Notification (FPIN), port-monitor policies, congestion isolation, replace the culprit.

### 2.6 Topology
- **Core–edge:** edge switches for hosts, core for storage (typical).
- **Fan-out ratio / oversubscription:** hosts-to-ISL ratio, typically 7:1–12:1 for general workloads, lower (3:1 or 1:1) for performance tiers. **ISLs** (trunks / port-channels) must be sized and monitored.
- **Directors** (Cisco MDS 9700, Brocade X7) provide high port counts and redundancy.

### 2.7 FC commands
```bash
# Linux host
systool -c fc_host -v | grep -E "port_name|port_state|speed"
cat /sys/class/fc_host/host*/port_name
lsscsi -g ; multipath -ll
# Switch (Cisco MDS): show flogi database | show fcns database | show zoneset active | show interface counters
# ONTAP
network interface show -data-protocol fcp
fcp adapter show ; fcp initiator show ; lun mapping show
```

## 3. iSCSI (SCSI over TCP/IP)

Uses ordinary Ethernet. Cheaper than FC; performance depends on network design.

- **IQN:** `iqn.1994-05.com.redhat:host1` (iSCSI Qualified Name). Target portal = IP:3260.
- **Sessions & connections**; **MC/S** vs **MPIO** (MPIO is the standard approach; use one session per NIC/path).
- **Authentication:** CHAP (one-way/mutual). **Isolation:** dedicated VLANs/VRFs, ACLs; never share with general traffic.
- **Network design:** two physical networks/VLANs (A/B), no LACP across the storage paths (let multipath balance), **jumbo frames (MTU 9000) end-to-end** (host, switch, array – a single 1500 hop causes fragmentation/black-holes), flow control/PFC only if designed (DCB), TCP offload/TSO on, 25/100 GbE.

```bash
# Linux initiator
iscsiadm -m discovery -t sendtargets -p 10.10.10.10
iscsiadm -m node -T iqn.1992-08.com.netapp:sn.xxx -p 10.10.10.10 --login
iscsiadm -m session -P 3                      # sessions, paths, state
iscsiadm -m node --op update -n node.session.timeo.replacement_timeout -v 5
ping -M do -s 8972 10.10.10.10                # verify jumbo path
```
Tuning ideas: `node.session.cmds_max`, `queue_depth`, `replacement_timeout` (short with multipath so failover is fast).

**iSCSI vs FC cheat table**

| | FC | iSCSI |
|---|---|---|
| Network | Dedicated, lossless | Ethernet/IP (lossy → TCP) |
| Latency | Lowest, predictable | Slightly higher, jitter from TCP |
| Skills/cost | HBAs, FC switches, zoning | Standard NICs/switches, VLANs |
| Routing | FCIP/FCR needed | Routable (not recommended for latency) |
| Typical use | Tier-0/1 DB, large VMware | General, cloud, smaller shops, K8s CSI |

## 4. FCoE (Fibre Channel over Ethernet)
Carries FC frames in Ethernet using **DCB** (PFC for lossless, ETS bandwidth classes, DCBX). Largely legacy; understand for exams but modern designs choose FC or iSCSI/NVMe-oF.

## 5. NVMe over Fabrics (NVMe-oF)

Extends NVMe's queue model across a network. Cuts protocol overhead and CPU, supports hundreds of thousands of IOPS per host port at sub-100 µs added latency.

| Transport | Medium | Notes |
|---|---|---|
| **NVMe/FC** | FC fabric | Same FC switches/zoning; easiest upgrade path (FC-NVMe & FCP coexist on one port) |
| **NVMe/TCP** | Ethernet | No special NICs; huge adoption; slightly higher latency/CPU |
| **NVMe/RoCE v2** | Lossless Ethernet (PFC/ECN) | Lowest latency; needs DCB/ECN tuning |
| NVMe/iWARP, InfiniBand | | Niche |

**Concepts:** NQN (NVMe Qualified Name), subsystem, namespace (≈ LUN), controller, **ANA** (Asymmetric Namespace Access = ALUA for NVMe), native **nvme-multipath**, Discovery Controller / Central Discovery (**CDC**) for auto-zoning/scale.

```bash
nvme discover -t tcp -a 10.10.10.10 -s 4420
nvme connect -t tcp -n nqn.1992-08.com.netapp:sn.xxx -a 10.10.10.10 -s 4420
nvme list-subsys ; nvme list
cat /sys/class/nvme-subsystem/nvme-subsys*/iopolicy    # numa / round-robin / queue-depth
```
**Migration plan (typical):** upgrade array OS + HBA firmware → create NVMe/FC (or TCP) subsystem/namespaces → map → test with fio → move workloads → retire SCSI paths. Check OS/hypervisor support (ESXi 7+/8 NVMe/FC, RHEL 9, etc.) in the vendor interoperability matrix.

## 6. Provisioning flow (end to end, vendor-neutral)

1. Create a **volume/LUN** on the array (size, thin/thick, QoS, snapshot policy).
2. Create an **initiator group** (igroup/host group/host object) containing the host's WWPNs / IQNs / NQNs.
3. **Map** LUN → igroup (assign LUN ID).
4. **Zone** (FC) / configure **VLAN & portals** (iSCSI/NVMe-TCP).
5. **Discover** on the host, set up **multipath**, partition/LVM/filesystem.
6. Configure **monitoring, snapshots, replication**.

## 7. SAN troubleshooting checklist

| Symptom | Typical causes |
|---|---|
| LUN not visible | Zoning missing/wrong fabric, igroup WWPN typo, LUN ID conflict, host needs rescan, target port offline, ALUA/ONTAP "LIF not on owning node" |
| Only half the paths | One fabric zoned, HBA/SFP bad, wrong VLAN, MTU mismatch (iSCSI) |
| Intermittent timeouts | Dirty/bad optics or cables (CRC errors), slow-drain device, ISL congestion, microbursts, MTU/black-hole |
| High latency only on one host | Path imbalance, queue depth too small/large, CPU saturation, non-optimised ALUA path |
| Host hangs on switch reboot | `no_path_retry queue` with all paths down, only one fabric configured |
| Throughput stuck at 1 GbE/8G | Link negotiated down, wrong speed setting, bad SFP |

Always check the physical layer **first**: `show interface counters errors`, SFP DOM (tx/rx power), CRC/`link_failure`/`loss_of_sync`, `ethtool -S`.

## 8. Interview Q&A chain

1. **"Explain FC zoning and why single-initiator zoning."** → Limits RSCNs (state-change notifications), prevents hosts seeing each other, reduces blast radius → "What is smart zoning?"
2. **"iSCSI or FC for a new data centre?"** → Not an ideology question; discuss existing skills/fabrics, latency targets, scale, cost, NVMe roadmap (NVMe/TCP or NVMe/FC), converged networks.
3. **"What is a slow-drain device and how do you find it?"** → BB-credit starvation; port counters (`tx_credit_zero`, `TxWt`), timeouts, FPIN, congestion isolation; fix/replace the device.
4. **"Why dedicate two fabrics?"** → Independent failure/change domains; the "air gap" at fabric level.
5. **"What is ANA/ALUA?"** → Path-state signalling for multi-controller arrays; why non-optimised paths hurt.

## Key takeaways

- FC is lossless/credit-based with WWPNs, FLOGI/PLOGI/PRLI and zoning; iSCSI/NVMe-TCP ride Ethernet and need disciplined network design (MTU, VLAN, two paths).
- NVMe-oF is the future path; NVMe/FC and NVMe/TCP are the practical choices.
- Two independent fabrics, multipath with ALUA/ANA, and physical-layer hygiene prevent most SAN outages.
