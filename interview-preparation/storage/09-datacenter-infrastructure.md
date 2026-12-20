# 09 · Data Center Infrastructure for Storage

> **Level:** Beginner → IC6
> **Goal:** Understand the physical and facility layer: racks, power, cooling, cabling, networks, tiers, lifecycle and capacity planning for storage systems.

---

## 0. Start from zero: what is a data center, and what physically happens inside one?

### 0.1 What is a data center?

A **data center** is a building (or a room) purpose-built to keep **many computers running continuously**. It provides four things that an office cannot:

1. **Power**, clean and never interrupted (batteries and generators behind the utility).
2. **Cooling**, because every watt of electricity becomes a watt of heat.
3. **Network**, many redundant high-speed connections inside and to the outside world.
4. **Security and space**, locked, monitored, organised for hundreds of racks.

Storage systems live here. A storage engineer must therefore understand not just disks and software but *the physical world those disks live in*, because most big outages (power, cooling, cabling) are physical.

### 0.2 From the street to a hard drive: a guided tour

```
Utility power ─► Transformer ─► UPS (batteries) ─► PDU (floor-level distribution)
                         ▲                              │
              Generators (diesel) start if utility fails│
                                                        ▼
Building ─► Data hall ─► Row of racks ─► RACK ─► Rack PDU (A and B) ─► Device ─► Drive
```

- **Rack:** a standard steel frame, about 2 m tall, 60 cm wide, where equipment slides in horizontally. Height is measured in **U** (1 U = 4.45 cm). A typical rack is 42 U: you might stack a few 2U servers, a 2U storage controller pair, several 2U disk shelves and two network switches at the top.
- **Aisles:** racks face each other in rows with a **cold aisle** (cool air in the front) and a **hot aisle** (hot exhaust at the rear). Sealing ("containment") stops hot and cold air mixing.
- **Device internals:** a **disk shelf** (a drawer with 24 slots) holds drives, connected by SAS or NVMe cables to the **controllers**, which connect to switches by Ethernet or Fibre Channel.

### 0.3 Power: why everything is doubled

![A/B power chain](assets/19-power-chain-ab.svg)

Every server and storage device has **two power supplies**. One plugs into power feed **A**, the other into feed **B**; A and B come from separate circuits, separate UPSs, ideally separate utility sources. If feed A fails (breaker, maintenance, fire), B alone keeps the device alive.

The catch, and a classic design mistake: **if you load both feeds to 80%, losing A puts 160% on B, and B trips too.** So each feed must be able to carry the *whole* load; plan to use under ~40-50% of each in normal operation.

**Worked example.** A rack holds: 2 controllers (600 W each), 6 shelves (400 W each), 2 switches (200 W each).
Total = 1,200 + 2,400 + 400 = **4,000 W = 4 kW.** Two feeds of 4 kW each would be needed to survive loss of either. Use a 230 V 32 A feed (7.4 kW) per side, derated 80% → 5.9 kW each: fine.

**Chain of power protection:** the **UPS** (batteries) covers the seconds-to-minutes until **diesel generators** start (30-60 seconds). Batteries bridge the gap; generators provide hours or days.

### 0.4 Cooling: why heat is the other half of electricity

Every watt consumed becomes a watt of heat. Rule of thumb: `1 kW ≈ 3,412 BTU/hr`, and 1 "ton" of cooling removes 3.5 kW. A 10 kW rack needs ~3 tons of cooling just for itself.

- If the **inlet** air is too warm (above ~27 °C), drives fail faster and CPUs throttle.
- Newer AI racks draw **40-130 kW** (air cannot remove that heat), so they use liquid cooling: cold plates on the chips or even immersion.
- Blanking panels in empty rack slots and tidy cables are not cosmetic: they stop hot exhaust air circling back to the front.

### 0.5 Cabling in plain terms

| Cable | When used | Why |
|---|---|---|
| **DAC (copper, up to ~5 m)** | Server → switch in same rack | Cheap, no extra transceiver, low power |
| **Fibre (multimode, ≤ ~100-400 m)** | Rack to rack, row to row | Higher speed over longer distance |
| **Fibre (single-mode, km)** | Building to building, site to site | Long reach |
| **SAS cable** | Controller ↔ disk shelf | Carries disk commands |

**Dirty fibre ends and tight bends are the #1 cause of intermittent errors** (CRC errors, link flaps). Label both ends. Keep A and B paths in different colours.

### 0.6 The network inside: leaf-spine

![Leaf-spine](assets/20-leaf-spine.svg)

Older networks were a pyramid (core → aggregation → access) where traffic funnelled through the top. Modern data centres use **leaf-spine**: every "leaf" switch (the ones servers plug into) connects to **every** "spine" switch. Any two servers are always exactly *two hops* apart over many parallel paths.

```
        Spine1   Spine2   Spine3
         │╲ ╱│╲ ╱│╲ ╱│
         │ ╳ │ ╳ │ ╳ │       every leaf connects to every spine
         │╱ ╲│╱ ╲│╱ ╲│
        Leaf1   Leaf2   Leaf3
        servers servers storage
```
**Oversubscription** = total server-facing bandwidth ÷ total uplink bandwidth. 4:1 is fine for general servers; **1:1 (non-blocking)** is required for storage and AI because their traffic arrives in synchronised bursts.

**Separate networks** are usual: the **storage network** (SAN/NAS), the **front-end network** (clients), a **cluster interconnect** (storage nodes talking to each other) and an **out-of-band management network** (always reachable even when production is down).

### 0.7 Tiers: how reliable is "reliable"?

The Uptime Institute classifies data centres by redundancy. Tier III means *any single component can be maintained without shutting anything down* (so a UPS can be serviced live). Tier IV tolerates a single fault with no impact. The difference is hours vs minutes of downtime a year, and enormous cost.

### 0.8 What a storage engineer must be able to do physically

- Read a **rack elevation diagram** and know where a failed disk is (shelf, slot).
- Plan **power (kW), cooling, weight, U-space, switch ports** before ordering.
- Follow a **cabling diagram** exactly; wrong cabling of controller ↔ shelf stacks causes obscure faults.
- Replace failed disks, PSUs and optics safely ("remote hands" often do it, guided by you).
- Know **failure domains** physically: one PDU, one rack, one row, one room, one site.

### 0.9 Why this matters to the software layers

Every protection idea in the guide has a physical meaning: "survive a rack loss" means the copies are in *different racks on different power feeds*; "metro cluster" means two buildings 50 km apart on separate grids with dedicated fibre. If you can picture the building, the designs make sense.

---

## 1. The data center building blocks (reference section)


```
Site (campus)
 └─ Building / Data hall (room, "pod")
     └─ Row (aisle: hot / cold containment)
         └─ Rack (42U–52U)
             └─ Device (server, array controller, shelf, switch)
```

### 1.1 Rack basics
- **U** = 1.75 in (44.45 mm) of vertical space. A 24-drive 2U shelf, a 4U 60-bay HDD shelf, a 2U HA controller pair.
- Typical rack: 42U, 600 mm wide × 1000–1200 mm deep. Heavy storage (60-bay HDD shelf ≈ 45–60 kg each) → check **floor loading** (kg/m² or lb/ft²) and rack rating (static ≈ 1,000+ kg).
- **Weight rule:** heavy shelves at the bottom, switches/ToR near the top; use rails, sliding trays, and a lift. Respect airflow direction (front-to-back vs back-to-front – wrong orientation recirculates hot air).
- **Blanking panels** in empty U to keep cold/hot air separate.

## 2. Power

| Concept | Detail |
|---|---|
| **A/B feeds** | Two independent power paths (A and B), each from a separate UPS/PDU/breaker/utility feed. Every dual-PSU device connects one PSU to A and one to B |
| **Voltage/phase** | 208/230 V single-phase or 400 V three-phase to the rack; 30–60 A circuits |
| **kW per rack** | Traditional 5–10 kW; high-density flash 10–20 kW; **AI/GPU racks 40–130+ kW** (needs liquid cooling) |
| **PDU** | Rack power distribution unit – metered/switched/intelligent |
| **UPS** | Bridges the gap until generators start (seconds–minutes of battery/flywheel) |
| **Generators + ATS** | Long outages (hours/days of diesel). Test regularly under load |
| **PUE** | Power Usage Effectiveness = total facility power ÷ IT power. 1.2–1.5 typical; 1.0 ideal |
| **Inrush current** | Powering a full storage rack all at once can trip breakers → **staggered power-on** |

> **Failure thinking:** Each PSU must be able to carry the **full** load alone (N+1). If A feed is lost, B must not overload; therefore load per feed ≤ ~40–50% in normal operation (80% continuous-load derating on the breaker).

### Power budgeting formula
```
Rack kW = Σ (device typical watts) ; plan to ≤ 80% of breaker rating after A/B failover
BTU/hr = Watts × 3.412 ;  1 ton of cooling = 12,000 BTU/hr ≈ 3.52 kW
```

## 3. Cooling

- **Hot/cold aisle containment:** cold air in the front, hot exhaust to the rear; containment prevents mixing.
- **CRAC/CRAH** units, in-row coolers, free (economiser) cooling, **rear-door heat exchangers**, **direct-to-chip liquid** and **immersion** for GPU racks.
- **ASHRAE recommended inlet temp:** 18–27 °C (64–81 °F); allowable up to 32–35 °C for some classes. **Relative humidity** 20–80% non-condensing (too dry → ESD, too humid → corrosion).
- **Drives are temperature-sensitive:** HDD failure rate rises noticeably above ~40–45 °C drive temp; SSD throttling at high temp. Monitor *drive temps*, not only room temp.
- **Vibration:** many HDDs in one chassis (and loud fans, nearby jackhammers) increase seek errors; vendors specify limits. Don't slam rack doors.

## 4. Cabling and connectivity

| Medium | Distance | Use |
|---|---|---|
| **DAC** (direct-attach copper) | ≤ 3–5 m | In-rack server↔ToR (cheap, low power) |
| **AOC** (active optical) | ≤ 30–100 m | Row-level |
| **MMF** OM3/OM4/OM5 + SR optics | 70–400 m | Rack to row/room |
| **SMF** OS2 + LR optics | 10 km+ | Between buildings/sites |
| **Cat6a** | 100 m | 10 GbE management (copper) |
| **SAS cables (mini-SAS HD)** | ≤ 6–10 m | Controller ↔ disk shelves (multi-path, cabled in **stacks** with top-to-bottom/bottom-to-top loops) |

Good practice: label both ends, colour-code A/B fabrics, bend radius, clean fibre connectors (dirt = #1 cause of CRC errors), **cable management** to not block airflow or prevent hot-swap, **patch panels** for structured cabling, document in DCIM.

**Transceiver form factors:** SFP+ (10G) → SFP28 (25G) → QSFP28 (100G) → QSFP-DD / OSFP (400/800G). FC: SFP+ 16/32G, SFP56 64G.

## 5. Network architecture in the data center

### 5.1 Classic 3-tier vs Leaf–Spine (Clos)
- **Leaf–spine:** every leaf connects to every spine → predictable 2-hop latency, easy scale, ECMP load balancing. Standard for modern DCs and AI back-end fabrics.
- **Oversubscription ratio** (downlink:uplink): general compute 3:1–4:1; storage 1:1–2:1; AI training ~1:1 (non-blocking).

### 5.2 Storage networks
- **Dedicated FC SAN (fabrics A/B)** or **dedicated Ethernet storage VLANs/VRFs** (iSCSI, NVMe/TCP, NFS).
- **Separate networks for:** front-end (client), back-end/cluster interconnect (ONTAP cluster network 25/100 GbE – never share), replication (WAN/DR), management (out-of-band).
- **Lossless Ethernet (RoCE):** PFC + ECN + DCQCN tuning, buffer headroom; misconfiguration → PFC storms/pause deadlocks.
- **Redundancy:** MLAG/vPC, ECMP, dual-homed servers. Test failover quarterly.

### 5.3 Out-of-band management
Separate OOB network (BMC/iDRAC/iLO/BMC, array service processors – ONTAP **SP/BMC**, console servers, PDU, switch mgmt) so you can fix things when production is down.

## 6. Data center tiers (Uptime Institute)

| Tier | Redundancy | Availability | Downtime/yr |
|---|---|---|---|
| I | N, single path | 99.671% | ~28.8 h |
| II | N+1 components | 99.741% | ~22 h |
| III | N+1, concurrently maintainable | 99.982% | ~1.6 h |
| IV | 2N+1, fault tolerant | 99.995% | ~26 min |

*Concurrently maintainable* = any component can be serviced without shutting down IT.

## 7. Placement, failure domains and rack-level design

- Spread an HA pair's two controllers or a cluster's nodes across **different racks/rows/power feeds** where cabling allows (SAS-attached shelves limit this; MetroCluster/stretched designs use fibre).
- **Cluster interconnect cabling** must follow the vendor diagram; mistakes cause hard-to-diagnose issues.
- **Never** place both DR sites on the same power grid, flood zone, or telecom carrier path.
- **Spare parts & logistics:** keep cold spares (drives, PSUs, SFPs, cables); know vendor SLAs (4-hr / NBD parts) and the **"hands" model** (remote hands, smart hands, on-site engineers).

## 8. Lifecycle: install → operate → retire

1. **Design & capacity:** sizing, power/cooling/weight/ports budget, procurement lead times (months for some optics/NICs).
2. **Rack & stack:** physical install, cabling per diagram, label, document.
3. **Initial config:** firmware/OS baselines, ONTAP cluster setup/ Config Advisor check, health/AutoSupport, security hardening.
4. **Burn-in/acceptance:** run fio, failover tests (pull a cable, fail a controller), verify monitoring and alerting before production.
5. **Operate:** firmware updates (non-disruptive), capacity trending, break-fix.
6. **Expand:** add shelves/nodes; rebalance.
7. **Refresh/decommission:** data migration (volume move, SnapMirror, `storage aggregate relocation`), **secure erase** (crypto-erase for SEDs, NIST 800-88), physical destruction certificate, asset records, e-waste.

## 9. Capacity planning (power, space, ports, not just TB)

| Resource | Metric | Trigger |
|---|---|---|
| Usable storage | TiB used, growth/month, snapshot/clone overhead | > 70–80% aggregate used → order |
| IOPS / throughput | p95 vs controller ceiling | > 60–70% sustained |
| Controller CPU / NVRAM | `sysstat`, `node-level utilisation` | > 50% in HA pairs (failover risk) |
| Rack space | free U | |
| Power | kW used vs available per rack/row | |
| Cooling | kW heat load vs capacity | |
| Switch ports/optics | free ports per fabric | |
| Network | link utilisation, ISL congestion | |

Forecast with **trend + business events** (new project, AI cluster), include **procurement lead time + install time**. Rule: "order when you will run out in 6 months".

## 10. Security & compliance (physical + logical)

- Badge/biometric access, mantraps, CCTV, cage/rack locks, escort policy, visitor logs.
- **Encryption at rest** (NSE/NVE/SED drives), **in flight** (IPsec/TLS/Kerberos privacy), key management (KMIP/external KMS).
- Compliance frameworks: ISO 27001, SOC 2, PCI DSS, HIPAA, GDPR/data residency – influence retention, immutability (SnapLock), audit logging.

## 11. Cloud vs on-prem vs hybrid (design discussion)

| Factor | On-prem | Cloud |
|---|---|---|
| Cost model | CapEx + predictable at high utilisation | OpEx; egress & API costs |
| Performance | Controlled latency, specialised hardware | Variable, tiered volumes |
| Control & compliance | Full | Shared responsibility |
| Agility | Procurement lead time | Instant |
| Typical hybrid | Primary on-prem (ONTAP) + SnapMirror/Cloud Volumes ONTAP for DR, FabricPool tiering, cloud burst for analytics |

## 12. Interview Q&A chain

1. **"You're adding a 60-bay HDD shelf to a rack. What do you check?"** → Floor/rack weight rating, U space, power (A/B, inrush, kW), cooling/airflow, SAS cabling stack limits, firmware/OS support, ports on the HBA, labelling.
2. **"Design power for a 15 kW storage rack."** → 2 × 3-phase 400 V feeds, each ≥ 15 kW × (1/0.8) after failover… i.e. each feed sized for the full load at ≤ 80% breaker, PDUs per side, staggered power-up, A/B per PSU.
3. **"A new rack of arrays shows CRC errors on several FC ports."** → Clean/replace optics & fibre, check bend radius, patch panels, SFP DOM power levels, speed mismatch.
4. **"What's the difference between Tier III and Tier IV?"** → Concurrent maintainability vs fault tolerance/2N.
5. **"Why 1:1 oversubscription for storage/AI back-end?"** → Bursty, synchronised many-to-one flows, incast; any drops hurt latency/throughput.

## Key takeaways

- Power (A/B, kW/rack), cooling, weight, cabling and networking are *design inputs*, not afterthoughts.
- Plan capacity in **six dimensions**: TB, IOPS, controller headroom, power/cooling, space, ports.
- Always test failure scenarios before go-live, and document physical topology.
