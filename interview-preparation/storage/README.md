# Storage for SRE / Platform / Storage Engineers: Zero to IC6

A complete, end-to-end storage guide: from "what is a LUN?" to designing multi-site, zero-RPO, AI-scale platforms. It covers data center infrastructure, on-prem storage concepts and internals, SAN/NAS/object protocols, **NetApp ONTAP** in depth, AI/HPC storage, operations, and interview preparation.

> Companion to the **Linux interview preparation guide** (`interview-preparation/Linux`). Read Linux chapters 03 (filesystems), 11 (storage & I/O) and 12 (networking) alongside this guide.

## How to use this guide

| If you are… | Do this |
|---|---|
| **Starting from zero** | Read chapters 01 → 09 in order, do the labs in chapter 23 |
| **Experienced, targeting IC5/IC6** | Skim 01–09, study 10–17 (NetApp & protection) closely, then 18–22 |
| **Want the big picture / senior level** | Read 24 (how components depend on and affect each other) after 01-13 |
| **Interviewing this week** | 21 (design scenarios), 22 (question bank), 23 (cheat sheet), then the "Interview Q&A" section of each chapter |

Every chapter (01-20) opens with a **"Start from zero"** section for someone who knows nothing: what the thing is, why it exists, how it works step by step, with analogies, worked numbers and diagrams. After that come the reference sections: details → commands → failure modes → interviewer follow-up chains → weak-vs-strong answers → key takeaways. The question bank (chapter 22) ends with fully worked model answers.

## Table of contents

### Part 1 · Foundations
| # | Chapter | You will learn |
|---|---|---|
| 01 | [What is storage?](01-what-is-storage.md) | Block/file/object, I/O path, vocabulary, latency numbers, workload thinking |
| 02 | [Media: HDD, SSD, NVMe](02-media-hdd-ssd-nvme.md) | How each medium works, wear, GC, DWPD, SMART/NVMe health |
| 03 | [RAID & erasure coding](03-raid-and-erasure-coding.md) | Parity, write penalty, rebuild risk, EC, failure domains, mdadm |
| 04 | [Filesystems, LVM, multipath](04-filesystems-and-volume-management.md) | Journaling vs COW, LVM, dm-multipath/ALUA, resizing LUNs |
| 05 | [Performance engineering](05-performance-iops-latency-throughput.md) | IOPS/QD/latency math, fio, iostat, sizing, HA headroom |

### Part 2 · Protocols and platforms
| # | Chapter | You will learn |
|---|---|---|
| 06 | [SAN: FC, iSCSI, NVMe-oF](06-block-san-fc-iscsi-nvmeof.md) | Zoning, FLOGI/PLOGI, BB credits, MTU, NVMe/FC/TCP/RoCE |
| 07 | [NAS: NFS & SMB](07-nas-nfs-smb.md) | Versions, locking, mount options, Kerberos, multiprotocol, runbook |
| 08 | [Object storage & Ceph](08-object-storage-s3-ceph.md) | S3 semantics, CRUSH, PGs, StorageGRID, FabricPool |
| 09 | [Data center infrastructure](09-datacenter-infrastructure.md) | Racks, A/B power, cooling, cabling, leaf-spine, tiers, lifecycle |

### Part 3 · Efficiency and protection
| # | Chapter | You will learn |
|---|---|---|
| 10 | [Efficiency & tiering](10-efficiency-thin-dedupe-compression-tiering.md) | Thin provisioning, dedupe, compression, FabricPool, capacity math |
| 11 | [Snapshots, clones, backup](11-snapshots-clones-backup.md) | ROW vs COW, 3-2-1-1-0, ransomware resilience |
| 12 | [HA, replication, DR](12-replication-dr-ha.md) | RPO/RTO, sync/async, quorum, failover/failback |

### Part 4 · NetApp ONTAP
| # | Chapter | You will learn |
|---|---|---|
| 13 | [ONTAP architecture](13-netapp-ontap-architecture.md) | Cluster/HA/aggregate/SVM/volume/LIF, **WAFL, NVRAM, CP** |
| 14 | [ONTAP CLI & operations](14-netapp-ontap-cli-operations.md) | Health checks, aggregates, volumes, NAS/SAN, NDO, upgrades |
| 15 | [SnapMirror, MetroCluster, SnapLock](15-netapp-data-protection-snapmirror-metrocluster.md) | DR runbooks, vaulting, MetroCluster, Active Sync, tamperproof |
| 16 | [Provisioning recipes](16-netapp-san-nas-provisioning-recipes.md) | FC/iSCSI/NVMe, NFS/SMB, VMware, databases, Trident/K8s, QoS |
| 17 | [Performance & troubleshooting](17-netapp-performance-troubleshooting.md) | Latency centers, CP analysis, playbooks, AIQUM |

### Part 5 · Scale, operations, interviews
| # | Chapter | You will learn |
|---|---|---|
| 18 | [AI / HPC storage](18-ai-hpc-storage.md) | Parallel FS, GPUDirect Storage, checkpoint sizing, fabrics |
| 19 | [Monitoring, capacity, security, fleet ops](19-monitoring-capacity-lifecycle.md) | SLOs, alerting, forecasting, hardening, refresh |
| 20 | [Troubleshooting methodology](20-troubleshooting-methodology.md) | Layered method, kernel messages, dangerous actions |
| 21 | [IC6 design scenarios](21-design-scenarios-ic6.md) | 8 design/incident scenarios incl. a mock transcript |
| 22 | [Question bank](22-interview-question-bank.md) | 105 questions with levels and answer hints |
| 23 | [Study plan, labs, cheat sheet](23-study-plan-and-cheat-sheet.md) | 12-week plan, lab setups, formulas, checklists |
| 24 | [How it all fits together](24-how-it-all-fits-together.md) | **Dependencies, hidden couplings, feedback loops, failure chains, change-impact checklist** |

`assets/` holds 30 diagrams (SVG). `storage-sre-guide.html` is a single-file reading version; `Storage-for-SRE-interviews.pdf` is the printable edition.

## Level guide

| Level | What good looks like |
|---|---|
| **IC3–IC4** | Correct definitions, follows runbooks, runs the CLI, reads graphs |
| **IC5** | Explains *why*, isolates problems alone, sizes systems with numbers |
| **IC6** | Frames trade-offs, designs for failure and growth, runs fleets, leads incidents, mentors |

## Accuracy note

ONTAP commands, limits and feature names change between releases (for example, product names such as BlueXP and Cloud Insights are being renamed). Treat numbers and syntax as strong starting points and **confirm against the documentation for your version** (docs.netapp.com, Hardware Universe, Interoperability Matrix Tool) before acting in production.
