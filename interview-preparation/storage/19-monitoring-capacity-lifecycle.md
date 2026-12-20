# 19 · Monitoring, Capacity Planning, Security and Lifecycle Operations

> **Level:** Intermediate → IC6
> **Goal:** Run storage as a product: SLOs, monitoring, alerting, capacity forecasting, security hardening, change management and fleet operations.

---

## 0. Start from zero: running storage as a service, not just a pile of hardware

### 0.1 From "it works" to "it keeps working"

Building a storage system is project work. **Running** it for years is a different discipline: disks fail every week, data grows every month, software needs patching, people change things, and attackers look for weak spots. This chapter is about the habits that keep a platform reliable at scale.

### 0.2 SLIs, SLOs: agreeing what "good" means

You cannot manage what you haven't defined. Three terms:

- **SLI (Service Level Indicator):** a measurement. E.g. "% of reads completing in under 2 ms".
- **SLO (Service Level Objective):** the target for that measurement. E.g. "99% of reads under 2 ms, over 30 days."
- **Error budget:** the allowed shortfall. 99.9% available over 30 days permits **43 minutes** of failure. If you have burnt the budget, stop risky changes and invest in reliability.

Typical storage SLOs: availability, latency percentiles per tier, provisioning time, RPO/RTO, capacity runway.

### 0.3 What to monitor, and why

Use the **layers** you learned: for each, ask "what would tell me this is failing *before* users notice?"

| Layer | Early-warning signals |
|---|---|
| Service | p99 latency, errors, throughput per volume |
| Array | Node CPU, back-to-back CPs, aggregate % used, thin-provisioning overcommit |
| Hardware | Failed/failing disks, SSD wear, temperature, PSU/fan status |
| Network | CRC errors, discards, link flaps, ISL utilisation |
| Protection | Snapshot success, SnapMirror lag, backup success, *date of last restore test* |
| Capacity | Days until full, growth per tenant |
| Security | Failed logins, config changes, ransomware alerts |

**Good alerts** are about symptoms someone must act on ("SnapMirror lag > 2× schedule", "aggregate > 85%"), carry a link to a runbook, and are rare. **Bad alerts** are noisy raw counters that people learn to ignore (alert fatigue).

### 0.4 Capacity planning: a worked example

You have 400 TB usable, 280 TB used (70%). Growth over the last 6 months averaged 4 TB/month, but a new AI project will add 20 TB/month starting next quarter.

```
Free now:                 120 TB
Normal growth:            4 TB/month   → 30 months of runway if nothing changed
With AI project:          24 TB/month  → 120 ÷ 24 = 5 months of runway
Procurement lead time:    3 months (order → racked → usable)
Safety rule:              start ordering when runway ≤ lead time + 3 months → ORDER NOW.
```
Capacity has more than one dimension; check them all: **TB, IOPS, controller CPU, rack space, power/cooling (kW), switch ports**. Running out of *any* blocks growth.

### 0.5 Security basics a storage admin owns

- **Least privilege** (RBAC): nobody gets more rights than they need; admins use named accounts with MFA, not shared passwords.
- **Separate duties:** the people who can delete backups should not be the same account that runs production.
- **Encryption:** at rest (self-encrypting drives, volume/aggregate encryption with an external key manager) and in flight (SMB encryption, Kerberos privacy, IPsec/TLS for replication).
- **Immutability:** locked snapshots and WORM for ransomware and compliance.
- **Patching:** track vendor security advisories; keep firmware and OS within supported versions; test first.
- **Audit:** log administrator actions and file access to a central place.
- **Secure disposal:** crypto-erase or sanitise drives before they leave your control.

### 0.6 Change management in one paragraph

Most incidents are caused by *changes*. Good practice: classify changes (routine pre-approved vs risky needing review), always have a **rollback plan**, schedule risky work in windows with the right people on hand, change one thing at a time, verify after, and keep a record. After any incident, hold a **blameless review**: what happened, why did our safeguards miss it, what will we change? Turn the answers into alerts, automation or runbooks.

### 0.7 Running many systems: standardise and automate

At 40 clusters you cannot hand-craft each. Fleet practice: **few hardware models**, **standard builds** created by code (Ansible/Terraform, ONTAP REST API), **central telemetry**, **staged rollouts** (test cluster → 10% → 50% → all with health gates), automatic ticketing for disk failures, and **blast-radius limits** (cap cluster size/tenants so one failure cannot take down everything).

### 0.8 The life of a system

Plan → install → burn-in and failure tests → operate (patch, monitor, grow) → refresh before end-of-support → migrate data non-disruptively → securely wipe and decommission. Skipping the last steps leaves forgotten, unpatched, unmonitored boxes holding data.

---

## 1. Define SLIs / SLOs for storage (reference section)


| SLI | Example SLO |
|---|---|
| **Availability** | 99.99% of 5-min windows with successful I/O |
| **Latency** | p99 read < 2 ms, p99 write < 3 ms (per tier) |
| **Durability** | No data loss; verified restore tests monthly |
| **Provisioning time** | New volume within 15 min via API |
| **Recovery** | RPO ≤ 15 min, RTO ≤ 1 h (tiered) |
| **Capacity runway** | ≥ 6 months at all times (incl. procurement lead time) |
| **Change failure rate** | < 5% of changes cause incident |

Error budgets drive tradeoffs: if latency SLO is burned, freeze risky changes and invest in reliability.

## 2. What to monitor (golden signals for storage)

| Layer | Metrics |
|---|---|
| **Service** | Latency (p50/p95/p99) per volume/LUN/share, IOPS, throughput, errors, queue depth |
| **Array** | Node CPU, NVRAM/CP health, cache hit rates, aggregate/volume %used, snapshot %used, thin overcommit ratio, efficiency ratios |
| **Hardware** | Disk failures/spares, SSD wear %, temperatures, PSU/fan, battery/NVRAM status, SFP power |
| **Network/fabric** | Port errors (CRC), discards, link flaps, ISL utilisation, BB credit stalls (FC), PFC/ECN counters (RoCE) |
| **Data protection** | Snapshot success, SnapMirror lag/healthy, backup success & duration, last restore test date |
| **Security** | Admin logins, failed auth, config changes, ARP alerts, encryption status, certificate expiry |
| **Capacity** | Used/forecast, days-to-full, growth rate per tenant/app |
| **Facility** | Rack kW, inlet temperature |

**Alerting principles:** alert on **symptoms with action** (latency SLO, snapmirror lag > 2× RPO, aggregate > 85%) rather than every counter; use severity tiers, deduplicate, route to owners with runbook links; avoid alert fatigue.

**Tools:** vendor (AIQUM, Data Infrastructure Insights, Unisphere, Pure1, Ceph dashboard), open-source (**Prometheus + Grafana + NetApp Harvest/ceph-exporter/node_exporter**), SNMP traps/Syslog/EMS → SIEM, AutoSupport/“call-home”.

## 3. Capacity management

### 3.1 Forecast model
```
days_to_full = (usable_free) / (net growth per day)
Net growth = new data + snapshot churn + replication (dest) − deletions − efficiency
```
- Use **linear regression/seasonal models** (e.g. Holt-Winters; Prometheus `predict_linear(aggr_used[30d], 86400*180)`).
- Layer **known events** (AI project, acquisition) on top of the trend.
- Include **N+1 / failure reserve**: ability to lose a node/rack and still have capacity & performance (e.g. Ceph: capacity so that after one host fails utilisation stays < 85%).

### 3.2 Chargeback / showback
Tag volumes by owner/app, report TB, IOPS, snapshots; incentivise cleanup (cold data, test clones). Consider **tiered service catalogues**: Platinum (all-flash NVMe, sync DR), Gold (flash, async DR), Silver (capacity flash), Bronze (HDD/object) with clear SLOs and costs.

### 3.3 Reclaiming space
- Delete orphan clones/snapshots, expired test volumes (naming + TTL tags).
- Enable **autosize/autodelete**, **UNMAP**, dedupe/compression, tier cold data (FabricPool/object lifecycle), enforce quotas.
- Detect **zombie VMs/PVCs** (Kubernetes PVs with Retain policy), unused LUN mappings.

## 4. Security hardening checklist

- **Identity & access:** RBAC (least privilege), SSO/MFA, separate break-glass accounts, session timeouts, no shared admin; **Multi-admin verification** for destructive operations.
- **Network:** management on isolated OOB VLAN, disable Telnet/HTTP/RSH, TLS 1.2+, SSH keys, firewall policies per LIF, restrict intercluster/replication ports, segmentation of storage VLANs.
- **Data protection:** encryption at rest (SED/NVE/NAE) with external KMS, in-flight encryption (SMB encryption, NFS krb5p, IPsec, TLS for SnapMirror/S3), certificate lifecycle.
- **Ransomware:** immutable snapshots, ARP, vaulted offline copies, backup credential separation.
- **Patch management:** track CVEs (vendor advisories), firmware baselines, **N-1 version** policy, test in non-prod.
- **Audit & compliance:** audit logging to SIEM, file access auditing (SMB/NFS), retention policies (SnapLock), data classification, secure disposal (crypto-erase, NIST 800-88).
- **Supply chain / physical:** access control, chain-of-custody for drives.

## 5. Change management & runbooks

- **Standard changes** (pre-approved, automated): create volume, resize, add export rule. **Normal changes**: upgrades, cabling, firmware — need CAB approval, rollback plan, maintenance window, comms.
- Write **runbooks** (symptom → check → action → escalation) for the top 20 alerts; practise them (game days).
- **Post-incident reviews** (blameless): timeline, contributing factors, detection gaps, action items with owners/dates; feed back into monitoring & automation.
- **Infrastructure as Code:** Ansible/Terraform/GitOps for ONTAP/Ceph objects with code review; drift detection; golden configs.

## 6. Fleet-scale operations (IC6 topics)

| Topic | Practice |
|---|---|
| **Standardisation** | Few hardware models, standard rack/cabling/naming, automated build pipelines (zero-touch where possible) |
| **Telemetry at scale** | Centralised metrics; per-cluster, per-tenant dashboards; anomaly detection; fleet-wide config compliance |
| **Staged rollouts** | Canary clusters → 10% → 50% → 100%, automated health gates, abort criteria |
| **Firmware/OS upgrades** | Rolling, non-disruptive; schedule by tiers; compat matrix; automated pre/post checks |
| **Failure handling** | Auto-ticketing for disk failures, parts logistics, RMA, automated drain/rebalance |
| **Blast-radius control** | Failure domain limits (cluster size, tenant quotas), per-cluster tenancy caps, cell-based architecture |
| **Cost & sustainability** | Power/TB, refresh cycles (5–7 yrs), data reduction guarantees, decommission pipeline |
| **Vendor management** | Support contracts, TAM, escalations, roadmaps, EOS/EOL tracking, multi-vendor strategy |

## 7. Lifecycle: hardware refresh playbook (ONTAP example)
1. Inventory & health baseline (AIQ wellness), license check, EOL dates.
2. New HA pair racked, cabled, joined to cluster (cluster expansion) – or new cluster + SnapMirror.
3. Validate networking, FC/iSCSI paths, QoS and policies.
4. Move data: `volume move`, `snapmirror` + cutover, LUN `lun move` for SAN; NAS LIF migration; SVM migrate (**SVM migrate** in newer ONTAP).
5. Verify hosts/paths, performance baselines.
6. Evacuate old nodes: remove aggregates (offline/destroy), `cluster remove-node`/`unjoin`, **secure erase disks** (`storage encryption disk sanitize` or `disk sanitize`), power off, certificate of destruction/recycle.
7. Update CMDB, monitoring, documentation, licences, support entitlements.

## 8. Interview Q&A chain

1. **"What SLOs would you set for a shared NFS platform?"** → Latency percentile per tier, availability, provisioning time, RPO/RTO, capacity runway; measure from client-side synthetic probes *and* array counters.
2. **"Design alerting so we don't get paged for noise."** → Symptom-based, burn-rate alerts, severity routing, runbook links, suppress during maintenance, review monthly.
3. **"How do you keep 40 clusters consistent?"** → IaC, config baselines/compliance checks, staged upgrades, golden images, telemetry dashboards.
4. **"We have 6 weeks of runway and the order takes 12 weeks."** → Immediate mitigation (reclaim, tier, quota, migrate), expedite procurement, temporary cloud tiering, stop new onboarding, root-cause forecasting miss.
5. **"Secure decommissioning?"** → Data migrated & verified, crypto-erase/sanitize, drive destruction records, remove from monitoring/DNS/licensing.

## Key takeaways

- Run storage with **SLOs**, not just alarms; alert on symptoms and runway.
- Capacity = TB + IOPS + CPU + power + ports, with **lead time** built in.
- Security (RBAC, MAV, encryption, immutability, patching) and **repeatable fleet operations** distinguish IC6 from IC4.
