# 14 · NetApp ONTAP Day-to-Day Operations and CLI

> **Level:** Intermediate → IC6
> **Goal:** Be fluent in the ONTAP CLI: navigate, inspect health, create/modify objects, perform non-disruptive operations and upgrades.
> Commands target ONTAP 9.x; verify syntax with `?` and the current docs because options change between releases.

---

## 0. Start from zero: how to read and use the ONTAP command line

You don't need to memorise hundreds of commands. ONTAP's CLI has a **grammar**; once you know it, you can discover almost anything yourself.

### 0.1 The grammar: a tree of "nouns", then a "verb"

Commands are organised like folders: the first words name the **thing** (object), the last word is the **action**.

```
volume       show          ← "show me volumes"
volume       create        ← "create a volume"
storage aggregate show     ← "show aggregates" (aggregate lives under 'storage')
network interface show     ← "show LIFs"
snapmirror   show          ← "show replication relationships"
vserver nfs  create        ← "enable NFS on an SVM"
```
Verbs you will meet everywhere: **show** (list/read), **create**, **modify** (change), **delete**, **start/stop**, **rename**.

**Discovery is built in.** Type `?` at any point to list what's possible, or press Tab to autocomplete:
```
cluster1::> volume ?
cluster1::> volume modify ?
```
The prompt `cluster1::>` means you are at the top. You can also "enter" a branch (type `volume` alone) to shorten subsequent commands.

### 0.2 Reading output: `show` with `-fields`

`volume show` prints a default table. To pick exactly the columns you want, use `-fields`:
```
cluster1::> volume show -fields size,used,percent-used,state
vserver  volume       size   used   percent-used  state
svm1     vol_data1    1TB    410GB  40%           online
svm1     vol_logs     200GB  190GB  95%           online     ← this one needs attention
```
Filter with wildcards and conditions: `volume show -percent-used >85`, `volume show -vserver svm1 -volume vol_*`. Use `-instance` to see **everything** about one object.

### 0.3 Privilege levels: a safety catch

Most commands work at the default level. Powerful or risky commands (and many counters) sit behind `set -privilege advanced`. A third level, `diagnostic`, is for NetApp support only. The prompt changes to `cluster1::*>` (advanced) as a visual warning. Return with `set -privilege admin`.

### 0.4 The "first five minutes" routine, explained, not just listed

When something seems wrong, run these in order. Each answers one question:

| Command | Question it answers | What "good" looks like |
|---|---|---|
| `cluster show` | Are all nodes up and in quorum? | Every node `Health: true`, `Eligibility: true` |
| `storage failover show` | Is HA protection active? Is anyone in takeover? | `Takeover Possible: true` |
| `system health alert show` | Does ONTAP already know of a problem? | No alerts |
| `network interface show -is-home false` | Are any LIFs away from their home port? | Empty list (otherwise a link/port failed) |
| `storage aggregate show -fields percent-used` | Is any aggregate nearly full? | All below ~85% |
| `storage disk show -broken` | Any failed disks? | None |
| `snapmirror show -fields lag-time,healthy` | Is replication up to date? | `healthy: true`, small lag |
| `event log show -severity <=warning` | What has the system complained about recently? | Nothing alarming |

### 0.5 A complete beginner workflow: "give a server 1 TB of NFS space"

Here is the whole story, with the *reason* for each step. (Names are examples.)

```
1) Choose WHERE to put it:  storage aggregate show        → pick aggr1_n1 (has free space, on node 1)
2) Create the container:
   volume create -vserver svm1 -volume vol_proj -aggregate aggr1_n1 -size 1TB \
                 -junction-path /proj -policy default
        # volume: the 1 TB thin container; junction-path: where it appears in the SVM's namespace tree
3) Decide WHO may mount it:
   vserver export-policy rule create -vserver svm1 -policyname default \
                 -clientmatch 10.2.0.0/16 -rorule sys -rwrule sys -superuser none
        # export policy = the NFS "guest list"
4) Make sure clients can reach the data:  network interface show -vserver svm1
        # a LIF with the NFS data service must exist and be up
5) Protect it:  volume modify -vserver svm1 -volume vol_proj -snapshot-policy default
6) On the Linux server:  mount -t nfs svm1-lif:/proj /mnt/proj
7) Verify:  volume show -volume vol_proj -fields used ;  df -h /mnt/proj
```
That pattern, **container → access control → network path → protection → verify**, is the same for SAN (volume → LUN → igroup → map → host rescan) and SMB (volume → share → ACLs → AD join).

### 0.6 The core objects, and their typical lifecycle verbs

| Object | Typical commands | Think of it as |
|---|---|---|
| `storage aggregate` | show, create, add-disks | The disk pool (rarely changed day to day) |
| `vserver` (SVM) | create, show, nfs/cifs/iscsi create | A tenant |
| `volume` | create, modify (resize), snapshot, move, efficiency | Your daily unit of work |
| `network interface` | create, modify, migrate, revert | An IP/WWPN address |
| `lun`, `igroup` | create, map | Block volumes and their allowed hosts |
| `snapmirror` | create, initialize, update, break, resync | Replication |
| `qos` | policy-group create | Performance limits |
| `event`, `statistics` | log show, show-periodic | Logs and live counters |

### 0.7 Non-disruptive operations in plain words

Because volumes are *virtual*, ONTAP can rearrange things under a running workload:

- **Volume move:** copies the volume in the background to another aggregate/node, keeps it updated, then does a brief **cutover** (seconds) switching clients over. Used for rebalancing and hardware refresh.
- **LIF migrate:** moves an IP address to another port/node (NAS only).
- **Aggregate relocation:** hands an aggregate to the HA partner (so you can reboot a node for maintenance).
- **Rolling upgrade:** upgrade one node at a time; its partner covers meanwhile.

### 0.8 Safety habits that separate careful engineers from the rest

1. **Read before write:** run the `show` equivalent and understand current state.
2. **Know the irreversible commands:** `storage aggregate add-disks` (can't be undone), `volume delete`, `snapmirror resync` in the wrong direction, `storage failover` forced options, `snapshot restore` (rolls back all newer data).
3. **One change at a time**, with a rollback plan.
4. **Check the effect:** run the health routine after any change.
5. Use **AutoSupport and Active IQ**: they email NetApp your health data and flag known bugs automatically.

---

## 1. CLI basics (reference section)


```
ssh admin@cluster-mgmt-ip
cluster1::>                      # cluster shell (clustershell)
cluster1::> ?                    # list commands at this level
cluster1::> volume ?             # subcommands
cluster1::> volume show -fields size,used,percent-used     # custom columns
cluster1::> set -privilege advanced     # more commands (use with care!), 'set admin' to return
cluster1::> set -showallfields true
cluster1::> rows 0               # disable paging
cluster1::> event log show -severity error
cluster1::> system node run -node node1 -command sysstat -x 1     # nodeshell (7-mode-style) commands
cluster1::> system node systemshell -node node1                    # FreeBSD shell (diag privilege)
```
Tab completion and `-fields ?` are your friends. **Privilege levels:** `admin` < `advanced` < `diagnostic` (diag only on NetApp support request).

## 2. Health check ("first five minutes")

```
cluster show                                 # health, eligibility, epsilon
cluster ring show                            # RDB ring status (should be consistent)
system health status show ; system health alert show
storage failover show                        # takeover possible?
network interface show -is-home false        # LIFs off their home ports?
network port show -link down
storage aggregate show -fields percent-used,state,raidstatus
volume show -state !online                   # any offline volumes?
storage disk show -broken ; storage disk show -container-type spare
snapmirror show -fields state,status,lag-time,healthy
event log show -time >1h -severity <=warning
system node environment sensors show         # power/temp/fans
system service-processor show
```
Use **Active IQ Unified Manager (AIQUM)** and **AutoSupport** (`system node autosupport invoke -node * -type all -message "test"`) to proactively catch issues; **Config Advisor** validates cabling/config.

## 3. Disks and aggregates

```
storage disk show -fields owner,type,rpm,usable-size,container-type
storage aggregate show-spare-disks
storage aggregate create -aggregate aggr1_n1 -node node1 -diskcount 23 -raidtype raid_dp -maxraidsize 24
storage aggregate add-disks -aggregate aggr1_n1 -diskcount 6                     # irreversible! (cannot remove)
storage aggregate modify -aggregate aggr1_n1 -free-space-realloc on              # background free-space reallocation
storage aggregate relocation start -node node1 -destination node2 -aggregate-list aggr1_n1   # non-disruptive ARL
storage aggregate show-status -aggregate aggr1_n1                                # raid group layout
storage aggregate object-store attach ... (FabricPool)
```
**Warnings:** adding disks to an aggregate can't be undone; add in **RAID-group-sized** increments to avoid unbalanced RGs; reallocate (`reallocate start`) after adding a few disks to rebalance.

## 4. SVMs, networking and LIFs

```
vserver create -vserver svm1 -rootvolume svm1_root -aggregate aggr1_n1 -rootvolume-security-style unix
vserver show ; vserver nfs show ; vserver cifs show
network port show ; network port ifgrp create -node node1 -ifgrp a0a -distr-func port -mode multimode_lacp
network port vlan create -node node1 -vlan-name a0a-100
network port broadcast-domain create -broadcast-domain bd_nfs -mtu 9000 -ports node1:a0a-100,node2:a0a-100
network interface create -vserver svm1 -lif nfs_n1 -service-policy default-data-files -home-node node1 -home-port a0a-100 -address 10.1.1.11 -netmask 255.255.255.0
network interface modify -vserver svm1 -lif nfs_n1 -failover-policy broadcast-domain-wide -auto-revert true
network interface migrate -vserver svm1 -lif nfs_n1 -destination-node node2 -destination-port a0a-100
network interface revert *
network route create -vserver svm1 -destination 0.0.0.0/0 -gateway 10.1.1.1
network ping -lif-owner svm1 -lif nfs_n1 -destination 10.1.1.50
network connections active show -vserver svm1
```
- **Service policies** (replaced "roles") define allowed services on a LIF (data-nfs, data-cifs, data-iscsi, management-ssh, intercluster…).
- **Broadcast domain / failover group / IPspace** rules determine where a LIF can fail over.
- **Intercluster LIFs** are required for SnapMirror (`-service-policy default-intercluster`).
- **MTU** must match end-to-end for storage networks.

## 5. Volumes

```
volume create -vserver svm1 -volume vol_data1 -aggregate aggr1_n1 -size 1TB -state online -junction-path /data1 \
   -policy default -security-style unix -space-guarantee none -snapshot-policy default -percent-snapshot-space 5
volume modify -vserver svm1 -volume vol_data1 -size +500GB
volume autosize -vserver svm1 -volume vol_data1 -mode grow -maximum-size 5TB -grow-threshold-percent 85
volume efficiency on -vserver svm1 -volume vol_data1
volume move start -vserver svm1 -volume vol_data1 -destination-aggregate aggr2_n2   # non-disruptive; cutover in seconds
volume move show
volume rename / offline / online / delete (volume delete requires offline; recovery queue keeps it ~12 h: volume recovery-queue show)
volume clone create -vserver svm1 -flexclone clone1 -parent-volume vol_data1 -parent-snapshot snap1
volume clone split start -flexclone clone1
volume show-footprint -volume vol_data1       # where space goes inside the aggregate
volume show-space -volume vol_data1
```
### FlexGroup
```
volume create -vserver svm1 -volume fg_ai -aggr-list aggr1_n1,aggr1_n2,aggr1_n3,aggr1_n4 -aggr-list-multiplier 4 -size 200TB -junction-path /fg_ai
volume show -volume fg_ai* -is-constituent true
```
Use `-aggr-list-multiplier` (constituents per aggregate); do not make constituent too large (>~100 TB) or too many small.

### Qtrees & quotas
```
volume qtree create -vserver svm1 -volume vol_data1 -qtree proj_a -security-style unix
volume quota policy rule create -vserver svm1 -policy-name default -volume vol_data1 -type tree -target proj_a -disk-limit 500GB -threshold 450GB
volume quota on -vserver svm1 -volume vol_data1 ; volume quota report
```

## 6. NAS protocols

### NFS
```
vserver nfs create -vserver svm1 -v3 enabled -v4.1 enabled -v4.1-pnfs enabled
vserver export-policy create -vserver svm1 -policyname eda
vserver export-policy rule create -vserver svm1 -policyname eda -clientmatch 10.2.0.0/16 -rorule sys -rwrule sys -superuser none -protocol nfs
volume modify -vserver svm1 -volume vol_data1 -policy eda
vserver export-policy check-access -vserver svm1 -volume vol_data1 -client-ip 10.2.4.5 -authentication-method sys -protocol nfs3 -access-type read-write
vserver nfs credentials show / export-policy cache flush
```
### SMB/CIFS
```
vserver cifs create -vserver svm1 -cifs-server SVM1 -domain corp.example.com
vserver cifs share create -vserver svm1 -share-name data -path /data1 -share-properties oplocks,browsable,changenotify,continuously-available
vserver cifs share access-control create -vserver svm1 -share data -user-or-group "CORP\\storage-admins" -permission Full_Control
vserver cifs session show ; vserver cifs options show ; vserver cifs security show
vserver name-mapping create -vserver svm1 -direction win-unix -position 1 -pattern "CORP\\(.+)" -replacement "\1"
vserver security file-directory show -vserver svm1 -path /data1
```
Requirements: DNS + AD reachability, **time within 5 minutes of AD (Kerberos)**, LDAP/AD for UID mapping.

## 7. SAN (short; full detail in chapter 16)

```
lun create -vserver svm1 -path /vol/vol_lun/lun1 -size 500GB -ostype linux -space-reserve disabled
igroup create -vserver svm1 -igroup esx01 -protocol fcp -ostype vmware -initiator 21:00:00:24:ff:aa:bb:cc
lun mapping create -vserver svm1 -path /vol/vol_lun/lun1 -igroup esx01 -lun-id 1
lun show -fields path,size,state,mapped,serial-hex ; lun mapping show
```

## 8. Data protection quick reference

```
snapshot policy create -vserver svm1 -policy hourly_keep24 -enabled true -schedule1 hourly -count1 24
snapmirror create -source-path svm1:vol_data1 -destination-path svm_dr:vol_data1_dr -type XDP -policy MirrorAllSnapshots -schedule hourly
snapmirror initialize -destination-path svm_dr:vol_data1_dr
snapmirror show -fields state,status,lag-time,last-transfer-error
```
(See chapter 15 for failover/resync.)

## 9. Security & access

```
security login create -user-or-group-name ops1 -application ssh -authentication-method password -role admin
security login role show ; security login show -vserver cluster1
security certificate show ; security ssl modify ...
security key-manager onboard enable (or external-KMIP)
volume encryption conversion start -volume vol_data1   # NVE; NAE = aggregate-level
cluster date show ; ntp server create -server ntp1 ; dns show
system log / audit: security audit modify -cli on -ontapi on ; vserver audit create ...
multi-admin-verify (security multi-admin-verify modify -enabled true) for destructive ops
```
- **NVE** (volume), **NAE** (aggregate) software encryption; **NSE** self-encrypting drives. **Onboard key manager** vs external **KMIP** (recommended for production).
- Use **role-based access control (RBAC)**, MFA/SSO (SAML), **audit** logs, disable Telnet/HTTP, secure management LIFs.

## 10. Non-disruptive operations (NDO) & upgrades

| Operation | Command / tool | Notes |
|---|---|---|
| **Volume move** | `volume move start` | Baseline + incremental + cutover; < ~tens of seconds pause for SAN; throttle with `-bytes-per-second` |
| **LIF migrate** | `network interface migrate` | NAS only |
| **Aggregate relocation** | `storage aggregate relocation start` | Moves ownership between HA partners; for maintenance |
| **Automated NDU (ANDU)** | `cluster image update -version 9.15.1` | Rolling by HA pair; pre-checks via `cluster image validate`, **Upgrade Advisor** (Active IQ) |
| **Hardware refresh** | Add new HA pair → volume move → remove old nodes (`cluster unjoin`) | Standard tech refresh pattern |
| **Disk firmware / shelf** | Automatic background | |

**Upgrade checklist:** AIQ Upgrade Advisor plan → verify interoperability (IMT: hosts, HBAs, multipath) → clean health (no failed disks, all LIFs home, SnapMirror quiet) → test in non-prod → schedule outside peak → `cluster image validate` → run `update` → monitor `cluster image show-update-progress` → post-check, revert LIFs, run health checks.

## 11. Useful troubleshooting & log commands
```
event log show -message-name *ntap* -time >2h
system node coredump show ; system node autosupport history show
network connections active show ; network tcpdump start -node node1 -port e0e   (pktt equivalent; 9.10+)
statistics show-periodic ; statistics start/stop/show -object ...
vserver services name-service ns-switch show ; dns show ; vserver services name-service dns check
vserver security trace filter create (for access denied) ; vserver security trace trace-result show
volume show -is-constituent true -fields ...
```

## 12. REST API and automation
- ONTAP REST: `https://cluster/api/storage/volumes?name=vol1&fields=space,state` (token or basic auth).
- Ansible `netapp.ontap` collection; Terraform provider `NetApp-Volumes`; Python `netapp-ontap` client; **Trident** (CSI driver for Kubernetes). Design for **idempotent** automation, tagging, naming standards, drift checks.

## 13. Interview Q&A chain

1. **"A volume shows 95% full but the host sees 50% used."** → Snapshots/snap reserve (`volume show-space`), thin LUN vs volume, deleted files held by snapshots, host not issuing UNMAP, autosize settings.
2. **"How do you move a volume with no downtime?"** → `volume move`; describe phases, throttling, cutover, SAN vs NAS behaviour, space needs on target, abort/revert.
3. **"A LIF is not on its home port."** → Link/port failure, failover group, `auto-revert`, `network interface revert`, check MTU/VLAN.
4. **"CIFS access denied for one user."** → DNS/AD/time, Kerberos vs NTLM, share ACL vs NTFS ACL, name mapping, `vserver security trace`, export vs share policy.
5. **"Upgrade ONTAP safely."** → ANDU steps above; what you'd test; rollback story.

## Key takeaways

- Learn the hierarchy and the `show`/`modify`/`create` patterns; use `-fields` to get exactly what you need.
- Know the *non-disruptive* tools (volume move, LIF migrate, ARL, ANDU) cold.
- Always check **health → events → performance** in that order when responding to incidents.
