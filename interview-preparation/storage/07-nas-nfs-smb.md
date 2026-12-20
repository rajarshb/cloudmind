# 07 · File Storage: NFS, SMB/CIFS and NAS Design

> **Level:** Intermediate → IC6
> **Goal:** Know how NFS and SMB really work (state, locking, caching, security), how to mount/tune them, and how to diagnose NAS problems.

---

## 0. Start from zero: what is a NAS, and how do NFS and SMB let many computers share files?

### 0.1 The problem

With a SAN (chapter 06) each server receives a raw disk (LUN) and puts its own filesystem on it. That is perfect for a database but useless for sharing: two servers must **never** write to the same ordinary filesystem on one LUN (each thinks it owns it; they'll corrupt each other).

Yet people need to share: 50 engineers working in one project folder, 200 web servers reading the same images, a department keeping documents. The solution is to put the **filesystem on the storage server** and let clients *ask it* for files. That server is a **NAS (Network Attached Storage)** and the "ask" protocols are **NFS** (Unix/Linux) and **SMB/CIFS** (Windows).

```
SAN:  client owns the filesystem      → asks the array for "block 1000"
NAS:  server owns the filesystem      → client asks "read file /proj/a.c, bytes 0-4095"
```
Because one machine (the NAS) owns the filesystem, it can keep everything consistent and handle **locking** (who may change a file right now).

### 0.2 What actually travels: file operations instead of block reads

A NAS client sends small remote procedure calls (RPCs) such as:

| Operation | Meaning |
|---|---|
| `LOOKUP dir, "name"` | "Find the item called name inside this directory" |
| `GETATTR` | "What are its size, permissions, modification time?" |
| `READ file, offset, count` | "Give me count bytes starting at offset" |
| `WRITE file, offset, data` | "Store this" |
| `CREATE / REMOVE / RENAME / READDIR` | Obvious |

### 0.3 Worked example: what `cat /mnt/data/projects/a.c` does over NFS

(`/mnt/data` is a mount of `nas01:/vol1`.)

```
1. mount time: client asks the NAS for the "file handle" of /vol1 (an opaque ID, like a coat-check ticket).
2. LOOKUP(handle_of_root, "projects")  →  handle of projects
3. LOOKUP(handle_of_projects, "a.c")   →  handle of a.c
4. GETATTR(handle of a.c)              →  size 18,000 B, perms ok
5. READ(handle, offset 0, count 18,000)→ data (split into 1 MB chunks if larger)
6. Client caches the data and attributes, so a second cat avoids most of this.
```
Notice: **4-5 round trips to the network before you see a byte.** Each round trip costs, say, 0.2 ms. Reading 10,000 small files this way costs 10,000 × 5 × 0.2 ms = **10 seconds of pure waiting**, even though the data is tiny. That's why **small-file and metadata-heavy workloads are the weakness of NAS**, while big sequential reads are fine.

![NFS read walk](assets/13-nfs-read-walk.svg)

### 0.4 What is a "file handle" and what is `Stale file handle`?

The handle is how the NAS identifies a file **without using the name**. It is built from the file's inode number plus a generation number. If the file is deleted (or the volume is restored/changed) while a client still holds the old handle, the NAS replies "I don't know that handle": **`ESTALE`: Stale file handle**. The cure is to remount or reopen: the old handle is dead.

### 0.5 Statelessness vs state, and why NFS versions differ

- **NFSv3** is *stateless*: each request carries everything needed, the server remembers nothing about clients. This makes crash recovery trivially simple (the server reboots; clients just retry) but means locking must be handled by *separate* side-protocols.
- **NFSv4** is *stateful*: the server tracks open files and locks using **leases** (a lease is a promise that expires unless the client renews it, like a library loan). One TCP port (2049), built-in locking, better security (Kerberos), ACLs, and **sessions** in v4.1 (including **pNFS**, parallel NFS, which sends data to many servers at once). After a server restart there's a **grace period** (~90 s) during which clients reclaim their locks, and new lock requests wait; applications appear to "hang" briefly.

### 0.6 Who are you? (identity and permissions)

NFS (classic `AUTH_SYS`) trusts the client's claim: "I'm user ID 1001." The NAS doesn't verify the person, only the number. That's why numbers (UID/GID) must **match across systems**; if Alice is 1001 on one Linux box and 1002 on another, she gets someone else's files. Fixes: central directory (LDAP/AD) or **Kerberos** (real cryptographic proof).

**Root squash:** the root user (UID 0) on a client is mapped to "nobody" on the server, so someone with root on their own laptop can't become root over your data. Keep it on unless needed.

SMB identifies people by Windows **SIDs** and uses **Active Directory + Kerberos**, with two layers of permission: the **share** permission ("who can open this share?") and the **NTFS ACL** on the files ("what can they do inside?"). The effective right is the stricter of the two.

### 0.7 Caching and "close-to-open" consistency

Asking the server every time is slow, so clients **cache** file data and attributes. The risk is staleness if someone else changes the file. NFS uses a deliberate compromise called **close-to-open consistency**: *when a client opens a file, it checks with the server; when it closes a file, it flushes its changes.* So Bob will see Alice's changes if Alice closed the file before Bob opened it. It does **not** guarantee Bob sees changes while both have it open, which is why shared databases on NFS need careful setup.

### 0.8 Hard vs soft mounts (a reliability decision)

If the NAS stops responding:
- **hard mount:** the client keeps retrying forever; the application hangs (but no data is lost). Recovers automatically when the NAS returns. **Use this for anything that writes.**
- **soft mount:** after N retries, return an error to the application. Faster failure but can corrupt data (the app thinks the write failed or, worse, assumes success).

### 0.9 Why scale-out NAS exists

One NAS controller has limits on CPU and metadata operations. **Scale-out NAS** (NetApp FlexGroup, PowerScale, parallel filesystems) spreads one namespace over many nodes so total throughput and file counts grow by adding nodes, like adding checkout lanes.

### 0.10 Choosing between SAN and NAS in one table

| Need | Pick |
|---|---|
| Database / VM disk needing the lowest latency | **Block (SAN)** |
| Many users/servers share the same files | **File (NAS)** |
| Windows home folders / departmental shares | **SMB** |
| Linux compute clusters, EDA, build farms | **NFS** |
| Massive unstructured data | **Object** (chapter 08) |

---

## 1. NAS in one paragraph (reference section)


A NAS server owns the filesystem and exports it to many clients over the network. Clients send **file operations** (LOOKUP, READ, WRITE, GETATTR…) instead of block reads. That moves metadata, locking and permissions to the server, which enables sharing but makes **metadata performance and server CPU** first-class concerns.

## 2. NFS

### 2.1 Versions

| Version | Key traits |
|---|---|
| **NFSv3** | Stateless server, separate daemons (mountd, lockd/NLM, statd), UDP/TCP, many ports, UID/GID trust (AUTH_SYS), 64-bit sizes |
| **NFSv4.0** | Stateful, **single port 2049**, built-in locking (leases), ACLs, name-based identities (`user@domain`), Kerberos (RPCSEC_GSS), delegations, compound ops |
| **NFSv4.1** | **Sessions**, **pNFS** (parallel NFS: metadata server + direct data paths), trunking, better recovery. Preferred modern baseline |
| **NFSv4.2** | Server-side copy, sparse files, labelled NFS (SELinux), `READ_PLUS` |

### 2.2 How a read works (v3 mental model)
`mount` → **MOUNT** RPC returns the **file handle** of the export root → client `LOOKUP`s each path component → `GETATTR` (cache validation) → `READ` with offset/count. File handles are opaque IDs, which is why a stale handle (`ESTALE`) occurs if the file/inode is deleted or the export moves.

### 2.3 Exports and security (server side, generic)
```
# Linux /etc/exports
/data  10.1.0.0/16(rw,sync,no_root_squash,sec=sys)  *.corp(ro,sec=krb5p)
```
- **root squash:** maps client root (uid 0) → `nobody`. Keep it **on** unless a workload really needs root (e.g. VMware datastore uses `no_root_squash`/superuser).
- **Authentication flavours:** `sys` (trust UIDs – weak), `krb5` (auth), `krb5i` (integrity), `krb5p` (privacy/encryption).
- **Export policies/rules** (ONTAP) gate client IP, protocol, superuser, RO/RW.

### 2.3 Client mount (Linux) and the options that matter
```bash
mount -t nfs4 -o vers=4.1,hard,rsize=1048576,wsize=1048576,tcp,noatime,nconnect=8,timeo=600,retrans=2 \
      nas01:/vol/data /mnt/data
nfsstat -m                          # effective options
```

| Option | Meaning / guidance |
|---|---|
| `hard` vs `soft` | **hard**: retry forever (process blocks if NAS is down, no data loss). **soft**: return error after retries (can corrupt data silently). Use `hard` for writes |
| `timeo`, `retrans` | Timeouts (tenths of a second) / retries before "server not responding" |
| `rsize`/`wsize` | Max I/O size per RPC (typically 1 MiB) |
| `nconnect=N` | Multiple TCP connections per mount → big throughput boost on 25/100 GbE (kernel ≥ 5.3) |
| `noatime` | Avoids a metadata write per read |
| `actimeo` / `noac` | Attribute-cache lifetime. Tight values for multi-writer sharing, higher perf if relaxed |
| `lookupcache`, `nocto` | Cache semantics (**close-to-open consistency** = flush on close, revalidate on open) |
| `nolock` | Disable NLM locking (v3) – only for single-client cases |

### 2.4 NFS locking & state
- v3: separate NLM/NSM (lockd/statd) → recovery after client reboot needs the **grace period**.
- v4: server grants **leases** (typically 90 s); clients renew. After a server restart, a **grace period** lets clients reclaim locks. During grace, new locks are denied → apps appear to hang.
- **Delegations:** the server lets a client cache a file aggressively; recalled when someone else opens it.

### 2.5 pNFS, nconnect, session trunking
pNFS splits metadata and data so clients read from multiple storage nodes (e.g. FlexGroups, scale-out NAS). `nconnect` is the simpler way to scale single-mount bandwidth.

## 3. SMB (CIFS)

| Version | Traits |
|---|---|
| SMB 1 (CIFS) | Obsolete/insecure (EternalBlue). **Disable** |
| SMB 2.x | Chatty-reduced, pipelining, durable handles |
| **SMB 3.0/3.1.1** | **Encryption (AES-GCM)**, **Multichannel**, **Transparent failover**, **Continuously Available (CA) shares**, **SMB Direct (RDMA)**, scale-out file server, pre-auth integrity |

- **Authentication:** Kerberos (preferred, needs AD & DNS & time sync) or NTLMv2 (fallback). SMB signing/encryption enforced via policy.
- **Permissions:** two layers – **share permissions** and **NTFS ACLs**; effective = most restrictive. Identity = SID.
- **Oplocks / leases:** client caching of file data; broken when another client opens.
- **Use cases:** Windows file shares, user profiles, MS SQL/Hyper-V (SMB3 CA shares), Linux via `cifs-utils`.

```bash
mount -t cifs //nas01/share /mnt/share -o vers=3.1.1,sec=krb5,multichannel,seal,uid=1000
smbstatus ; smbclient -L nas01 -k
```

## 4. Multiprotocol (NFS + SMB) access

The hard problem: mapping **POSIX UID/GID + mode bits** (NFS) onto **SIDs + NTFS ACLs** (SMB).
- **Security style** (ONTAP): `unix`, `ntfs`, `mixed` per volume/qtree. Pick one per dataset; avoid `mixed`.
- **Name mapping:** Windows user ↔ UNIX user via LDAP/AD attributes (`uidNumber`, `gidNumber`) or name-mapping rules.
- Failure signature: "access denied" on one protocol only → check effective security style + name mapping + export policy + share ACL.

## 5. Scale-out NAS

Single-namespace across many nodes (NetApp **FlexGroup**, Dell PowerScale/Isilon OneFS, Qumulo, VAST, Lustre/GPFS/Weka for HPC). Points to discuss:
- How is the **namespace** distributed (hash by name, constituents, metadata servers)?
- **Metadata hot spots** (single huge directory, millions of small files).
- Rebalancing, failure domain size, protocol coverage.

## 6. Performance model for NAS

Cost = (bandwidth) + **(number of metadata ops)**. Small-file workloads (compilers, EDA, git, `ls -l` on 1 M files, containers unpacking layers) are limited by **ops/s and latency per RPC**, not by MB/s.

- Reduce round trips: larger `rsize/wsize`, `actimeo`, `nconnect`, directory caching, readdirplus, `noatime`.
- Avoid `ls -l`/`find` on giant directories; shard directories (e.g. `a/b/c/file`).
- Verify NIC offloads, MTU, no packet loss (TCP retransmits crater NFS).
- Watch **NFS RTT** and **exe time**: `nfsiostat`; kernel `mountstats`.

## 7. Troubleshooting runbook

| Symptom | Checks |
|---|---|
| `mount.nfs: Permission denied` | Export policy/client IP, root squash, `showmount -e`, firewall, Kerberos ticket (`klist`), reverse DNS |
| `Stale file handle` | File/inode replaced, volume restored/failed over without preserving fsid, snapshot revert → remount |
| `server not responding, still trying` | Network path/MTU, NAS down/failover, hard-mount blocked; `rpcinfo -p`, `tcpdump`, `nfsstat -rc` (retrans) |
| Hangs in `D` state | Process blocked on NFS I/O (`cat /proc/PID/stack`, `echo w > /proc/sysrq-trigger`). `umount -f`/`-l` as last resort |
| Slow `ls`/builds | Metadata storm, giant dirs, cold attribute cache, many-file workload → measure ops/s |
| Locks not released | Client crash, lease/grace, orphaned `lockd`; clear locks on server |
| UID/GID mismatch | `idmapd`/`nfsidmap`, `nfs4_disable_idmapping`, domain mismatch (`user@domain`) |
| Windows "access denied" | Kerberos/DNS/clock, SMB signing/encryption settings, share vs NTFS ACLs, name mapping |

```bash
nfsstat -c ; nfsstat -s            # retrans, badcalls
rpcdebug -m nfs -s all             # kernel debug (noisy!)
tcpdump -i bond0 -s 0 -w nfs.pcap host nas01 and port 2049      # then Wireshark: filter nfs
ss -tin dst nas01:2049             # retransmits, cwnd, rtt
```

## 8. Interview Q&A chain

1. **"NFSv3 vs NFSv4?"** → Statefulness, locking, ports, security, sessions, pNFS → "Why does a v4 server restart cause a pause?" (grace period/lease reclamation).
2. **"hard vs soft mount?"** → Data integrity vs liveness. Production writers = hard (with `intr`-style kill ability via signals on modern kernels).
3. **"Why is `ls -l` slow on NFS?"** → READDIR + one GETATTR per entry (READDIRPLUS reduces) and attribute-cache misses; huge directories.
4. **"What is close-to-open consistency?"** → Flush on close, revalidate on open: guarantee between sequential open/close pairs, not between concurrent readers.
5. **"How do you enable both Windows and Linux users on one dataset?"** → Multiprotocol, security style, name mapping, LDAP/AD, permissions model.

## Key takeaways

- NFS/SMB move metadata & locking to the server; **metadata ops/s** and **RPC latency** govern small-file performance.
- Use NFSv4.1+, `hard` mounts, `nconnect`, `noatime`, Kerberos where security demands it; disable SMB1.
- Multiprotocol = identity mapping problem; keep security styles simple.
