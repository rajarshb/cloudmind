[← Back to index](../README.md)

# 12.2 etcd operations & disaster recovery

**Plain English:** etcd is the one component whose loss can destroy the cluster's memory. Three habits protect you: **regular snapshots** stored off-cluster, **tested restores** (practice!), and **monitoring** of its size, disk latency and leader stability.

**The common failures and what they mean:**
- *One member down (of 3):* the cluster still works (quorum). Replace the member.
- *Quorum lost:* the API server stops working; running Pods continue; recovery means restoring members or rebuilding from a snapshot.
- *"Database space exceeded":* etcd hit its size quota and became read-only. Fix: **compact** old revisions, **defragment**, then clear the alarm, and find what filled it (often Events, Helm release Secrets, or a misbehaving operator creating objects endlessly).
**A restore rolls the cluster back in time:** everything created after the snapshot is forgotten, so frequent snapshots reduce the data you lose.


**Diagram: etcd failure decision tree**

```mermaid
flowchart TD
  F["etcd problem"] --> Q{"Quorum intact?"}
  Q -->|"yes, one member down"| M["Remove and re-add member as learner, then promote"]
  Q -->|"no"| R{"Members recoverable?"}
  R -->|"yes"| R1["Restore members and let Raft elect a leader"]
  R -->|"no"| R2["Restore snapshot on one node, rebuild cluster, restart apiservers"]
  F --> NS{"NOSPACE alarm?"}
  NS -->|"yes"| NS1["compact, defrag one member at a time, disarm alarm, find bloat source"]
```

```
 Failure                         Action
 1 member down (3-node)          cluster still has quorum: replace member (etcdctl member remove/add; add as LEARNER → promote)
 Quorum lost (2 of 3 down)       API read-only/unavailable. Restore members if possible; else restore from snapshot
 DB NOSPACE alarm                etcdctl compact <rev>; etcdctl defrag (one member at a time); etcdctl alarm disarm; find big/leaky objects
 Total loss                      restore snapshot on ONE node with new --initial-cluster, then add others; restart apiserver, kubelets reconcile
 Slow disk                       dedicated SSD, ionice, move away from noisy volumes; check fsync p99 
```
Find what's bloating etcd: count objects per resource (`etcdctl get /registry --prefix --keys-only | awk -F/ '{print $3}' | sort | uniq -c | sort -rn`): usual suspects = Events, Helm release Secrets (many revisions), Jobs/Pods history, CRs from operators, ConfigMaps with large data.
Restore reminder: snapshot restore generates **new cluster ID**; all members must be restored from the same snapshot; **Pods/state created after the snapshot are lost** (controllers reconcile; PVs may be orphaned).

---

[← Previous: 12.1 Cluster upgrades (the safest procedure)](../12_operations/01_cluster_upgrades_the_safest_procedure.md) | [Index](../README.md) | [Next: 12.3 Multi-cluster and multi-region →](../12_operations/03_multi_cluster_and_multi_region.md)
