[← Back to index](../README.md)

# 7.2 VPA (Vertical Pod Autoscaler)

**In plain English:** the Vertical Pod Autoscaler **watches real usage** and recommends (or applies) better CPU/memory **requests** for each Pod, solving the "I guessed the numbers wrong" problem. Modes: `Off` (just recommend: great and safe for right-sizing), `Initial` (set at Pod creation), `Auto/Recreate` (evict and recreate Pods with new sizes; causes restarts). Don't let VPA and HPA both act on CPU/memory of the same workload. Many teams run VPA in recommendation-only mode and review the numbers.

Components: Recommender, Updater, Admission controller. Modes: `Off` (recommend only, safest, great for right-sizing), `Initial` (set at creation), `Recreate`/`Auto` (evicts to apply), and newer in-place modes (`InPlaceOrRecreate` **[verify]**). Not for stateful DBs without care; needs ≥2 replicas to avoid downtime on eviction; conflicts with HPA on CPU/memory.

---

[← Previous: 7.1 HPA (Horizontal Pod Autoscaler), `autoscaling/v2`](../07_autoscaling/01_hpa_horizontal_pod_autoscaler_autoscaling_v2.md) | [Index](../README.md) | [Next: 7.3 Cluster Autoscaler (CA) →](../07_autoscaling/03_cluster_autoscaler_ca.md)
