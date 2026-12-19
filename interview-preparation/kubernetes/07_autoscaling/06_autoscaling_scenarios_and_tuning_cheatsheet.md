[← Back to index](../README.md)

# 7.6 Autoscaling scenarios & tuning cheatsheet

**How to read the table:** each row is a symptom you will meet, paired with the usual root cause. When HPA shows `<unknown>`, it means "I can't read the metric": almost always metrics-server is down or the Pod lacks a CPU request.

| Symptom | Cause / fix |
|---|---|
| HPA shows `<unknown>/80%` | metrics-server missing/unhealthy, or pod has no CPU **request** |
| Flapping replicas | Increase scaleDown stabilization; target too close to normal load |
| Scale-up too slow for spikes | Lower target %, raise `scaleUp` policy, pre-warm/headroom pods, faster image pull (image streaming, pre-pull DS), reduce startup time |
| New nodes take 3-5 min | Karpenter, warm pools, over-provisioning pause pods, smaller images |
| CA won't scale down | Check blockers above: `kubectl -n kube-system logs deploy/cluster-autoscaler` / events "scale-down blocked" |
| Cost overrun | Right-size with VPA recommendations; spot for stateless; Karpenter consolidation; bin-pack (`MostAllocated` scoring) |

---

[← Previous: 7.5 KEDA (event-driven autoscaling)](../07_autoscaling/05_keda_event_driven_autoscaling.md) | [Index](../README.md) | [Next: Check yourself (Parts 6-7) →](../07_autoscaling/07_check_yourself_parts_6_7.md)
