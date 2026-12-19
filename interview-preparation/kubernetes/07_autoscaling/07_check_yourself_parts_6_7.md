[← Back to index](../README.md)

# Check yourself (Parts 6-7)

1. *Taint vs toleration vs affinity?* → Node repels / Pod's permission to ignore the repel / Pod's attraction.
2. *How do you dedicate a node pool to one workload?* → Taint the nodes and add a toleration **and** a nodeSelector/affinity to the Pods.
3. *What does `maxSkew: 1` mean?* → No domain may have more than 1 extra Pod compared to the emptiest domain.
4. *Compute HPA result: 5 Pods, target 50%, current 100%.* → ceil(5×100/50)=10.
5. *Why won't the HPA work without CPU requests?* → Utilization is usage divided by request.
6. *HPA vs Cluster Autoscaler?* → Pod count vs node count; they chain via Pending Pods.

---

[← Previous: 7.6 Autoscaling scenarios & tuning cheatsheet](../07_autoscaling/06_autoscaling_scenarios_and_tuning_cheatsheet.md) | [Index](../README.md) | [Next: Part 8 Overview →](../08_networking/00_overview.md)
