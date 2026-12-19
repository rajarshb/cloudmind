[← Back to index](../README.md)

# 13.1 Fundamentals: rapid-fire (Senior baseline)

**Q1. Container vs VM?** Container = process isolated by namespaces/cgroups sharing the host kernel; VM = full guest OS on hypervisor. Containers: faster start, denser, weaker isolation boundary.

**Q2. What happens when you run `kubectl apply -f deploy.yaml`?** kubectl → authN/authZ at apiserver → mutating admission → schema validation → validating admission → etcd write → Deployment controller creates ReplicaSet → RS controller creates Pods → scheduler binds to nodes → kubelet pulls images, calls CRI → CRI calls CNI for IP, mounts volumes → starts containers → probes → Ready → EndpointSlice updated → traffic flows. (Draw §2.4.1 sequence.)

**Q3. Control-plane components and what fails if each dies?**
- etcd: no writes/reads of state (apiserver unavailable) but running pods keep running.
- apiserver: no changes/kubectl/controllers; existing workloads continue; nodes can't report.
- scheduler: new pods stay Pending; existing fine.
- controller-manager: no reconciliation (no replacement of dead pods, no scaling, no endpoints updates).
- kubelet (node): node NotReady → after timeout pods evicted/rescheduled.
- kube-proxy/CNI: networking breaks for new/changed services/pods.

**Q4. Deployment vs StatefulSet vs DaemonSet?** Stateless interchangeable replicas / stable identity+storage+ordering / one per node.

**Q5. Explain readiness vs liveness vs startup.** §4.3. Liveness restarts, readiness removes from LB, startup guards slow boot.

**Q6. requests vs limits? What happens on exceeding?** CPU limit → throttling; memory limit → OOMKill; requests → scheduling & share under contention.

**Q7. QoS classes?** Guaranteed/Burstable/BestEffort; eviction order BestEffort → Burstable (exceeding requests) → Guaranteed.

**Q8. How does a Service route to pods?** Selector → EndpointSlice (Ready pods) → kube-proxy programs DNAT rules (iptables/IPVS/nftables) or eBPF → connection DNAT'd to a pod IP; conntrack handles replies.

**Q9. ClusterIP: where does it exist?** Nowhere physically; only in dataplane rules. Not pingable.

**Q10. NodePort vs LoadBalancer vs Ingress?** §4.9/§8.11.

**Q11. How do pods on different nodes communicate?** §8.5: CNI via overlay (VXLAN), routing (BGP/native), or cloud-native VPC IPs, with no NAT.

**Q12. What is a CNI? How does it work?** Spec + plugin executables invoked by the runtime at pod sandbox creation with ADD/DEL, configuring netns (veth, IP, routes). §8.3.

**Q13. What is a veth pair?** Virtual Ethernet cable connecting two network namespaces (pod ↔ host).

**Q14. What is the pause container?** Holds the pod's namespaces (net/IPC) so app containers can restart without losing the IP; also reaps zombies in shared PID ns.

**Q15. Why can't I ping a Service IP?** No ICMP handling; only TCP/UDP ports in the Service spec are DNAT'd.

**Q16. Secrets: are they secure?** Base64 only; need encryption at rest (KMS), tight RBAC, external managers; avoid env vars; audit; rotate.

**Q17. Role vs ClusterRole; RoleBinding vs ClusterRoleBinding?** §10.3. A ClusterRole in a RoleBinding is namespace-scoped.

**Q18. How does a pod authenticate to the API?** Projected bound ServiceAccount token (JWT) mounted at `/var/run/secrets/kubernetes.io/serviceaccount/token`, CA cert alongside; verified via SA signing key / TokenReview.

**Q19. Taints vs affinity?** Taints repel from node side; affinity attracts from pod side; combine to dedicate nodes.

**Q20. HPA formula and what's required?** `ceil(cur × currentMetric/target)`, metrics-server, requests set, ±10 % tolerance, stabilization.

**Q21. HPA vs VPA vs CA?** Pods count vs pod size vs node count.

**Q22. What does `kubectl drain` do?** Cordons and evicts pods via Eviction API respecting PDBs; ignores DaemonSets with flag.

**Q23. PDB: what does it protect against?** Only voluntary disruptions via Eviction API; not crashes or `kubectl delete`.

**Q24. How do rolling updates guarantee zero downtime?** `maxUnavailable`, `maxSurge`, readiness gating, `minReadySeconds`, graceful shutdown/preStop, PDB, enough replicas; and apps that handle SIGTERM.

**Q25. ConfigMap update, does the pod see it?** Volume (not subPath): eventually; env: no.

**Q26. How is etcd made HA? Why odd members?** Raft quorum; 3/5 members; even adds no tolerance.

**Q27. What is an Operator?** CRD + controller encoding operational knowledge.

**Q28. Difference between `apply` and `create`/`replace`?** Declarative merge with last-applied/SSA vs imperative create/overwrite.

**Q29. What is a finalizer?** A key in `metadata.finalizers` that blocks deletion until a controller removes it after cleanup.

**Q30. What's `resourceVersion` for?** Optimistic concurrency & watch resumption.

---

[← Previous: Part 13 Overview](../13_interview_prep/00_overview.md) | [Index](../README.md) | [Next: 13.2 Intermediate/Senior deep-dive questions →](../13_interview_prep/02_intermediate_senior_deep_dive_questions.md)
