[← Back to index](../README.md)

# 13.6 Hands-on / live-coding style tasks to practice (often in SRE loops)
1. Given a broken manifest set, find 5 bugs (selector mismatch, wrong port name, missing resource requests, readiness path wrong, ServiceAccount RBAC missing).
2. Write a NetworkPolicy set for a 3-tier app with DNS and monitoring allowed.
3. Write an HPA + PDB + topology spread for a service and justify values.
4. Debug a cluster where CoreDNS CrashLoops (`loop` plugin) → fix forward config.
5. Write a Kyverno/VAP policy requiring non-root + resource limits.
6. Write a small controller outline (reconcile loop, finalizer, status) in Go pseudo-code.
7. Parse `kubectl get pods -o json` with `jq` to find pods with >5 restarts and their last termination reasons.
8. Compute `maxSurge/maxUnavailable` effects for given replicas; rollout step ordering.
9. Bash: find top memory consumer pods per node; list pods without limits; drain a node safely.
10. Explain `tcpdump` output of VXLAN-encapsulated traffic between nodes.

Useful one-liners:
```bash
# Pods with restarts > 5 and last reason
kubectl get pods -A -o json | jq -r '.items[] | select(.status.containerStatuses[]?.restartCount>5) | [.metadata.namespace,.metadata.name,(.status.containerStatuses[0].lastState.terminated.reason // "-")] | @tsv'
# Containers without memory limits
kubectl get pods -A -o json | jq -r '.items[] | .metadata as $m | .spec.containers[] | select(.resources.limits.memory==null) | "\($m.namespace)/\($m.name)/\(.name)"'
# Pods per node
kubectl get pods -A -o wide --no-headers | awk '{print $8}' | sort | uniq -c | sort -rn
# Node allocatable vs requested
kubectl describe nodes | grep -A8 "Allocated resources"
# Who's using a ServiceAccount
kubectl get pods -A -o json | jq -r '.items[] | select(.spec.serviceAccountName=="ci") | .metadata.name'
# Not-Running pods
kubectl get pods -A --field-selector=status.phase!=Running,status.phase!=Succeeded
# Image list across cluster
kubectl get pods -A -o jsonpath='{range .items[*]}{range .spec.containers[*]}{.image}{"\n"}{end}{end}' | sort | uniq -c | sort -rn
```

---

[← Previous: 13.5 Principal-level "judgment" questions](../13_interview_prep/05_principal_level_judgment_questions.md) | [Index](../README.md) | [Next: 13.7 Behavioral & leadership prompts (Principal) →](../13_interview_prep/07_behavioral_and_leadership_prompts_principal.md)
