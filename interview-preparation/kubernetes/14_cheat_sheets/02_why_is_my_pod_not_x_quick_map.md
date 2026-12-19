[← Back to index](../README.md)

# 14.2 "Why is my pod not X?" quick map
```
 Not scheduled  → describe pod (Events) → resources/taints/affinity/PVC
 Not starting   → image/pull, config refs, CNI, volume mounts
 Crashing       → logs --previous, exit code, OOM, probes, config
 Not Ready      → readiness probe, dependency, port
 No traffic     → Service selector/endpoints, targetPort, NetworkPolicy, bind address, Ingress/Gateway routing
 Can't resolve  → CoreDNS/ndots/NetworkPolicy
 Can't access API → RBAC (auth can-i), SA token, NetworkPolicy to apiserver
```

---

[← Previous: 14.1 "Which controller?" decision flow](../14_cheat_sheets/01_which_controller_decision_flow.md) | [Index](../README.md) | [Next: 14.3 Important numbers →](../14_cheat_sheets/03_important_numbers.md)
