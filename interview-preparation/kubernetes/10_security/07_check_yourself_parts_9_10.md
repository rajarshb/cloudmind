[← Back to index](../README.md)

# Check yourself (Parts 9-10)

1. *PV vs PVC vs StorageClass?* → Actual storage / request for storage / template for dynamic provisioning.
2. *What happens to data if you delete a PVC with reclaimPolicy Delete?* → The underlying disk and data are destroyed.
3. *Why `WaitForFirstConsumer`?* → Create the disk in the same zone the Pod is scheduled to.
4. *Role vs ClusterRole; RoleBinding vs ClusterRoleBinding?* → Namespaced/cluster permission sets; grants within one namespace / cluster-wide.
5. *Is there a deny rule in RBAC?* → No; permissions are additive.
6. *Name three permissions that effectively give cluster-admin.* → create pods (mount any secret/privileged), get/list secrets, impersonate/escalate/bind, pods/exec, nodes/proxy.
7. *Authentication vs authorization vs admission?* → Who you are / what you may do / is this particular request acceptable.
8. *Why avoid long-lived cloud keys in Secrets?* → Use workload identity for short-lived credentials.

---

[← Previous: 10.6 Threat model: how a typical compromise unfolds & where you stop it](../10_security/06_threat_model_how_a_typical_compromise_unfolds.md) | [Index](../README.md) | [Next: Part 11 Overview →](../11_observability_troubleshooting/00_overview.md)
