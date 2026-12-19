[← Back to index](../README.md)

# Part 10: Security

## Security in plain English: the main questions

Security in Kubernetes answers a chain of questions. Keep this list in mind through the whole part:
1. **Who are you?** → *Authentication* (humans and programs).
2. **What are you allowed to do?** → *Authorization* (RBAC).
3. **Are your requests acceptable?** → *Admission control / policy*.
4. **What can your workload touch?** → *Pod security, network policy, secrets handling*.
5. **Can I trust what I'm running?** → *Image and supply-chain security*.
6. **Would I notice an attack?** → *Audit logs and runtime detection*.

---

[← Previous: 9.3 Storage failure scenarios](../09_storage/03_storage_failure_scenarios.md) | [Index](../README.md) | [Next: 10.1 Security layers (4C's + more) →](../10_security/01_security_layers_4c_s_more.md)
