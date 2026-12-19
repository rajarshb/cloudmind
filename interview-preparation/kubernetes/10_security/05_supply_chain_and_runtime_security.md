[← Back to index](../README.md)

# 10.5 Supply chain & runtime security

**In plain English:** an attacker doesn't have to break your cluster if they can slip a bad image or library into your build. **Supply-chain security** protects the journey from source code to running container:
1. Build from **minimal, trusted base images**; **scan** images for known vulnerabilities (Trivy, Grype).
2. Produce an **SBOM** (a list of all components inside, like an ingredients label).
3. **Sign** images (cosign / Sigstore) and have the cluster **verify signatures** at admission, so only images your pipeline built can run.
4. Pull from **allowed registries**, pin by **digest**.
**Runtime security** watches behavior after start: tools like Falco/Tetragon flag suspicious system calls ("a shell started inside a web container").
**Node and control-plane hardening:** minimal immutable OS images, restricted SSH, block Pod access to the cloud **metadata service** (where temporary cloud credentials can be stolen), private API endpoint, **audit logging** to a SIEM, secure the kubelet, and benchmark with the **CIS Kubernetes Benchmark** (`kube-bench`).
**Multi-tenancy honesty:** namespaces plus RBAC plus policies give *soft* isolation (fine for teams in one company). For **hostile** tenants (customers running arbitrary code), use separate clusters or accounts and/or sandboxed runtimes (gVisor, Kata), because containers share a kernel.

- Image scanning (Trivy, Grype, Clair), minimal/distroless bases, **SBOMs** (Syft, SPDX/CycloneDX), **signing & verification** (Sigstore **cosign** + Kyverno/Connaisseur/policy-controller admission), provenance (SLSA, in-toto attestations), pin by **digest**, private registries + pull-through cache, restrict registries via policy, rebuild regularly.
- Runtime: **Falco**/Tetragon (eBPF syscall detection), seccomp profiles (`RuntimeDefault` baseline), AppArmor/SELinux, `readOnlyRootFilesystem`, drop capabilities, no `hostPath`/`hostNetwork`/`hostPID`, user namespaces, **sandboxed runtimes** (gVisor, Kata, Firecracker) for untrusted code.
- Node: minimal OS (Bottlerocket, Talos, Flatcar, COS), immutable, auto-patch, restrict SSH, IMDS hardening (IMDSv2 hop-limit 1 / block pod access to metadata service to prevent credential theft).
- API/etcd: private endpoint, TLS everywhere, **audit logging** (policy levels None/Metadata/Request/RequestResponse → SIEM), etcd encryption, restrict kubelet (`--anonymous-auth=false`, `--authorization-mode=Webhook`, `readOnlyPort=0`), rotate certs. Benchmark: **CIS Kubernetes Benchmark** with `kube-bench`.
- **Multi-tenancy**: soft (namespaces + RBAC + quotas + NetworkPolicy + PSA + policy) vs hard (separate clusters / vCluster / dedicated node pools + sandboxed runtimes). Namespaces are **not** a security boundary against a determined attacker alone.

---

[← Previous: 10.4 Admission control & policy](../10_security/04_admission_control_and_policy.md) | [Index](../README.md) | [Next: 10.6 Threat model: how a typical compromise unfolds & where you stop it →](../10_security/06_threat_model_how_a_typical_compromise_unfolds.md)
