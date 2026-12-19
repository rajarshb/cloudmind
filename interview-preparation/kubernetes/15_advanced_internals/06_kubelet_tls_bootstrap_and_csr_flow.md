[← Back to index](../README.md)

# 15.6 Kubelet TLS bootstrap and CSR flow

**Plain-English summary:** a brand-new node has no identity yet, but it must obtain a certificate to talk to the API server securely. It starts with a short-lived **bootstrap token** (like a temporary visitor pass), uses it to submit a **Certificate Signing Request**; the cluster approves and signs it with its CA; the node receives a real client certificate and uses it from then on, renewing before it expires.

```mermaid
sequenceDiagram
  participant K as New kubelet
  participant API as apiserver
  participant CSR as csrapproving controller
  participant SIG as CSR signer using cluster CA
  K->>API: authenticate with bootstrap token, group system:bootstrappers
  K->>API: create CertificateSigningRequest, signer kube-apiserver-client-kubelet
  CSR->>API: auto-approve, allowed by RBAC for nodeclient
  SIG->>API: issue signed certificate
  API-->>K: certificate in CSR status
  K->>K: write kubelet-client-current.pem and kubeconfig
  K->>API: normal operation with its own client cert, rotates before expiry
```

---

[← Previous: 15.5 kubeadm cluster bootstrap](../15_advanced_internals/05_kubeadm_cluster_bootstrap.md) | [Index](../README.md) | [Next: 15.7 Helm release lifecycle →](../15_advanced_internals/07_helm_release_lifecycle.md)
