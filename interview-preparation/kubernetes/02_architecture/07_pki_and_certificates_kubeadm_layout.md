[← Back to index](../README.md)

# 2.7 PKI & certificates (kubeadm layout)

## Understanding certificates (plain English)

**The problem:** inside a cluster, components must be sure they're talking to the *real* API server (not an impostor) and must prove who they are. And traffic must be **encrypted**.

**TLS and certificates, simply:** A **certificate** is a digital ID card that says "this public key belongs to this name," signed by a trusted authority. A **Certificate Authority (CA)** is that trusted authority.
> **Analogy: a passport office.** The CA is the government passport office. A certificate is your passport. Anyone who trusts the government can trust your passport. The CA's own certificate (`ca.crt`) is what everyone is configured to trust.

**In Kubernetes:** the cluster creates its own CA. It uses it to sign certificates for the API server, for kubelets, for etcd, and for admin users. Components talk over **TLS**, and often **mutual TLS (mTLS)**: *both* sides show certificates.

**Why SREs care: certificates expire.** In a kubeadm cluster, most certificates last **1 year**. When they expire, components stop trusting each other: kubectl fails with `x509: certificate has expired`, nodes go NotReady. It is one of the most common "cluster suddenly died" incidents, and entirely preventable with expiry monitoring and rotation (kubelet certs can auto-rotate; managed services handle control-plane certs).


**Diagram: Who trusts whom (kubeadm PKI)**

```mermaid
flowchart TD
  CA["Cluster CA ca.crt"] --> APIS["apiserver serving cert"]
  CA --> KC["apiserver to kubelet client cert"]
  CA --> KUBELET["kubelet client and serving certs"]
  ECA["etcd CA"] --> ES["etcd server and peer certs"]
  ECA --> AEC["apiserver to etcd client cert"]
  FCA["front-proxy CA"] --> AGG["aggregation layer client cert"]
  SA["sa.key / sa.pub"] --> TOK["signs ServiceAccount tokens"]
```

```
/etc/kubernetes/pki/
  ca.crt, ca.key                     cluster CA (signs apiserver, kubelet client, etc.)
  apiserver.crt/key                  serving cert (SANs: kubernetes, kubernetes.default.svc, IPs, LB DNS)
  apiserver-kubelet-client.crt       apiserver → kubelet
  front-proxy-ca.crt / client        aggregation layer
  sa.key / sa.pub                    ServiceAccount token signing keypair
  etcd/ca.crt, server, peer, healthcheck-client
```
- kubeadm certs are valid **1 year** (CA 10 y). `kubeadm certs check-expiration` / `kubeadm certs renew all`. **Expired control-plane certs is a classic outage.** kubelet client/serving certs can auto-rotate (`rotateCertificates`, `serverTLSBootstrap`).
- TLS bootstrapping: new kubelet uses a bootstrap token → CSR → approved → gets client cert.

---

[← Previous: 2.6 Cluster setup options](../02_architecture/06_cluster_setup_options.md) | [Index](../README.md) | [Next: Check yourself (Part 2) →](../02_architecture/08_check_yourself_part_2.md)
