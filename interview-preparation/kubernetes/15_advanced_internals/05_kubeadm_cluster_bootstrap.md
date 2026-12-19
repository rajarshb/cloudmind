[← Back to index](../README.md)

# 15.5 kubeadm cluster bootstrap

**Plain-English summary:** `kubeadm init` builds a cluster step by step: check prerequisites, create certificates, write kubeconfig files, start the kubelet, start **etcd and the control-plane components as static Pods** (the kubelet runs them from YAML files, solving the chicken-and-egg problem of "who starts the thing that starts Pods?"), store the configuration, install CoreDNS and kube-proxy, and print a join command for workers. Nodes stay `NotReady` until a **CNI** is installed.

```mermaid
flowchart TD
  PF["preflight checks"] --> CERT["certs: generate CA and component certs"] --> KCF["kubeconfig files"] --> KS["kubelet-start"] --> ET["etcd static pod"] --> CPL["control-plane static pods: apiserver, controller-manager, scheduler"] --> UC["upload-config to ConfigMaps"] --> MK["mark-control-plane: label and taint"] --> BT["bootstrap-token for joins"] --> AD["addons: CoreDNS and kube-proxy"]
  AD --> CNI["Install a CNI: nodes stay NotReady until then"]
  CNI --> JOIN["kubeadm join workers"]
```

---

[← Previous: 15.4 API Priority and Fairness (APF)](../15_advanced_internals/04_api_priority_and_fairness_apf.md) | [Index](../README.md) | [Next: 15.6 Kubelet TLS bootstrap and CSR flow →](../15_advanced_internals/06_kubelet_tls_bootstrap_and_csr_flow.md)
