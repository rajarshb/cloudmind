[← Back to index](../README.md)

# Check yourself (Part 2)

1. *Name the control-plane components and one job of each.* → apiserver (front door), etcd (database), scheduler (picks nodes), controller-manager (reconcile loops), cloud-controller-manager (cloud integration).
2. *Which component starts containers?* → The kubelet on the node, via the container runtime. The scheduler only chooses the node.
3. *If etcd goes down, do running Pods stop?* → No; they continue, but nothing can be changed.
4. *Why use 3 or 5 etcd members, not 4?* → Majority quorum: 4 tolerates 1 failure like 3, with more cost.
5. *What is the difference between declarative and imperative?* → Declare the end state vs list the steps. K8s is declarative.
6. *Trace what happens after `kubectl apply` of a Deployment.* → authN → authZ → admission → etcd → Deployment ctrl → ReplicaSet → Pods → scheduler binds → kubelet+runtime+CNI start containers → status back.

---

[← Previous: 2.7 PKI & certificates (kubeadm layout)](../02_architecture/07_pki_and_certificates_kubeadm_layout.md) | [Index](../README.md) | [Next: 3.1 Anatomy of every Kubernetes object →](../03_kubectl_yaml_api/01_anatomy_of_every_kubernetes_object.md)
