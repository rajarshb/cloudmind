[← Back to index](../README.md)

# 12.5 CRDs, Operators, controller-runtime

## Understanding CRDs and Operators (plain English)

**CRD (Custom Resource Definition):** *teaches Kubernetes a new type of object.* Example: you define a `Database` type. Now `kubectl get databases` works, and you can store `Database` objects like any built-in object.

**Controller / Operator:** a **program that watches those custom objects and makes reality match them**, with the same reconcile loop as built-ins. An **operator** is a controller that encodes **human operational knowledge** for running a complex application: install, backup, failover, upgrade, scaling.

> **Analogy:** a CRD is a new *form* you can file ("Request a Postgres cluster"). The operator is an *expert employee* who reads each form and does all the work, forever keeping the result correct.

**Example:** you create `kind: PostgresCluster, replicas: 3, version: 16`. The operator creates StatefulSets, Services, backup Jobs, configures replication, and performs controlled failover if the primary dies, *you only declared the outcome.*

**Why this matters:** Kubernetes is a *platform for building platforms*. Prometheus Operator, cert-manager, Strimzi (Kafka), CloudNativePG, Argo CD, Crossplane are all CRD + controllers.

**Rules of a good controller:** **idempotent** (running reconcile twice has the same result), **level-triggered**, report progress in `status` conditions, use **ownerReferences** for cleanup, **finalizers** to clean external resources, **rate-limited retries with backoff**, and **leader election** for HA. Build with kubebuilder / controller-runtime.


**Diagram: Operator reconcile loop**

```mermaid
sequenceDiagram
  participant U as User
  participant API as apiserver
  participant INF as Informer cache
  participant Q as Workqueue
  participant R as Reconciler
  U->>API: create or update custom resource
  API-->>INF: watch event
  INF->>Q: enqueue namespace/name
  Q->>R: next key
  R->>INF: read desired state from cache
  R->>API: create or patch owned objects, update status
  alt error
    R->>Q: requeue with backoff
  end
```

- **CRD** adds a new resource type; **controller/operator** reconciles it. Operator = domain knowledge encoded (backup, failover, upgrades): e.g., Prometheus Operator, cert-manager, Strimzi, CloudNativePG, Crossplane (cloud resources as K8s objects), Argo.
- Build with **kubebuilder / Operator SDK (controller-runtime)**, client-go informers. Principles: idempotent reconcile, level-triggered, status conditions, `ownerReferences`, finalizers for external cleanup, leader election, rate-limited workqueue with backoff, avoid hot-looping, use `resourceVersion`/SSA correctly, CRD versioning + conversion webhooks, structural schemas + CEL validation rules.
```yaml
apiVersion: apiextensions.k8s.io/v1
kind: CustomResourceDefinition
metadata: {name: widgets.example.com}
spec:
  group: example.com
  scope: Namespaced
  names: {plural: widgets, singular: widget, kind: Widget}
  versions:
  - name: v1
    served: true
    storage: true
    schema:
      openAPIV3Schema:
        type: object
        properties:
          spec:
            type: object
            required: [size]
            properties: {size: {type: integer, minimum: 1}}
            x-kubernetes-validations: [{rule: "self.size <= 100", message: "size max 100"}]
    subresources: {status: {}}
```

---

[← Previous: 12.4 GitOps & delivery](../12_operations/04_gitops_and_delivery.md) | [Index](../README.md) | [Next: 12.6 Cost & capacity (FinOps) →](../12_operations/06_cost_and_capacity_finops.md)
