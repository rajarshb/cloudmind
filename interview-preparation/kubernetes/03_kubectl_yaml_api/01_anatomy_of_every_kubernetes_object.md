[← Back to index](../README.md)

# 3.1 Anatomy of every Kubernetes object

**Diagram: How the main objects relate (ER view)**

```mermaid
erDiagram
    DEPLOYMENT ||--o{ REPLICASET : owns
    REPLICASET ||--o{ POD : creates
    SERVICE }o--o{ POD : "selects by label"
    POD }o--o| CONFIGMAP : "reads config"
    POD }o--o| SECRET : "reads secrets"
    POD }o--o| PVC : mounts
    PVC ||--o| PV : "binds to"
    PV }o--|| STORAGECLASS : "created from"
    INGRESS }o--|| SERVICE : routes
    HPA ||--|| DEPLOYMENT : scales
    SERVICEACCOUNT ||--o{ POD : "identity for"
```


## Understanding Kubernetes objects (plain English)

**What is an "object"?** Everything in Kubernetes (a Pod, a Service, a ConfigMap, a Deployment) is a **record** saved in the database. You create records by writing a YAML file and sending it to the API server. Controllers then act on them.

**Every object has the same four top-level parts:**
| Part | Meaning | Who writes it |
|---|---|---|
| `apiVersion` | Which version of the API defines this type (e.g., `apps/v1`) | You |
| `kind` | The type of object (Pod, Deployment, Service...) | You |
| `metadata` | Identity: name, namespace, labels, annotations | You (plus system fields such as `uid`) |
| `spec` | **Desired state**: what you *want* | You |
| `status` | **Actual state**: what *is* | Kubernetes (never write it yourself) |

> **Analogy: a work order.** `spec` = what the customer requested; `status` = what the workshop reports it has done so far. The job of Kubernetes is to make `status` match `spec`.

**Labels (very important).** A label is a key-value **sticky note** on an object: `app: web`, `env: prod`. **Labels are how objects find each other.** A Service says "send traffic to Pods labeled `app=web`." A Deployment says "I own Pods labeled `app=web`." There is no fixed wiring; everything is loose, selected by labels. This is why a mismatched label is the #1 cause of "my Service has no endpoints."

**Annotations:** also key-value, but for non-identifying information (notes for tools, links, build info). You cannot select objects by annotations.

**Namespaces:** a Namespace is a **virtual folder** inside a cluster. Names must be unique *within* a namespace. Teams, environments, or apps are commonly separated by namespaces; you apply permissions, quotas, and policies per namespace. Some objects are *cluster-wide* (Nodes, Namespaces, PersistentVolumes, StorageClasses, ClusterRoles).

**Reading a YAML like a pro:** top to bottom ask: *what is it (kind)? what is it called and tagged (metadata)? what do I want (spec)?*


**Diagram: Labels and selectors wire everything**

```mermaid
flowchart LR
  SVC["Service selector app=web"] -->|"selects Ready pods"| POD["Pods labeled app=web"]
  RS["ReplicaSet selector app=web"] --> POD
  NP["NetworkPolicy podSelector app=web"] --> POD
  AFF["Pod affinity labelSelector"] --> POD
  HPA["HPA scaleTargetRef"] --> DEP["Deployment"] --> RS
```

```yaml
apiVersion: apps/v1          # group/version. core group = "v1"
kind: Deployment             # object type
metadata:
  name: web                  # unique per namespace + kind
  namespace: prod
  labels:       {app: web, tier: frontend}      # identifying; used by selectors
  annotations:  {owner: team-a}                 # non-identifying metadata, tools read these
  # system-set: uid, resourceVersion, generation, creationTimestamp, ownerReferences,
  #             finalizers, deletionTimestamp, managedFields
spec:                        # DESIRED state (you write this)
  ...
status:                      # OBSERVED state (controllers write this; don't set it)
  ...
```
- **Labels/selectors** are how everything is wired: Service → Pods, ReplicaSet → Pods, NetworkPolicy, affinity, etc. Equality-based (`app=web`) and set-based (`env in (prod,stg)`).
- **Namespaces** scope names, RBAC, quotas, policies. **Cluster-scoped** objects: Node, PV, Namespace, StorageClass, ClusterRole, CRD, etc. Check: `kubectl api-resources --namespaced=false`.
- `generation` vs `status.observedGeneration`: proves the controller has seen your latest spec.

---

[← Previous: Check yourself (Part 2)](../02_architecture/08_check_yourself_part_2.md) | [Index](../README.md) | [Next: 3.2 API groups & versions →](../03_kubectl_yaml_api/02_api_groups_and_versions.md)
