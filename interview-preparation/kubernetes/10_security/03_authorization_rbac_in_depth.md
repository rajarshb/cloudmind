[← Back to index](../README.md)

# 10.3 Authorization: RBAC in depth

<p align="center">
  <img src="../assets/rbac_building.svg" alt="RBAC subjects, bindings, roles and scope" width="900">
</p>
<p align="center"><sub><b>Illustration:</b> RBAC: who (subject) gets which job description (role) where (scope)</sub></p>


**Diagram: Who can do what? A request through RBAC**

```mermaid
sequenceDiagram
  participant U as ci ServiceAccount
  participant API as kube-apiserver
  participant R as RBAC authorizer
  U->>API: GET pods in namespace dev
  API->>API: authenticate: who is this?
  API->>R: may ci list pods in dev?
  R->>R: any RoleBinding or ClusterRoleBinding grants it?
  R-->>API: yes via Role pod-reader
  API-->>U: 200 OK and the Pod list
  U->>API: GET pods in namespace prod
  API->>R: may ci list pods in prod?
  R-->>API: no binding found
  API-->>U: 403 Forbidden
```


## Understanding RBAC from zero (plain English)

**RBAC = Role-Based Access Control.** After the API server knows *who* you are, RBAC decides *what you may do*. It's built from four objects.

> **Analogy: office building access cards.** A **Role** is a *job description with door permissions* ("can open the kitchen and storeroom"). A **RoleBinding** is *giving a person that job description* ("Priya gets the Kitchen Staff role"). A **ClusterRole/ClusterRoleBinding** is the same but for the **entire campus** instead of one building.

| Object | Scope | Says |
|---|---|---|
| **Role** | One namespace | "These **verbs** on these **resources**" (e.g., `get, list, watch` on `pods`) |
| **ClusterRole** | Whole cluster (or a reusable template) | Same, plus cluster-wide resources (nodes, PVs) and non-resource URLs |
| **RoleBinding** | One namespace | "Give *this subject* that Role (or ClusterRole) **in this namespace**" |
| **ClusterRoleBinding** | Whole cluster | "Give *this subject* that ClusterRole **everywhere**" |

**Subjects** (who receives permissions): a **User**, a **Group**, or a **ServiceAccount**.

**Verbs** are the actions: `get` (one), `list` (many), `watch` (stream changes), `create`, `update`, `patch`, `delete`. **Resources** include sub-resources written as `pods/log`, `pods/exec`.

**A useful trick:** you can bind a **ClusterRole** with a **RoleBinding**: the permissions are then limited to that one namespace. That's how you reuse the built-in `edit`/`view` roles per team namespace.

**RBAC is purely additive:** there are no "deny" rules. If **any** binding allows it, it's allowed. Absence of permission = denied.

**A worked example:** "Let the CI system's ServiceAccount `ci` (namespace `tools`) read Pods in namespace `dev`."
1. A **Role** `pod-reader` in `dev`: `get/list/watch` on `pods`.
2. A **RoleBinding** in `dev` giving `pod-reader` to ServiceAccount `ci` of namespace `tools`.
3. Test: `kubectl auth can-i list pods -n dev --as=system:serviceaccount:tools:ci` → `yes`; in `prod` → `no`.

**Anti-escalation protection:** you can't create a Role granting more than you have yourself (unless you hold the special `escalate`/`bind` verbs), preventing "promote yourself to admin."

**Principles of good RBAC:** least privilege; bind **groups** from your identity provider, not individuals; prefer namespaced RoleBindings; one ServiceAccount per workload; avoid wildcards `*`; keep `cluster-admin` rare and time-limited; review regularly; manage RBAC in Git.


## Objects

**Reading the YAML below:** a Role has `rules`, each rule listing `apiGroups` (`""` means the core group), `resources`, and `verbs`. A binding has `subjects` (who) and a `roleRef` (which role; this reference **cannot be changed** after creation, you must delete and recreate).


**Diagram: RBAC objects**

```mermaid
flowchart LR
  U["User, Group or ServiceAccount"] --> RB["RoleBinding in namespace dev"]
  RB --> R["Role: namespaced permissions"]
  RB --> CRX["ClusterRole reused inside one namespace"]
  U2["Subject"] --> CRB["ClusterRoleBinding"] --> CR["ClusterRole: cluster-wide"]
  CR --> RULES["rules: apiGroups, resources, verbs, resourceNames"]
  R --> RULES
  CRX --> RULES
```

```
 Role            (namespaced) : set of PERMISSIONS (verbs on resources) within one namespace
 ClusterRole     (cluster)    : same, for cluster-scoped resources / non-resource URLs / reusable across ns / aggregated
 RoleBinding                  : grants a Role OR ClusterRole to subjects WITHIN one namespace
 ClusterRoleBinding           : grants a ClusterRole to subjects ACROSS ALL namespaces
 Subjects: User, Group, ServiceAccount (system:serviceaccount:<ns>:<name>; group system:serviceaccounts[:ns])
```
```
 Subject ──(RoleBinding in ns "dev")──► ClusterRole "edit"   ⇒ "edit" permissions ONLY inside ns dev  (reuse pattern)
 Subject ──(ClusterRoleBinding)───────► ClusterRole "view"   ⇒ read everywhere
```
```yaml
apiVersion: rbac.authorization.k8s.io/v1
kind: Role
metadata: {name: pod-reader, namespace: dev}
rules:
- apiGroups: [""]                       # "" = core group
  resources: ["pods", "pods/log"]       # subresources are separate: pods/exec, pods/portforward, pods/log, deployments/scale
  verbs: ["get", "list", "watch"]
- apiGroups: ["apps"]
  resources: ["deployments"]
  resourceNames: ["web"]                # restrict to specific named objects (cannot restrict list/create by name)
  verbs: ["get", "patch"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: RoleBinding
metadata: {name: ci-reads-pods, namespace: dev}
subjects:
- {kind: ServiceAccount, name: ci, namespace: tools}
- {kind: Group, name: dev-team, apiGroup: rbac.authorization.k8s.io}
roleRef: {kind: Role, name: pod-reader, apiGroup: rbac.authorization.k8s.io}    # roleRef is IMMUTABLE
```
Verbs: `get, list, watch, create, update, patch, delete, deletecollection`, plus special: `impersonate`, `bind`, `escalate`, `approve`, `sign`, `use`.

## Evaluation

**Diagram: RBAC authorization decision**

```mermaid
flowchart TD
  REQ["Authenticated request: user, groups, verb, resource"] --> NODE{"Node authorizer allows?"}
  NODE -->|"yes"| OK["Allowed"]
  NODE -->|"no"| RB{"Any RoleBinding or ClusterRoleBinding grants it?"}
  RB -->|"yes"| OK
  RB -->|"no"| DENY["403 Forbidden: RBAC is additive, there are no deny rules"]
```

RBAC is **purely additive** (no deny). Request allowed if **any** binding grants it. Authorizer chain (`--authorization-mode=Node,RBAC`): **Node** authorizer (kubelets can only access objects related to their node's pods) first, then RBAC. A request denied by all → 403.

## Dangerous permissions (privilege-escalation paths: interview favorite)

**Why these are dangerous, in plain English:** some permissions look harmless but let someone **climb to full control**:
- *Create Pods* in a namespace → the Pod can mount **any Secret** or ServiceAccount token there, or run a privileged container that takes over the node.
- *Read Secrets* (`get`/`list`/`watch`) → read passwords, tokens, certificates.
- *`pods/exec`* → run commands inside any Pod and steal what it holds.
- *`impersonate`* → act as another user/group, including admins.
- *`escalate` / `bind`* → bypass the anti-escalation protection.
- *`nodes/proxy`* → talk to the kubelet and execute in Pods on that node.
- *Modify webhook configurations* → intercept or alter everything.
- *Group `system:masters`* → built-in super-admin that **bypasses RBAC**; never use it for people.
**Interview line:** "Least privilege means thinking about *transitive* power: what can this permission *lead to*?"


**Diagram: Privilege escalation paths**

```mermaid
flowchart LR
  A["create pods in a namespace"] --> B["mount any Secret or SA token"] --> G["cluster-admin"]
  A --> C["privileged or hostPath pod"] --> N["node root"] --> G
  D["pods/exec"] --> B
  E["get or list secrets"] --> G
  F["impersonate, escalate, bind"] --> G
  H["nodes/proxy"] --> N
  I["create serviceaccounts/token"] --> B
```

| Permission | Why dangerous |
|---|---|
| `*` on `*` / `cluster-admin` | Everything |
| `create pods` (in a ns) | Can mount any Secret/SA token in the ns, run privileged/hostPath pod → node → cluster |
| `get/list/watch secrets` | Read all secrets (even `list` returns data!) |
| `pods/exec`, `pods/attach`, `pods/portforward` | Code execution in pods → steal tokens |
| `create serviceaccounts/token` | Mint tokens for any SA in ns |
| `escalate` / `bind` on roles | Bypass RBAC's anti-escalation (user can't grant what they don't have, unless these verbs) |
| `impersonate` users/groups/SAs | Act as anyone (incl. `system:masters`) |
| `nodes/proxy` | Access kubelet API → exec in any pod on the node |
| `update/patch` on `validatingwebhookconfigurations/mutating…` | Intercept/alter all objects |
| `create certificatesigningrequests` + `approve` | Mint client certs |
| group `system:masters` | **Hard-wired superuser, bypasses RBAC**; never bind in normal use |
**Anti-escalation**: you can only create/update Roles/Bindings granting permissions you already hold (unless you have `escalate`/`bind`).

## Aggregated ClusterRoles & built-ins
`cluster-admin`, `admin` (ns admin), `edit`, `view`; `system:*` roles for components. CRD authors label ClusterRoles `rbac.authorization.k8s.io/aggregate-to-edit: "true"` to extend `edit`/`view`.

## RBAC commands
```bash
kubectl auth can-i delete pods -n prod                      # me
kubectl auth can-i '*' '*' --as=jane@corp.com               # impersonation (needs impersonate verb)
kubectl auth can-i --list -n dev --as=system:serviceaccount:dev:ci
kubectl get clusterrolebindings -o json | jq '.items[] | select(.subjects[]?.name=="system:anonymous")'
kubectl create role r --verb=get,list --resource=pods -n dev --dry-run=client -o yaml
kubectl create rolebinding b --role=r --serviceaccount=dev:ci -n dev
# audit tools: kubectl-who-can, rbac-tool, rakkess, KubiScan, Kubescape, Polaris, kube-bench (CIS)
```
**Design principles**: least privilege; bind **groups** (from IdP) not individuals; namespace-scoped RoleBindings over ClusterRoleBindings; separate SA per workload; no wildcards; time-bound elevated access (break-glass with approval + audit); review regularly; GitOps-manage RBAC.

---

[← Previous: 10.2 Authentication (who?)](../10_security/02_authentication_who.md) | [Index](../README.md) | [Next: 10.4 Admission control & policy →](../10_security/04_admission_control_and_policy.md)
