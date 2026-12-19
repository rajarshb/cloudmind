[← Back to index](../README.md)

# 3.3 kubectl essentials

## Understanding kubectl (plain English)

**What is kubectl?** The command-line client for the Kubernetes API (say "kube-control" or "kube-cuttle"). It reads a config file (`~/.kube/config`, called the **kubeconfig**) that contains: which cluster to talk to, which identity to use, and which namespace is the default. A **context** is a saved combination of cluster + user + namespace; `kubectl config use-context` switches between clusters.

**The shape of nearly every command:** `kubectl <verb> <resource type> <name> <flags>`
- verbs: `get`, `describe`, `apply`, `delete`, `logs`, `exec`, `edit`, `scale`...
- Example: `kubectl get pods -n prod` ("list Pods in namespace prod").

**The 10 commands you will use every day, and what you learn from them:**
| Command | What it tells you |
|---|---|
| `kubectl get pods -o wide` | Which Pods exist, their state, restarts, IP, and the node they are on |
| `kubectl describe pod X` | **The best debugging command.** Shows configuration plus an **Events** list at the bottom: scheduling failures, image pull errors, probe failures |
| `kubectl logs X [-c container] [--previous]` | What the app printed. `--previous` = the container that just crashed |
| `kubectl exec -it X -- sh` | A shell inside the container |
| `kubectl get events --sort-by=.lastTimestamp` | Recent cluster events |
| `kubectl apply -f file.yaml` | Create or update from a file |
| `kubectl diff -f file.yaml` | Preview what apply would change |
| `kubectl rollout status/undo deployment/X` | Watch or roll back a rollout |
| `kubectl port-forward svc/X 8080:80` | Reach a cluster service from your laptop |
| `kubectl explain pod.spec.containers` | **Built-in documentation** for any YAML field |

**`describe` vs `get -o yaml`:** `describe` is a human-friendly summary with events; `get -o yaml` is the raw stored object including `status`.

**Generating YAML instead of memorizing it:** `kubectl create deployment web --image=nginx --dry-run=client -o yaml` prints a valid starter YAML without creating anything.

**Declarative vs imperative commands:** `kubectl create` / `run` / `scale` give direct orders (imperative). `kubectl apply -f` hands over the desired state (declarative). In production use files in Git and `apply` (or GitOps tools).

```bash
# Context & config
kubectl config get-contexts ; kubectl config use-context X ; kubectl config set-context --current --namespace=prod
export KUBECONFIG=~/.kube/a:~/.kube/b             # merge

# Discover
kubectl api-resources ; kubectl api-versions
kubectl explain pod.spec.containers.resources --recursive     # BUILT-IN DOCS. Interview/exam lifesaver.

# CRUD
kubectl get pods -A -o wide                        # all namespaces; node + IP
kubectl get pod web-1 -o yaml                      # full object
kubectl get pods -l app=web --sort-by=.metadata.creationTimestamp
kubectl get pods -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.status.podIP}{"\n"}{end}'
kubectl get pods -o custom-columns=NAME:.metadata.name,NODE:.spec.nodeName,QOS:.status.qosClass
kubectl get events --sort-by=.lastTimestamp -A
kubectl describe pod web-1                         # events at the bottom = first place to look

kubectl apply -f file.yaml                         # declarative (client-side 3-way merge)
kubectl apply --server-side -f file.yaml           # SSA (field ownership)
kubectl diff -f file.yaml                          # preview!
kubectl create -f / replace -f / delete -f / patch / edit / label / annotate
kubectl run tmp --rm -it --image=busybox -- sh     # throwaway pod
kubectl create deployment web --image=nginx --replicas=3 --dry-run=client -o yaml > web.yaml   # YAML generator

# Debug
kubectl logs web-1 -c app --previous -f --since=10m   # --previous = last crashed container
kubectl exec -it web-1 -c app -- sh
kubectl debug -it web-1 --image=nicolaka/netshoot --target=app    # ephemeral container (shares namespaces)
kubectl debug node/node-1 -it --image=ubuntu                       # host-namespace debug pod on a node
kubectl port-forward svc/web 8080:80
kubectl cp ; kubectl top pod/node (needs metrics-server)
kubectl get --raw /readyz?verbose ; kubectl get --raw /metrics
kubectl auth can-i create pods --as=system:serviceaccount:dev:ci -n dev
kubectl auth whoami                                # (GA recent versions)
kubectl -v=8 get pods                              # see actual HTTP calls

# Rollouts
kubectl rollout status deploy/web ; kubectl rollout history deploy/web
kubectl rollout undo deploy/web --to-revision=2 ; kubectl rollout restart deploy/web
kubectl scale deploy/web --replicas=5
kubectl set image deploy/web app=myrepo/app:2.0

# Nodes
kubectl cordon n1 ; kubectl drain n1 --ignore-daemonsets --delete-emptydir-data ; kubectl uncordon n1
kubectl taint nodes n1 key=value:NoSchedule ; kubectl taint nodes n1 key-
kubectl wait --for=condition=Ready pod -l app=web --timeout=120s
```
- **Imperative** (`create`, `run`) vs **declarative** (`apply`): production = declarative, stored in Git.
- `kubectl apply` stores last-applied config in annotation `kubectl.kubernetes.io/last-applied-configuration` (client-side apply). SSA avoids this.

---

[← Previous: 3.2 API groups & versions](../03_kubectl_yaml_api/02_api_groups_and_versions.md) | [Index](../README.md) | [Next: 3.4 YAML survival rules →](../03_kubectl_yaml_api/04_yaml_survival_rules.md)
