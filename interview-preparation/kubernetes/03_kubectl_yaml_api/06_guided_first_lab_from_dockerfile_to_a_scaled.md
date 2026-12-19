[← Back to index](../README.md)

# 3.6 Guided first lab: from Dockerfile to a scaled, self-healing, updated app

**Goal:** in about an hour, personally see the main Kubernetes ideas happen. You need Docker, `kind`, and `kubectl` installed. We reuse the `app.py` and Dockerfile from §1.6.

**Step 1. Build the image and create a cluster**
```bash
docker build -t hello:1.0 .
kind create cluster --name lab           # creates a Kubernetes cluster inside Docker containers
kubectl get nodes                        # you should see 1 node, STATUS Ready
kind load docker-image hello:1.0 --name lab   # copy the image into the cluster (it has no access to your local Docker images otherwise)
```
*What happened:* `kind` started a "node" as a Docker container, installed the whole control plane in it, and gave `kubectl` the credentials. `kind load` copies the image because the cluster's runtime has its own image store.

**Step 2. Create a Deployment with 3 replicas**
```bash
kubectl create deployment hello --image=hello:1.0 --replicas=3
kubectl get pods -o wide
# NAME                     READY   STATUS    RESTARTS   AGE   IP           NODE
# hello-7c9d8b6f5d-4kz2p   1/1     Running   0          10s   10.244.0.5   lab-control-plane
# hello-7c9d8b6f5d-9xq7m   1/1     Running   0          10s   10.244.0.6   lab-control-plane
# hello-7c9d8b6f5d-tn5wd   1/1     Running   0          10s   10.244.0.7   lab-control-plane
```
*What happened:* you declared "3 copies." The Deployment created a ReplicaSet (the name prefix `hello-7c9d8b6f5d` is the ReplicaSet), which created 3 Pods. Each Pod has its **own IP**. Run `kubectl get deployment,replicaset,pod` to see the three layers.

**Step 3. Self-healing: delete a Pod and watch it come back**
```bash
kubectl delete pod hello-7c9d8b6f5d-4kz2p
kubectl get pods              # a NEW Pod with a different name appears; still 3 Pods
```
*What happened:* the ReplicaSet controller saw "want 3, have 2" and created one. You did not tell it to. That is the reconcile loop.

**Step 4. Give the Pods a stable address with a Service**
```bash
kubectl expose deployment hello --port=80 --target-port=8000
kubectl get svc hello                    # note the CLUSTER-IP
kubectl get endpointslices               # lists the 3 Pod IPs behind the Service
kubectl run curl --rm -it --image=curlimages/curl --restart=Never -- sh
# inside the temporary Pod:
for i in 1 2 3 4 5 6; do curl -s hello; done
# Hello from hello-7c9d8b6f5d-9xq7m
# Hello from hello-7c9d8b6f5d-tn5wd
# Hello from hello-7c9d8b6f5d-9xq7m ... (different Pods answer: load balancing!)
exit
```
*What happened:* `hello` became a **DNS name** and a virtual IP. Requests were spread over the Pods. `--port=80` is the Service's port, `--target-port=8000` is the container's port. You will understand *how* in Part 8.

**Step 5. Scale up and down**
```bash
kubectl scale deployment hello --replicas=6
kubectl get pods
kubectl scale deployment hello --replicas=3
```

**Step 6. Rolling update to version 2 with zero downtime**
Change the message in `app.py` to `"Hello v2 from ..."`, then:
```bash
docker build -t hello:2.0 . && kind load docker-image hello:2.0 --name lab
kubectl set image deployment/hello hello=hello:2.0
kubectl rollout status deployment/hello      # watch new Pods start and old ones stop gradually
kubectl get rs                               # two ReplicaSets: old (0 Pods) and new (3 Pods)
```
*What happened:* the Deployment created a second ReplicaSet and shifted Pods one by one, keeping the app available.

**Step 7. Roll back**
```bash
kubectl rollout history deployment/hello
kubectl rollout undo deployment/hello        # back to v1 instantly (the old ReplicaSet is reused)
```

**Step 8. Break something on purpose and debug it**
```bash
kubectl set image deployment/hello hello=hello:does-not-exist
kubectl get pods                             # new Pods show ErrImagePull / ImagePullBackOff, old ones keep serving
kubectl describe pod <the-failing-pod>       # read the Events at the bottom: "Failed to pull image"
kubectl rollout undo deployment/hello        # fix by rolling back
```
*Lesson:* a failed rollout does **not** take your app down, because old Pods are only removed after new ones are Ready.

**Step 9. Clean up:** `kind delete cluster --name lab`

You have now personally seen: Pods, ReplicaSets, Deployments, self-healing, Services, load balancing, scaling, rolling updates, rollback, and the debugging workflow. Everything else in this guide deepens these ideas.

---

[← Previous: 3.5 Package/template tools](../03_kubectl_yaml_api/05_package_template_tools.md) | [Index](../README.md) | [Next: 4.1 Pod: the atom of Kubernetes →](../04_workloads/01_pod_the_atom_of_kubernetes.md)
