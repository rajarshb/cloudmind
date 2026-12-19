[← Back to index](../README.md)

# 0.3 Ten mental models to carry through the whole guide

1. **Declarative, not imperative.** You do not say "start 3 containers." You say "I *want* 3 containers to exist." Kubernetes figures out the steps and keeps it true forever. (Like setting a thermostat to 22°C instead of manually switching the heater on and off.)
2. **Desired state vs actual state.** You write the desired state. Kubernetes observes the actual state. A **controller** (a small robot loop) constantly closes the gap. This loop is the heart of everything.
3. **Everything is an object stored in one place.** Every Pod, Service, and setting is a record in a database (called **etcd**), accessed through one front door (the **API server**).
4. **Pods are disposable.** A running unit (a Pod) can be killed and replaced at any time. Never treat one as precious. Store important data outside it.
5. **Labels connect things.** Objects find each other using sticky-note tags (labels), not fixed names or addresses.
6. **Requests are promises; limits are ceilings.** "Request" = how much I need reserved. "Limit" = the most I am allowed to use.
7. **A Service gives a stable address to unstable Pods.** Pods come and go; a Service is the permanent phone number in front of them.
8. **Security is layered and default-open.** Out of the box, any Pod can talk to any Pod. You *add* restrictions (RBAC, NetworkPolicy, policies).
9. **Kubernetes is a platform for building platforms.** You can teach it new object types (CRDs) and write your own controllers (operators).
10. **When something breaks, ask "which layer?"** DNS? Service? Pod? Node? Network? Control plane? Cloud? Good troubleshooting is walking the layers.

---

[← Previous: 0.2 The story: why Docker and Kubernetes exist](../00_beginner_primer/02_the_story_why_docker_and_kubernetes_exist.md) | [Index](../README.md) | [Next: 0.4 Linux basics you must know →](../00_beginner_primer/04_linux_basics_you_must_know.md)
