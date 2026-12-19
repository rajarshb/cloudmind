[← Back to index](../README.md)

# Check yourself (Part 1)

1. *In one sentence, what is a container?* → A normal Linux process restricted by namespaces (what it sees), cgroups (what it uses), and a layered root filesystem from an image.
2. *Why is a container faster to start than a VM?* → No separate operating system to boot; it shares the host kernel.
3. *A container exceeds its memory limit. What happens? And its CPU limit?* → Memory: OOM kill (exit 137). CPU: throttled (slower), not killed.
4. *Why must important data not be stored in the container's own filesystem?* → The writable layer is deleted with the container; use volumes.
5. *Why is `CMD ["python","app.py"]` better than `CMD python app.py`?* → Exec form makes the app PID 1 so it receives SIGTERM directly instead of a shell swallowing it.
6. *Did Kubernetes "drop Docker support" for images?* → No; dockershim (the adapter for the Docker engine as runtime) was removed in 1.24. OCI images still run on containerd/CRI-O.

---

[← Previous: 1.8 Security primitives inside a container](../01_foundations/08_security_primitives_inside_a_container.md) | [Index](../README.md) | [Next: 2.1 What is Kubernetes? →](../02_architecture/01_what_is_kubernetes.md)
