[← Back to index](../README.md)

# 1.7 Hand-build a "container" (understand there is no magic)

**Why do this?** To prove there is no magic. After this exercise you will *feel* that a container is "a process + namespaces + cgroup limits + a directory used as root." You will not do this at work, but it makes every later explanation click, and interviewers love candidates who can explain what `runc` does under the hood.

**What each step shows:**
1. *Root filesystem*: an image is just a folder of files (exported from Alpine).
2. *unshare + chroot*: start a shell with new private namespaces and make that folder its `/`.
3. *cgroup*: place that shell into a resource group with CPU and memory caps.

```bash
# 1. Root filesystem
mkdir -p /tmp/rootfs && docker export $(docker create alpine) | tar -C /tmp/rootfs -xf -
# 2. Namespaces + chroot
sudo unshare --pid --fork --mount --uts --ipc --net --mount-proc=/tmp/rootfs/proc \
     chroot /tmp/rootfs /bin/sh
# 3. cgroup limit (v2) from the host
sudo mkdir /sys/fs/cgroup/demo
echo "50000 100000" | sudo tee /sys/fs/cgroup/demo/cpu.max
echo "100M"          | sudo tee /sys/fs/cgroup/demo/memory.max
echo <PID-of-shell>  | sudo tee /sys/fs/cgroup/demo/cgroup.procs
```
That is, in essence, what `runc` does (plus capabilities, seccomp, pivot_root instead of chroot, etc.).

---

[← Previous: 1.6 Docker essentials (hands-on)](../01_foundations/06_docker_essentials_hands_on.md) | [Index](../README.md) | [Next: 1.8 Security primitives inside a container →](../01_foundations/08_security_primitives_inside_a_container.md)
