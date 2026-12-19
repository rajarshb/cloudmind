[← Back to index](../README.md)

# 11.4 Node-level debugging

**When to go to the node:** when Pod-level tools show nothing odd but a *whole node* misbehaves: Pods Evicted, node NotReady, strange latency on one machine. Typical culprits: disk full or out of inodes, memory pressure, the kubelet or container runtime unhealthy, CPU steal, a full `conntrack` table (kernel log line `nf_conntrack: table full`), or a slow runtime ("PLEG is not healthy" in kubelet logs). Tools: `journalctl -u kubelet`, `crictl`, `df -h/-i`, `free`, `dmesg`, and `kubectl debug node/...`.

```bash
kubectl debug node/NODE -it --image=nicolaka/netshoot     # host filesystem at /host
journalctl -u kubelet --since "10 min ago" ; journalctl -u containerd
crictl ps -a ; crictl logs <id> ; crictl stats ; crictl images
df -h ; df -i ; free -m ; vmstat 1 ; iostat -x 1 ; pidstat ; top ; dmesg -T | tail   # look for "Out of memory: Killed process", "nf_conntrack: table full", I/O errors
systemd-cgtop ; cat /proc/pressure/{cpu,memory,io}      # PSI (pressure stall info)
kubectl get --raw "/api/v1/nodes/NODE/proxy/stats/summary"   # kubelet summary API
kubectl get --raw "/api/v1/nodes/NODE/proxy/configz"        # kubelet effective config
```
Kubelet logs & PLEG: `PLEG is not healthy` = runtime slow/overloaded (too many containers, runtime hung, disk I/O) → node flaps NotReady.

---

[← Previous: 11.3 Pod status → cause → action table](../11_observability_troubleshooting/03_pod_status_cause_action_table.md) | [Index](../README.md) | [Next: 11.5 Control-plane debugging →](../11_observability_troubleshooting/05_control_plane_debugging.md)
