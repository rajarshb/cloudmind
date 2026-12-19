[← Back to index](../README.md)

# 14.3 Important numbers
| Item | Value |
|---|---|
| Default terminationGracePeriodSeconds | 30 s |
| Default taint toleration for not-ready/unreachable | 300 s |
| Max CrashLoop backoff | 5 min |
| Rolling update default | maxSurge 25 % / maxUnavailable 25 % |
| revisionHistoryLimit (Deployment) | 10 |
| Job backoffLimit default | 6 |
| NodePort range | 30000-32767 |
| HPA sync / scale-down stabilization / tolerance | 15 s / 300 s / 10 % |
| CA scale-down idle | 10 min at <50 % utilization |
| etcd default / recommended max DB | 2 GiB / 8 GiB |
| Object size limit (etcd request) | ~1.5 MiB (ConfigMap/Secret 1 MiB) |
| Tested scale limits | 5,000 nodes, 150,000 pods, 300,000 containers, ≤110 pods/node default |
| kubeadm cert validity | 1 year (CA 10 y) |
| kube-system critical priority values | 2,000,000,000 / 2,000,001,000 |
| Default eviction hard thresholds | memory.available<100Mi, nodefs<10 %, imagefs<15 %, inodes<5 % |
| VXLAN overhead | ~50 bytes |
| Kubelet image GC | start 85 % / target 80 % disk |
| Release cadence / support | ~3 minors per year, latest 3 minors patched (~14 months) |

---

[← Previous: 14.2 "Why is my pod not X?" quick map](../14_cheat_sheets/02_why_is_my_pod_not_x_quick_map.md) | [Index](../README.md) | [Next: 14.4 Debug toolbox image & commands →](../14_cheat_sheets/04_debug_toolbox_image_and_commands.md)
