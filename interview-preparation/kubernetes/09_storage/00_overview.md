[← Back to index](../README.md)

# Part 9: Storage

## Why storage needs its own part (plain English)

A container's own filesystem **disappears when the container is replaced**. That's fine for stateless apps, but databases, uploads, and queues must keep data. Kubernetes separates *what an app needs* ("50 GB of fast disk") from *how it's provided* (an AWS EBS volume, a Google Persistent Disk, an NFS share, a Ceph cluster).

---

[← Previous: Check yourself (Part 8)](../08_networking/16_check_yourself_part_8.md) | [Index](../README.md) | [Next: 9.1 Model →](../09_storage/01_model.md)
