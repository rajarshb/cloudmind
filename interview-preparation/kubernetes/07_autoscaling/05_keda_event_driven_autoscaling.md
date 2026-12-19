[← Back to index](../README.md)

# 7.5 KEDA (event-driven autoscaling)

**In plain English:** KEDA (Kubernetes Event-Driven Autoscaling) scales workloads on **events from outside the cluster**: queue length (SQS, Kafka lag, RabbitMQ), a Prometheus query, a cron schedule, and 60+ more. Its special power is **scale to zero**: when there's no work, run zero Pods; when a message arrives, start one. It creates and drives an HPA for the 1-to-N part.

`ScaledObject` → creates/manages an HPA; 60+ scalers (Kafka lag, SQS, Prometheus, cron, ...). Supports **scale-to-zero** (KEDA itself activates 0↔1, HPA handles 1↔N). `ScaledJob` for per-event batch Jobs.

---

[← Previous: 7.4 Karpenter (AWS-origin, now also other clouds)](../07_autoscaling/04_karpenter_aws_origin_now_also_other_clouds.md) | [Index](../README.md) | [Next: 7.6 Autoscaling scenarios & tuning cheatsheet →](../07_autoscaling/06_autoscaling_scenarios_and_tuning_cheatsheet.md)
