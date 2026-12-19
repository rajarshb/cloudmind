[← Back to index](../README.md)

# 5.3 Downward API

**In plain English:** a way for a container to learn **facts about itself** without calling the API: its own Pod name, namespace, IP, node name, labels, and its CPU/memory limits. Expose them as environment variables or files. Useful for logging ("which Pod am I?"), and to size things like JVM heap from the container's memory limit.

Expose pod metadata to containers via env (`fieldRef`, `resourceFieldRef`) or volume files: name, namespace, IP, labels, annotations, node name, requests/limits.

---

[← Previous: 5.2 Secrets](../05_config_secrets_resources/02_secrets.md) | [Index](../README.md) | [Next: 5.4 Resource model: requests, limits, allocatable →](../05_config_secrets_resources/04_resource_model_requests_limits_allocatable.md)
