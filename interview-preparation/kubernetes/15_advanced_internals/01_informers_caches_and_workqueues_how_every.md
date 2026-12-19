[← Back to index](../README.md)

# 15.1 Informers, caches and workqueues (how every controller really works)

**Plain-English summary:** if every controller kept asking the API server "what's the current list of Pods?", the API server would collapse. Instead each controller keeps a **local copy** (cache) of the objects it cares about and is **told** about changes through a long-lived watch. When something changes, a *key* (like `default/web`) is placed in a **queue**; workers take keys from the queue and run the reconcile loop using the *local* cache. The queue **deduplicates** (ten changes to the same object = one reconcile) and **retries with exponential backoff** on errors. This design is why Kubernetes scales to thousands of controllers.

Controllers do **not** poll the API server. client-go builds a shared **informer**: a **Reflector** does one `LIST` then a `WATCH`, feeds a **DeltaFIFO**, which updates a local thread-safe **cache (Indexer)** and fires event handlers that enqueue object keys into a **rate-limited, de-duplicating workqueue**. Workers pop a key, read desired state from the **local cache** (not the API), and reconcile. This is why thousands of controllers do not melt the API server.

```mermaid
flowchart LR
  API["kube-apiserver"] -->|"LIST then WATCH from resourceVersion"| REF["Reflector"] --> DF["DeltaFIFO"] --> INF["Informer"]
  INF --> IDX[("Indexer: local cache")]
  INF -->|"add, update, delete handlers"| WQ["Rate-limited workqueue: dedup by key"]
  WQ --> W["Worker goroutines: Reconcile key"]
  W -->|"read via lister"| IDX
  W -->|"write: create, patch, status"| API
  W -.->|"error: requeue with exponential backoff"| WQ
```

---

[← Previous: Part 15 Overview](../15_advanced_internals/00_overview.md) | [Index](../README.md) | [Next: 15.2 List/Watch, resourceVersion, bookmarks and 410 Gone →](../15_advanced_internals/02_list_watch_resourceversion_bookmarks_and_410.md)
