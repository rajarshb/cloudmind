[← Back to index](../README.md)

# 15.2 List/Watch, resourceVersion, bookmarks and 410 Gone

**Plain-English summary:** a client first **lists** everything and gets a *version number* (`resourceVersion`), then **watches** from that version to receive only changes. If the client disconnects for too long, the server may have already discarded (compacted) the old history and answers **410 Gone**; the client then has to **list again** from scratch. When thousands of clients do this at once (e.g., after an API server restart) it creates a *relist storm* that can overload the control plane.

```mermaid
sequenceDiagram
  participant C as Client
  participant API as apiserver watch cache
  participant E as etcd
  C->>API: LIST pods
  API-->>C: items plus list resourceVersion 1000
  C->>API: WATCH from resourceVersion 1000
  API-->>C: ADDED, MODIFIED, DELETED events
  API-->>C: BOOKMARK with latest resourceVersion
  Note over C,API: connection drops and etcd compacts past the client's version
  C->>API: WATCH from old resourceVersion
  API-->>C: 410 Gone
  C->>API: relist, then watch again
```
Operational meaning: after long disconnects, many clients relist at once (a **relist storm**) which hits the API server and etcd; the apiserver **watch cache** and `resourceVersion=0` reads soften this.

---

[← Previous: 15.1 Informers, caches and workqueues (how every controller really works)](../15_advanced_internals/01_informers_caches_and_workqueues_how_every.md) | [Index](../README.md) | [Next: 15.3 Leader election with Leases →](../15_advanced_internals/03_leader_election_with_leases.md)
