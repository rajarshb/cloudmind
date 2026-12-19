[← Back to index](../README.md)

# 15.3 Leader election with Leases

**Plain-English summary:** you run several copies of a controller for availability, but only one may act at a time or they'd conflict. They compete for a small shared **Lease** object. The holder keeps *renewing* it every couple of seconds; if it crashes or stalls and stops renewing, another copy notices the lease expired and takes over. Subtle risk: a *paused* old leader may briefly still believe it's in charge (so critical actions need safeguards).

Active/standby controllers (controller-manager, scheduler, operators) elect a leader by renewing a `coordination.k8s.io/v1 Lease` (`holderIdentity`, `renewTime`). Typical defaults: lease duration 15 s, renew deadline 10 s, retry period 2 s. A paused or partitioned leader can lose the lease; **fencing** matters because the old leader may still act briefly.
```mermaid
sequenceDiagram
  participant A as Instance A
  participant L as Lease object
  participant B as Instance B
  A->>L: acquire, holderIdentity A
  loop every retry period
    A->>L: renew
    B->>L: read, held by A, wait
  end
  Note over A: A crashes or is partitioned
  B->>L: lease expired, take over as B
  B->>B: start controllers
```

---

[← Previous: 15.2 List/Watch, resourceVersion, bookmarks and 410 Gone](../15_advanced_internals/02_list_watch_resourceversion_bookmarks_and_410.md) | [Index](../README.md) | [Next: 15.4 API Priority and Fairness (APF) →](../15_advanced_internals/04_api_priority_and_fairness_apf.md)
