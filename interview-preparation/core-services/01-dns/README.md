# Part 1: DNS

The Domain Name System turns names into addresses and, in Active Directory, into the locations of services. It is the first thing every other service in this handbook depends on.

## What you will learn

- Why the namespace is a tree and who owns each branch
- Stub, recursive and authoritative servers, and how referrals work
- Every step of a full recursive lookup, plus caching and TTLs
- Record types, with SRV records in depth
- Zones, forwarding, split-horizon and DNSSEC
- Linux resolver behaviour and a troubleshooting flow

## Chapters

- [1.1 Why DNS exists and how names are organised](1.1-why-dns-exists-and-how-names-are-organised.md)
- [1.2 Who is who: stub, recursive, authoritative](1.2-who-is-who-stub-recursive-authoritative.md)
- [1.3 Life of a query, end to end](1.3-life-of-a-query-end-to-end.md)
- [1.4 Records: what a zone actually contains](1.4-records-what-a-zone-actually-contains.md)
- [1.5 Zones, updates, forwarding, split-horizon and DNSSEC](1.5-zones-updates-forwarding-split-horizon-and-dnssec.md)
- [1.6 DNS on Linux, troubleshooting and interview drill](1.6-dns-on-linux-troubleshooting-and-interview-drill.md)
- [1.7 Under the hood: bytes, lookup algorithm, cache safety and AD’s secure updates](1.7-under-the-hood-bytes-lookup-algorithm-cache-safety-and.md)

[Back to index](../README.md)
