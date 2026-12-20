# Core services: DNS, LDAP, Kerberos, Active Directory, SMB

A from-zero, concept-first handbook on the five services most enterprise networks depend on. Every chapter starts with a "Start from zero" foundation, then builds the mechanism step by step with diagrams, worked examples, failure modes and interview questions.

Diagrams are Mermaid, so they render directly on GitHub. An interactive version of the same material, where sequence diagrams can be stepped through one message at a time, is in [`interactive/`](interactive/directory-services-handbook.html) (download and open in a browser).

## How to read it

1. Read **Part 0** for the shared ideas (ports, shared secrets, hashes, clocks).
2. Read **DNS, LDAP, Kerberos** in order; **Active Directory** assumes all three; **SMB** assumes Kerberos.
3. Each service has an **Under the hood** chapter with wire formats and internals. Skip it on a first pass.
4. **Part 6** is the analysis of how the five depend on, and break, each other. The **Capstone** follows one login through all of them.

## Contents

### [Part 0: Foundations](00-foundations/README.md)

- [0.1 The big picture: five services, one story](00-foundations/0.1-the-big-picture-five-services-one-story.md)
- [0.2 The toolkit: ports, secrets, hashes, clocks](00-foundations/0.2-the-toolkit-ports-secrets-hashes-clocks.md)

### [Part 1: DNS](01-dns/README.md)

- [1.1 Why DNS exists and how names are organised](01-dns/1.1-why-dns-exists-and-how-names-are-organised.md)
- [1.2 Who is who: stub, recursive, authoritative](01-dns/1.2-who-is-who-stub-recursive-authoritative.md)
- [1.3 Life of a query, end to end](01-dns/1.3-life-of-a-query-end-to-end.md)
- [1.4 Records: what a zone actually contains](01-dns/1.4-records-what-a-zone-actually-contains.md)
- [1.5 Zones, updates, forwarding, split-horizon and DNSSEC](01-dns/1.5-zones-updates-forwarding-split-horizon-and-dnssec.md)
- [1.6 DNS on Linux, troubleshooting and interview drill](01-dns/1.6-dns-on-linux-troubleshooting-and-interview-drill.md)
- [1.7 Under the hood: bytes, lookup algorithm, cache safety and AD’s secure updates](01-dns/1.7-under-the-hood-bytes-lookup-algorithm-cache-safety-and.md)

### [Part 2: LDAP](02-ldap/README.md)

- [2.1 What a directory is, and why LDAP exists](02-ldap/2.1-what-a-directory-is-and-why-ldap-exists.md)
- [2.2 The tree: entries, DNs, attributes and schema](02-ldap/2.2-the-tree-entries-dns-attributes-and-schema.md)
- [2.3 The protocol: operations and a session on the wire](02-ldap/2.3-the-protocol-operations-and-a-session-on-the-wire.md)
- [2.4 Searching properly: base, scope and filters](02-ldap/2.4-searching-properly-base-scope-and-filters.md)
- [2.5 Authentication and security: binds, TLS, SASL](02-ldap/2.5-authentication-and-security-binds-tls-sasl.md)
- [2.6 Servers, replication, groups, Linux clients and troubleshooting](02-ldap/2.6-servers-replication-groups-linux-clients-and-troublesho.md)
- [2.7 Under the hood: BER on the wire, the search engine, storage, passwords, replication](02-ldap/2.7-under-the-hood-ber-on-the-wire-the-search-engine-storag.md)

### [Part 3: Kerberos](03-kerberos/README.md)

- [3.1 The problem Kerberos solves](03-kerberos/3.1-the-problem-kerberos-solves.md)
- [3.2 The cast: principals, realms, the KDC and the keys](03-kerberos/3.2-the-cast-principals-realms-the-kdc-and-the-keys.md)
- [3.3 Keys and encryption: where the secrets come from](03-kerberos/3.3-keys-and-encryption-where-the-secrets-come-from.md)
- [3.4 The AS exchange: from password to TGT](03-kerberos/3.4-the-as-exchange-from-password-to-tgt.md)
- [3.5 The TGS exchange, end to end: trading a TGT for a service ticket](03-kerberos/3.5-the-tgs-exchange-end-to-end-trading-a-tgt-for-a-service.md)
- [3.6 The AP exchange: using the ticket at the service](03-kerberos/3.6-the-ap-exchange-using-the-ticket-at-the-service.md)
- [3.7 Lifetimes, delegation and cross-realm trust](03-kerberos/3.7-lifetimes-delegation-and-cross-realm-trust.md)
- [3.8 Kerberos on Linux: operations, errors, attacks and drill](03-kerberos/3.8-kerberos-on-linux-operations-errors-attacks-and-drill.md)
- [3.9 Under the hood: message structures, encryption, the PAC, delegation and hardening](03-kerberos/3.9-under-the-hood-message-structures-encryption-the-pac-de.md)

### [Part 4: Active Directory](04-active-directory/README.md)

- [4.1 What Active Directory is](04-active-directory/4.1-what-active-directory-is.md)
- [4.2 Logical structure: forest, domain, OU, objects](04-active-directory/4.2-logical-structure-forest-domain-ou-objects.md)
- [4.3 Sites, subnets and how a client finds a domain controller](04-active-directory/4.3-sites-subnets-and-how-a-client-finds-a-domain-controlle.md)
- [4.4 Replication: keeping every DC in step](04-active-directory/4.4-replication-keeping-every-dc-in-step.md)
- [4.5 Authentication in AD: logon, the PAC, NTLM and trusts](04-active-directory/4.5-authentication-in-ad-logon-the-pac-ntlm-and-trusts.md)
- [4.6 Group Policy, SYSVOL and joining Linux to AD](04-active-directory/4.6-group-policy-sysvol-and-joining-linux-to-ad.md)
- [4.7 Operating AD: troubleshooting and interview drill](04-active-directory/4.7-operating-ad-troubleshooting-and-interview-drill.md)
- [4.8 Under the hood: the database, replication metadata, group expansion and secure channels](04-active-directory/4.8-under-the-hood-the-database-replication-metadata-group.md)

### [Part 5: SMB](05-smb/README.md)

- [5.1 What SMB is](05-smb/5.1-what-smb-is.md)
- [5.2 Protocol anatomy: messages, commands and credits](05-smb/5.2-protocol-anatomy-messages-commands-and-credits.md)
- [5.3 The life of a file access, message by message](05-smb/5.3-the-life-of-a-file-access-message-by-message.md)
- [5.4 Authentication and protection: NTLM, signing, encryption](05-smb/5.4-authentication-and-protection-ntlm-signing-encryption.md)
- [5.5 File semantics: handles, leases, locks and permissions](05-smb/5.5-file-semantics-handles-leases-locks-and-permissions.md)
- [5.6 SMB 3, DFS, Samba on Linux, troubleshooting and drill](05-smb/5.6-smb-3-dfs-samba-on-linux-troubleshooting-and-drill.md)
- [5.7 Under the hood: negotiation, key derivation, server state, RPC and reconnects](05-smb/5.7-under-the-hood-negotiation-key-derivation-server-state.md)

### [Part 6: How it all fits together](06-how-it-fits-together/README.md)

- [6.1 The dependency map: who needs whom, and for what](06-how-it-fits-together/6.1-the-dependency-map-who-needs-whom-and-for-what.md)
- [6.2 Circular dependencies and how a forest starts from nothing](06-how-it-fits-together/6.2-circular-dependencies-and-how-a-forest-starts-from-noth.md)
- [6.3 Failure propagation: what breaks, in what order, and what keeps working](06-how-it-fits-together/6.3-failure-propagation-what-breaks-in-what-order-and-what.md)
- [6.4 Time: the dependency nobody draws](06-how-it-fits-together/6.4-time-the-dependency-nobody-draws.md)
- [6.5 Names: the glue that every service trusts](06-how-it-fits-together/6.5-names-the-glue-that-every-service-trusts.md)
- [6.6 Identity: one person, nine representations](06-how-it-fits-together/6.6-identity-one-person-nine-representations.md)
- [6.7 Designing for availability, and what hardening breaks first](06-how-it-fits-together/6.7-designing-for-availability-and-what-hardening-breaks-fi.md)

### [Capstone: One morning, end to end](07-capstone/README.md)

- [C.1 From power button to open file](07-capstone/C.1-from-power-button-to-open-file.md)

Defaults quoted (ticket lifetimes, replication intervals, TTLs, tombstone lifetime) are those of a standard Active Directory and MIT Kerberos installation and can be changed by administrators.
