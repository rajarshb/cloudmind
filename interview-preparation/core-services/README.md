# Core services: DNS, LDAP, Kerberos, Active Directory, SMB

A from-zero, concept-first handbook on the five services that almost every enterprise network depends on, written to the same pattern as the Linux guide: every chapter starts with a "Start from zero" foundation, then builds the mechanism step by step.

## How to read it

`directory-services-handbook.html` is a single self-contained file (no internet needed apart from optional web fonts). Download it and open it in a browser. GitHub shows HTML files as source, so either clone/download the repo, enable GitHub Pages for this folder, or open the raw file through an HTML previewer.

Sequence diagrams are interactive: use *Next step*, *Back* or *Play* beneath a diagram, or click any arrow. Use the browser's print function for a PDF copy (print styles are built in).

## What is in it

- **Concepts first.** Analogies and plain-language explanations before any mechanism.
- **73 diagrams**: step-through sequence diagrams, flowcharts, dependency maps, byte-level field layouts (DNS header, name compression, LDAP BER, Kerberos structures, SMB keys).
- **Deep dives** ("under the hood" chapter per service): wire formats, key derivation and key usage numbers, the PAC and its checksums, S4U delegation, NTDS database and replication metadata, SMB state tables and durable handles.
- **Part 6, how it all fits together**: dependency map, circular dependencies and cold-start recovery, failure cascades, time, names and identity as shared fabric, high availability and hardening trade-offs.
- **Troubleshooting flows and interview questions** at the end of each part, plus an end-to-end capstone that follows one login across all five services.

## Chapter index

### Part 0: Foundations

- **0.1** The big picture: five services, one story
- **0.2** The toolkit: ports, secrets, hashes, clocks

### Part 1: DNS

- **1.1** Why DNS exists and how names are organised
- **1.2** Who is who: stub, recursive, authoritative
- **1.3** Life of a query, end to end
- **1.4** Records: what a zone actually contains
- **1.5** Zones, updates, forwarding, split-horizon and DNSSEC
- **1.6** DNS on Linux, troubleshooting and interview drill
- **1.7** Under the hood: bytes, lookup algorithm, cache safety and AD’s secure updates

### Part 2: LDAP

- **2.1** What a directory is, and why LDAP exists
- **2.2** The tree: entries, DNs, attributes and schema
- **2.3** The protocol: operations and a session on the wire
- **2.4** Searching properly: base, scope and filters
- **2.5** Authentication and security: binds, TLS, SASL
- **2.6** Servers, replication, groups, Linux clients and troubleshooting
- **2.7** Under the hood: BER on the wire, the search engine, storage, passwords, replication

### Part 3: Kerberos

- **3.1** The problem Kerberos solves
- **3.2** The cast: principals, realms, the KDC and the keys
- **3.3** Keys and encryption: where the secrets come from
- **3.4** The AS exchange: from password to TGT
- **3.5** The TGS exchange, end to end: trading a TGT for a service ticket
- **3.6** The AP exchange: using the ticket at the service
- **3.7** Lifetimes, delegation and cross-realm trust
- **3.8** Kerberos on Linux: operations, errors, attacks and drill
- **3.9** Under the hood: message structures, encryption, the PAC, delegation and hardening

### Part 4: Active Directory

- **4.1** What Active Directory is
- **4.2** Logical structure: forest, domain, OU, objects
- **4.3** Sites, subnets and how a client finds a domain controller
- **4.4** Replication: keeping every DC in step
- **4.5** Authentication in AD: logon, the PAC, NTLM and trusts
- **4.6** Group Policy, SYSVOL and joining Linux to AD
- **4.7** Operating AD: troubleshooting and interview drill
- **4.8** Under the hood: the database, replication metadata, group expansion and secure channels

### Part 5: SMB

- **5.1** What SMB is
- **5.2** Protocol anatomy: messages, commands and credits
- **5.3** The life of a file access, message by message
- **5.4** Authentication and protection: NTLM, signing, encryption
- **5.5** File semantics: handles, leases, locks and permissions
- **5.6** SMB 3, DFS, Samba on Linux, troubleshooting and drill
- **5.7** Under the hood: negotiation, key derivation, server state, RPC and reconnects

### Part 6: How it all fits together

- **6.1** The dependency map: who needs whom, and for what
- **6.2** Circular dependencies and how a forest starts from nothing
- **6.3** Failure propagation: what breaks, in what order, and what keeps working
- **6.4** Time: the dependency nobody draws
- **6.5** Names: the glue that every service trusts
- **6.6** Identity: one person, nine representations
- **6.7** Designing for availability, and what hardening breaks first

### Capstone: One morning, end to end

- **C.1** From power button to open file

## Notes

Defaults quoted (ticket lifetimes, replication intervals, TTLs, tombstone lifetime) are those of a standard Active Directory and MIT Kerberos installation and can be changed by administrators.
