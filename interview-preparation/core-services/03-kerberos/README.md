# Part 3: Kerberos

Kerberos lets you prove who you are to many services without sending your password to any of them, using time-limited tickets issued by a trusted third party. It is the beating heart of Active Directory login.

## What you will learn

- The problem Kerberos solves, and the park-ticket analogy
- Principals, realms, the KDC and who holds which key
- How keys are derived and what “encrypted” means here
- The AS exchange: getting the TGT
- The TGS exchange: trading a TGT for a service ticket, in full detail
- The AP exchange: using the ticket at the service
- Lifetimes, delegation and cross-realm trust
- Linux operations, error catalogue, attacks and defences

## Chapters

- [3.1 The problem Kerberos solves](3.1-the-problem-kerberos-solves.md)
- [3.2 The cast: principals, realms, the KDC and the keys](3.2-the-cast-principals-realms-the-kdc-and-the-keys.md)
- [3.3 Keys and encryption: where the secrets come from](3.3-keys-and-encryption-where-the-secrets-come-from.md)
- [3.4 The AS exchange: from password to TGT](3.4-the-as-exchange-from-password-to-tgt.md)
- [3.5 The TGS exchange, end to end: trading a TGT for a service ticket](3.5-the-tgs-exchange-end-to-end-trading-a-tgt-for-a-service.md)
- [3.6 The AP exchange: using the ticket at the service](3.6-the-ap-exchange-using-the-ticket-at-the-service.md)
- [3.7 Lifetimes, delegation and cross-realm trust](3.7-lifetimes-delegation-and-cross-realm-trust.md)
- [3.8 Kerberos on Linux: operations, errors, attacks and drill](3.8-kerberos-on-linux-operations-errors-attacks-and-drill.md)
- [3.9 Under the hood: message structures, encryption, the PAC, delegation and hardening](3.9-under-the-hood-message-structures-encryption-the-pac-de.md)

[Back to index](../README.md)
