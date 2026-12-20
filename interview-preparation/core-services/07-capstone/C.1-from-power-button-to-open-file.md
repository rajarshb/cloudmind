# C.1 From power button to open file

*Capstone: One morning, end to end*

> **Start from zero**
>
> Read this chapter last. Each step below is a chapter you have already studied. If a step feels unfamiliar, follow the label back to the chapter. Press *Play* to watch the story unfold.

```mermaid
sequenceDiagram
    participant p_l as Laptop<br/>domain joined
    participant p_d as DNS<br/>AD-integrated
    participant p_c as Domain controller<br/>KDC, LDAP, SYSVOL
    participant p_f as File server<br/>SMB, fs1
    Note over p_l,p_f: A. THE LAPTOP JOINS THE NETWORK
    p_l->>p_d: 1. SRV: _ldap._tcp.dc._msdcs
    p_d-->>p_l: 2. dc1.corp.example.com + address
    p_l->>p_c: 3. CLDAP ping (UDP 389)
    p_c-->>p_l: 4. Site = London, I am a DC + GC
    Note over p_l,p_f: B. PRIYA SIGNS IN
    p_l->>p_c: 5. AS-REQ + {timestamp}Ku
    p_c-->>p_l: 6. AS-REP: TGT with PAC
    p_l->>p_c: 7. TGS-REQ host/laptop, reply
    Note over p_l,p_f: C. POLICY IS APPLIED
    p_l->>p_c: 8. LDAP: gPLink + GPO versions
    p_l->>p_c: 9. SMB: read \\corp\SYSVOL files
    Note over p_l,p_f: D. PRIYA OPENS \\FS1\PROJECTS
    p_l->>p_d: 10. A record: fs1
    p_d-->>p_l: 11. 10.30.20.10
    p_l->>p_c: 12. TGS-REQ for cifs/fs1
    p_c-->>p_l: 13. Service ticket + SKsvc
    p_l->>p_f: 14. NEGOTIATE (dialect, signing)
    p_l->>p_f: 15. SESSION_SETUP: AP-REQ
    Note over p_f: 16. Open ticket, build access token
    p_f-->>p_l: 17. Session OK + Session ID
    p_l->>p_f: 18. TREE_CONNECT, CREATE, READ
    p_f-->>p_l: 19. File data
```

**Step by step**


**A. The laptop joins the network**

1. **SRV: \_ldap.\_tcp.dc.\_msdcs.** **DNS (Part 1).** The laptop has no list of DCs. It asks DNS for the service records every DC registered. This works only if the laptop’s DNS server is the AD DNS server.
2. **dc1.corp.example.com + address.** SRV records with glue-style address records come back. DNS has done its job; everything after depends on this answer.
3. **CLDAP ping (UDP 389).** **AD (chapter 4.3).** The laptop asks dc1 which site it is in and what dc1 can do.
4. **Site = London; I am a DC + GC.** The laptop now knows its nearest DC and caches it.

**B. Priya signs in**

5. **AS-REQ + {timestamp}Ku.** **Kerberos AS exchange (chapter 3.4).** Priya types her password; the laptop derives her key and proves knowledge by encrypting the time.
6. **AS-REP: TGT with PAC.** A TGT sealed with the krbtgt key and carrying her group SIDs, plus the session key she can read.
7. **TGS-REQ host/laptop; reply.** **Kerberos TGS exchange (chapter 3.5).** The laptop gets a ticket to itself so it can validate the PAC. A token with her SIDs is built; the desktop appears.

**C. Policy is applied**

8. **LDAP: gPLink + GPO versions.** **LDAP (Part 2) via AD (chapter 4.6).** Authenticated by Kerberos (SASL GSSAPI), the laptop reads which GPOs link to its site, domain and OU.
9. **SMB: read \\\\corp\\SYSVOL files.** **SMB (Part 5).** The policy files live in SYSVOL, an SMB share on the DC. To read them the laptop obtains a service ticket for `cifs/dc1` and runs the whole SMB staircase. Settings are applied.

**D. Priya opens \\fs1\projects**

10. **A record: fs1.** **DNS again.** The name must resolve to an address, and the exact name used becomes the SPN.
11. **10.30.20.10.** An address is returned and cached for its TTL.
12. **TGS-REQ for cifs/fs1.** **Kerberos TGS (chapter 3.5).** The laptop shows its TGT and authenticator and asks for a ticket for `cifs/fs1.corp.example.com`. The KDC checks the TGT, looks up the SPN, and builds a ticket sealed with fs1’s key. It does not check whether she may use the share.
13. **Service ticket + SKsvc.** The ticket is sealed for fs1 and cached on the laptop with the new session key.
14. **NEGOTIATE (dialect, signing).** **SMB staircase (chapter 5.3).** TCP 445 is open; the two sides agree on SMB 3.1.1.
15. **SESSION\_SETUP: AP-REQ.** **Kerberos AP exchange (chapter 3.6).** The ticket and authenticator ride inside SESSION\_SETUP.
16. **Open ticket, build access token.** fs1 decrypts the ticket with its keytab, checks the authenticator, reads the PAC and builds the token. It has not contacted the DC.
17. **Session OK + Session ID.** Signing keys derive from the session key. Everything that follows is tamper-evident.
18. **TREE\_CONNECT, CREATE, READ.** The share ACL is checked, then the file ACL. Both must allow.
19. **File data.** Priya sees her spreadsheet. Authentication was Kerberos, authorisation was the file server’s own ACLs, and the whole chain started with a DNS lookup.

*Figure:* **The full morning.** DNS locates the domain controller, Kerberos authenticates, LDAP and SMB deliver policy, then DNS and Kerberos run again for the file server, whose SMB service validates the ticket and enforces permissions.

## The failure map

When something breaks, ask which stage in the story has stopped. The symptom usually names it.

| Stage that fails | What users report | First test |
|---|---|---|
| **DNS** | “Domain not found”, nothing resolves, join fails, long hangs | Resolve the SRV record and the host name |
| **DC locator / sites** | Slow logon in one place, wrong DC used | Which DC and site does the client report? |
| **Kerberos AS** | Bad password, clock skew, “cannot find KDC” | Request a TGT manually |
| **Kerberos TGS** | Falls back to NTLM, “server not found in database” | Request a service ticket for the SPN |
| **LDAP** | Cannot find users or groups, TLS errors, code 49 or 50 | Bind, then search with the same identity as the app |
| **Replication** | Different answers from different DCs | Compare replication status across DCs |
| **SMB** | Access denied, path not found, file in use | Which stage of the staircase returns the error? |

## One-page reference

| Service | Ports | What proves identity | What it stores or serves |
|---|---|---|---|
| **DNS** | 53 UDP/TCP | Nothing by default; DNSSEC signs data | Zones of records, SRV for services |
| **LDAP** | 389, 636, 3268 | Bind: password, certificate or Kerberos | Tree of entries and attributes |
| **Kerberos** | 88, 464 | Tickets sealed with long-term keys | Keys of principals; issues tickets |
| **Active Directory** | All of the above, plus 135 and RPC | Kerberos, with NTLM fallback | Replicated directory, SYSVOL, policy |
| **SMB** | 445 | Kerberos or NTLM in Session Setup | Files, folders, named pipes |

## Mastery checklist

You have the material when you can do each of these out loud, without notes, using a whiteboard.

1. Draw the DNS resolution of a name from a cold cache and say what each server returns.
2. Take any LDAP entry apart: DN, RDN, object classes, attributes, and write a filter for “active people in group X”.
3. Explain the three Kerberos exchanges, and for the TGS exchange list what the KDC checks, in order, and which key opens each envelope.
4. Say why a service never needs to contact the KDC, and what breaks when a keytab is stale.
5. Explain how a client finds a domain controller and why a missing subnet makes logons slow.
6. Describe AD replication, the five FSMO roles, and why a changed group takes a new logon to appear in a token.
7. Walk the SMB staircase and say where the share ACL and the file ACL are each checked.
8. Given a one-line symptom, name the most likely layer and the first command you would run.

---

[&larr; 6.7 Designing for availability, and what hardening breaks first](../06-how-it-fits-together/6.7-designing-for-availability-and-what-hardening-breaks-fi.md) | [Index](../README.md)
