# 17 · Security essentials

[← Previous](16-bash-scripting.md) · [Index](README.md) · [Next →](18-performance-tuning.md)

## Start from zero: security ideas you need first

- **Authentication vs authorization.** Authentication proves *who* you are (password, key, certificate). Authorization decides *what* you may do (file permissions, sudo rules, SELinux policy). Most incidents involve getting one of them wrong.
- **Hashing.** A one-way function: easy to compute from a password, practically impossible to reverse. Systems store salted, deliberately slow hashes, never passwords, so a stolen `/etc/shadow` doesn't reveal passwords directly.
- **Public-key cryptography.** You generate a key pair: a **private key** you never share and a **public key** you can give to anyone. Something signed with the private key can be verified with the public key. SSH login works this way: the server stores your public key and asks your client to sign a fresh challenge; only the holder of the private key can. TLS certificates are public keys vouched for by a certificate authority.
- **Least privilege.** Give every user and service the minimum access it needs, so a compromise can't spread.
- **Defence in depth.** Assume each layer will fail sometimes: network firewalls, SSH hardening, sudo policy, file permissions, capabilities, seccomp, SELinux/AppArmor and auditing each catch what the others miss.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

## SSH: how it works and how to debug it

#### Step-by-step: SSH connection setup

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
sequenceDiagram
    autonumber
    participant C as ssh client
    participant S as sshd
    C->>S: TCP SYN to :22, handshake
    S-->>C: SSH-2.0 version string
    C->>S: SSH-2.0 version string
    C->>S: KEXINIT - supported kex, ciphers, MACs, host key types
    S-->>C: KEXINIT
    C->>S: ECDH public value (curve25519)
    S-->>C: ECDH value + host key + signature
    C->>C: verify host key against ~/.ssh/known_hosts
    Note over C,S: shared session keys derived - everything below is encrypted
    C->>S: userauth publickey - signature over session id
    S->>S: check ~/.ssh/authorized_keys or SSH CA, PAM account
    S-->>C: USERAUTH_SUCCESS
    C->>S: open session channel, request pty + shell
    S-->>C: login shell running
```

1. **TCP connect** — Client connects to port 22. sshd (listening) accepts and forks a per-connection process.
2. **Version + algorithm negotiation** — Both send version strings, then agree on key exchange (e.g. curve25519), host key type, cipher (chacha20-poly1305 / aes-gcm) and MAC.
3. **Key exchange + host key check** — Diffie-Hellman style exchange produces a shared session key that never crosses the wire. The server signs the exchange with its host key; the client checks it against ~/.ssh/known_hosts. A mismatch prints the "REMOTE HOST IDENTIFICATION HAS CHANGED" warning (rebuilt host or a man-in-the-middle).
4. **User authentication** — Inside the encrypted channel, the client proves identity. Public key: it signs a challenge with its private key; the server verifies it against ~/.ssh/authorized_keys. Alternatives: password, certificates (signed by a trusted SSH CA — common at large companies), Kerberos/GSSAPI.
5. **Session** — PAM account/session checks run, a pseudo-terminal is allocated, and your login shell starts. Channels multiplex the shell, port forwards and agent forwarding over one connection.

**SSH toolkit**

```bash
$ ssh-keygen -t ed25519 -C "raj@laptop"
$ ssh-copy-id user@host                   # appends pubkey to ~/.ssh/authorized_keys
$ ssh -vvv user@host                      # verbose: which keys offered, where it fails
$ ssh -J bastion user@private-host        # jump host
$ ssh -L 5432:db.internal:5432 bastion    # local port forward
$ sudo sshd -t                            # test sshd_config before restarting (don't lock yourself out)
# Hardening in /etc/ssh/sshd_config: PasswordAuthentication no, PermitRootLogin no, AllowGroups ssh-users
```

"Permission denied (publickey)" checklist: right user and key (`-vvv` shows offered keys); `~/.ssh` is `700` and `authorized_keys` `600`, home not group-writable (sshd's StrictModes refuses otherwise); key in the right file; server logs `journalctl -u ssh` / `/var/log/auth.log`; SELinux context on the file (`restorecon -Rv ~/.ssh`).

## Layers of defence

| Mechanism | What it does | Commands |
|---|---|---|
| DAC (rwx) | Owner-based discretionary permissions | `chmod`, `chown` |
| Capabilities | Root's power split into ~40 pieces: `CAP_NET_BIND_SERVICE` (ports &lt;1024), `CAP_SYS_ADMIN` (huge), `CAP_NET_ADMIN`… | `getcap`, `setcap`, `capsh --print`, `grep Cap /proc/PID/status` |
| SELinux / AppArmor (MAC) | Mandatory policy: even root confined by labels/profiles | `getenforce`, `ls -Z`, `ausearch -m avc -ts recent`, `audit2why`, `restorecon`; `aa-status` |
| seccomp | Filters which syscalls a process may make (Docker default profile) | `grep Seccomp /proc/PID/status` |
| auditd | Kernel audit log of syscalls/file access | `auditctl -w /etc/passwd -p wa`, `ausearch` |
| Patching | CVE fixes; kernel needs a reboot (or livepatch) | `apt list --upgradable`, `dnf updateinfo`, `needs-restarting -r` |

> [!WARNING]
> **Never disable SELinux to "fix" a problem** in an interview answer. Say: check `ausearch -m avc`, fix the label with `restorecon`/`semanage fcontext` or set the right boolean (`setsebool -P httpd_can_network_connect on`).

### Deep dive: layers a request passes before touching a file

```mermaid
flowchart LR
    U["User / service"] --> SSH["sshd: keys/certs, PAM, AllowGroups"]
    SSH --> SUDO["sudo policy (sudoers)"]
    SUDO --> CAP["capabilities (CAP_*)"]
    CAP --> SEC["seccomp syscall filter"]
    SEC --> DAC["DAC rwx + ACLs"]
    DAC --> MAC["SELinux / AppArmor (MAC)"]
    MAC --> AUD["auditd records the access"]
```

---

[← Previous](16-bash-scripting.md) · [Index](README.md) · [Next →](18-performance-tuning.md)
