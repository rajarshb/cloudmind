# 6 · Users, groups and sudo

[← Previous](05-text-processing-tools.md) · [Index](README.md) · [Next →](07-processes-and-signals.md)

The kernel knows only numbers: UID (user ID) and GID (group ID). Names are mapped by files in `/etc` (or LDAP/SSSD in corporate fleets). UID 0 is root. System/service accounts usually have UIDs below 1000; humans from 1000.

**/etc/passwd — one line per user (world-readable)**

```text
alice:x:1001:1001:Alice Ng,,,:/home/alice:/bin/bash
①    ② ③   ④   ⑤            ⑥           ⑦
```

**What each numbered field means:**

- **①** Username.
- **②** `x` = password hash is in `/etc/shadow` (readable only by root).
- **③** UID.
- **④** Primary GID.
- **⑤** GECOS comment (full name).
- **⑥** Home directory.
- **⑦** Login shell. `/usr/sbin/nologin` or `/bin/false` blocks interactive login — standard for service accounts.

**/etc/shadow**

```text
alice:$y$j9T$Fz…$Qm…:20070:0:99999:7:::
name : hash ($y$ = yescrypt, $6$ = SHA-512) : last change (days since 1970) : min : max : warn : inactive : expire
A hash of "!" or "*" means login by password is disabled (keys may still work).
```

**Managing users**

```bash
$ id alice                      # uid=1001(alice) gid=1001(alice) groups=1001(alice),27(sudo),999(docker)
$ sudo useradd -m -s /bin/bash -G docker bob
$ sudo usermod -aG sudo bob     # -a = append! without it, other groups are removed
$ sudo passwd bob ; sudo chage -l bob
$ getent passwd bob            # works with LDAP/SSSD too, unlike grep /etc/passwd
$ who ; w ; last -n 20 ; lastb  # who's on, what they run, login history, failed logins
```

Group changes apply at next login (the process's group list is set at login). Use `newgrp docker` or re-login.

## sudo

`sudo` runs one command as another user (root by default) after checking `/etc/sudoers` and `/etc/sudoers.d/*`. Always edit with `visudo` — it syntax-checks; a broken sudoers file locks everyone out of sudo. Example rule: `%deploy ALL=(root) NOPASSWD: /usr/bin/systemctl restart myapp` — members of group deploy may restart only that service. `sudo -l` shows what you're allowed. Every sudo call is logged (`journalctl _COMM=sudo` or `/var/log/auth.log`/`secure`).

> [!IMPORTANT]
> **Interview check — chapter 6**
>
> **Q: Real UID vs effective UID?** Real UID = who started the process. Effective UID = whose permissions are checked right now. They differ for setuid programs: running `passwd` as alice gives real=1001, effective=0. There's also a saved set-UID so a program can drop and regain privilege.
>
> **Q: `su` vs `sudo`?** `su` switches to another user and needs *that user's* password; `sudo` needs *your* password, is fine-grained per command, and is audited. Production standard is sudo with no shared root password.

---

[← Previous](05-text-processing-tools.md) · [Index](README.md) · [Next →](07-processes-and-signals.md)
