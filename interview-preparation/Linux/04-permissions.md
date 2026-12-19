# 4 · Permissions: who can do what

[← Previous](03-filesystem-and-inodes.md) · [Index](README.md) · [Next →](05-text-processing-tools.md)

## Start from zero: why permissions exist

Linux was designed as a **multi-user** system: many people and many services share one machine. The web server must not read the database's private keys; an intern's script must not delete system files; a compromised service should be able to damage as little as possible. The kernel enforces this with a simple question asked on every file access: **who is asking, and what does this file allow them to do?**

**Who is asking.** Every running process carries an identity given to it at login or service start: a **user ID** (UID, a number), a primary **group ID** (GID), and a list of extra groups. You never "log in" to a file; your *process* carries your identity, and every program it starts inherits it. `id` shows your current identity.

**What the file allows.** Every file stores one owner UID, one owner GID, and three sets of three switches:

- **owner (u)**: rules for the one user who owns it,
- **group (g)**: rules for members of its group,
- **others (o)**: rules for everyone else,

and each set has **r** (read), **w** (write) and **x** (execute). That's 9 bits of permission plus 3 special bits — 12 bits stored in the inode. It's coarse but cheap: checking takes a few CPU instructions, which matters when the kernel checks permissions millions of times per second.

**Office analogy:** the owner has the office key, the team (group) has a shared key to the team room, and everyone else (others) can only see the noticeboard in the corridor. Root is the building manager with a master key. The principle behind all of it is **least privilege**: give each person or service only the access it needs.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Every file has an owner user, an owner group, and three permission sets. When a process touches a file, the kernel checks in order: **are you the owner?** use owner bits. Else **are you in the group?** use group bits. Else use **others** bits. It stops at the first match — so an owner with `---` is denied even if others have `rwx`. Root (UID 0) bypasses most checks.

| Bit | Value | On a file | On a directory |
|---|---|---|---|
| r | 4 | Read contents | List names (`ls`) |
| w | 2 | Change contents | Create, delete, rename entries inside (even files you don't own!) |
| x | 1 | Run it | Enter it / traverse it (`cd`, access files by path) |

Octal: add the values per triplet. `rwxr-x---` = 7,5,0 = `750`. `rw-r--r--` = `644`.

**chmod / chown**

```bash
$ chmod 640 secret.conf         # owner rw, group r, others none
$ chmod u+x,g-w,o= deploy.sh    # symbolic: add/remove/set
$ chmod -R g+rX shared/         # capital X: execute only on dirs (and already-exec files)
$ sudo chown app:app /srv/app -R
$ namei -l /srv/app/conf/db.yml # show perms of EVERY directory in the path
```

> [!TIP]
> **Debugging "Permission denied":** you need `x` on *every* directory in the path, plus the right bit on the file. `namei -l path` shows them all at once. Then check ACLs (`getfacl`), SELinux/AppArmor (`ls -Z`, `ausearch -m avc`), mount options (`noexec`, `ro`), and immutable flags (`lsattr`).

## Special bits

| Bit | Octal | Shows as | Effect | Example |
|---|---|---|---|---|
| setuid | 4000 | `rws------` | Program runs with the *file owner's* UID, not the caller's | `/usr/bin/passwd` (owned by root) lets users edit `/etc/shadow` |
| setgid | 2000 | `---rws---` | On files: run as file's group. On dirs: new files inherit the dir's group | Shared team directories |
| sticky | 1000 | `------rwt` | On dirs: only the file's owner (or dir owner/root) may delete/rename it | `/tmp` is `1777` |

Capital `S` or `T` means the special bit is set but the underlying `x` isn't — usually a mistake. Setuid-root binaries are a security risk: `find / -perm -4000 -type f 2>/dev/null` lists them for audits.

## umask: default permissions

New files start from `666`, new dirs from `777`; the **umask** removes bits. With umask `022`: files get `644`, dirs `755`. With `027`: files `640`, dirs `750`. It's a bit mask (AND NOT), not subtraction — the distinction matters for odd values like `umask 033` on files (666 & ~033 = 644, not 633).

## ACLs and attributes

**Beyond rwx**

```bash
$ setfacl -m u:alice:rx /srv/reports   # give one extra user access
$ getfacl /srv/reports                  # a '+' at the end of ls -l perms means ACLs exist
$ sudo chattr +i /etc/resolv.conf       # immutable: even root can't modify until -i
$ lsattr /etc/resolv.conf
```

### Deep dive: the permission decision

```mermaid
flowchart TD
    S["Process (euid, egid, groups, capabilities) opens a file"] --> R{"euid == 0 or<br/>CAP_DAC_OVERRIDE?"}
    R -->|yes| OK1["allowed (except x needs at least one x bit)"]
    R -->|no| O{"euid == file uid?"}
    O -->|yes| UO["use OWNER bits only"]
    O -->|no| G{"egid or a supplementary<br/>group == file gid?<br/>(or ACL named entry)"}
    G -->|yes| UG["use GROUP bits (masked by ACL mask)"]
    G -->|no| UOT["use OTHER bits"]
    UO --> L["LSM hooks: SELinux / AppArmor"]
    UG --> L
    UOT --> L
    L --> D{"allowed?"}
    D -->|yes| OK["fd returned"]
    D -->|no| E["EACCES / EPERM"]
```

Note that the check stops at the first matching class: owner bits are used even if "other" is more permissive. Mandatory access control (SELinux/AppArmor) runs **after** the normal check and can only further restrict.

> [!IMPORTANT]
> **Interview check — chapter 4**
>
> **Q: A user has `w` on a directory but not on a file inside it. Can they delete the file?** Yes. Deleting removes a directory entry, which is a write to the *directory*. The file's own permissions don't matter. That's exactly what the sticky bit prevents on shared directories like `/tmp`.
>
> **Q: How does `passwd` let a normal user change `/etc/shadow`, which is root-only?** The binary is setuid root. When executed, the process's effective UID becomes 0, so the kernel allows the write. The program itself enforces that you can only change your own password. Modern systems can also use file capabilities instead of full setuid.

---

[← Previous](03-filesystem-and-inodes.md) · [Index](README.md) · [Next →](05-text-processing-tools.md)
