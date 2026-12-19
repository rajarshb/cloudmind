# 8 · Boot process, systemd and logs

[← Previous](07-processes-and-signals.md) · [Index](README.md) · [Next →](09-memory.md)

## Start from zero: why booting is a chain

When you press the power button, RAM is empty and the CPU knows nothing about disks, filesystems or Linux. This is the **bootstrap problem** ("pulling yourself up by your bootstraps"): a program is needed to load programs, but no program is loaded yet. The solution is a chain where each stage is just smart enough to load the next, bigger one:

1. **Firmware** (UEFI, or older BIOS) is stored in a chip on the motherboard, so it is available instantly. It tests the hardware and knows how to read a disk well enough to load one small file.
2. **Boot loader** (GRUB) understands filesystems and can show a menu. Its job is to load the kernel file and a helper filesystem image into RAM and jump to the kernel.
3. **Kernel** sets up memory management, CPUs and drivers — but may not yet have the drivers needed to reach the real root disk (RAID, encryption, NVMe, network storage).
4. **initramfs**, a tiny temporary filesystem in RAM, provides those drivers and tools, mounts the real root filesystem and hands over.
5. **init** — the first user-space process, PID 1, today **systemd** — starts everything else: mounts, networking, logging, SSH, your applications. It keeps running until shutdown and is the ancestor of every process.

Two words you'll hear constantly: a **daemon** is a background program with no terminal (names often end in "d": `sshd`, `chronyd`), and a **service** is systemd's managed unit for a daemon — how to start it, restart it if it crashes, and limit its resources. Knowing which stage failed is most of boot debugging: no GRUB menu = firmware/disk problem; kernel panic = kernel or initramfs problem; "emergency mode" = something systemd needed (often a disk in /etc/fstab) is missing.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

"Walk me through what happens when a Linux server boots" is asked at almost every company. Step through it:

#### Step-by-step: Linux boot sequence

> In the interactive HTML version this is a step-through with **Previous / Next / Play** buttons. On GitHub it is shown as a Mermaid diagram followed by every step written out.

```mermaid
flowchart LR
    A["Power on<br/>UEFI / BIOS POST"] --> B["Boot loader<br/>GRUB2 from ESP"]
    B -->|"loads vmlinuz + initramfs<br/>+ kernel cmdline"| C["Kernel init<br/>mm, CPUs, IRQs, drivers"]
    C --> D["initramfs<br/>modules, LVM, LUKS, RAID"]
    D -->|"mount real root,<br/>switch_root"| E["PID 1: systemd"]
    E --> F["sysinit.target<br/>fstab mounts, udev, journald"]
    F --> G["basic.target"]
    G --> H["multi-user.target<br/>network, sshd, services"]
    H --> I["Login prompt / SSH ready"]
    D -. "failure" .-> X["dracut emergency shell"]
    F -. "bad fstab" .-> Y["emergency.target"]
```

1. **Power on, firmware** — UEFI (or legacy BIOS) runs POST: checks CPU, RAM, devices. UEFI reads its boot entries from NVRAM and loads a boot loader EFI binary from the EFI System Partition (FAT32, mounted later at /boot/efi). Legacy BIOS reads the MBR (first 512 bytes) instead.
2. **Boot loader (GRUB2)** — GRUB shows the menu, reads /boot/grub/grub.cfg, loads the kernel image (vmlinuz) and the initramfs into RAM, and passes the kernel command line (`root=UUID=… ro quiet`, see /proc/cmdline). Secure Boot verifies signatures along the way (shim → GRUB → kernel).
3. **Kernel init** — The kernel decompresses itself, sets up memory management, CPUs, interrupts, scheduler, and initializes built-in drivers. Messages go to the ring buffer (dmesg). It mounts the initramfs as a temporary root.
4. **initramfs** — A tiny userspace (systemd or dracut scripts) loads the modules needed to reach the real root: storage drivers, LVM, RAID, LUKS decryption, network for iSCSI/NFS root. It mounts the real root filesystem read-only and switch_root()s into it. Failure here = dropping into the dracut/initramfs emergency shell.
5. **PID 1: systemd** — The kernel executes /sbin/init → systemd, PID 1. It reads unit files, builds the dependency graph toward default.target (usually multi-user.target) and starts units in parallel: fsck and mounts from /etc/fstab, remount root rw, udev for devices, journald, networking, sshd, your services.
6. **Targets reached** — When multi-user.target is active, getty provides login prompts and sshd accepts connections. `systemd-analyze` shows how long each phase took; `systemd-analyze critical-chain` shows what delayed boot.

## systemd: units and states

systemd manages everything as **units**: `.service` (daemons), `.socket`, `.timer` (cron replacement), `.mount`, `.target` (groups of units, like runlevels: `multi-user.target`, `graphical.target`, `rescue.target`). It starts units in parallel, following dependencies: `Requires=`/`Wants=` (what else must exist) and `After=`/`Before=` (ordering only — they're independent!).

**A real unit file: /etc/systemd/system/api.service**

```bash
[Unit]
Description=Orders API
After=network-online.target       # order: start after network is up
Wants=network-online.target       # and pull that target in

[Service]
Type=simple                       # process in ExecStart IS the service (notify/forking/oneshot exist)
User=app
WorkingDirectory=/srv/api
EnvironmentFile=/etc/api/env
ExecStart=/srv/api/bin/server --port 8080
ExecReload=/bin/kill -HUP $MAINPID
Restart=on-failure                # auto-restart if it crashes
RestartSec=2
LimitNOFILE=65536                 # fd limit (ulimit in /etc/security doesn't apply to services!)
MemoryMax=2G                      # cgroup memory limit
CPUQuota=150%                     # 1.5 cores max

[Install]
WantedBy=multi-user.target        # 'enable' links it here so it starts at boot
```

**systemctl essentials**

```bash
$ sudo systemctl daemon-reload            # after editing unit files
$ sudo systemctl enable --now api         # start at boot AND now
$ systemctl status api
$ systemctl list-units --failed
$ systemctl cat api ; sudo systemctl edit api   # view; create override drop-in
$ systemctl list-dependencies api
$ systemd-analyze blame ; systemd-analyze critical-chain   # slow boot?
$ systemctl list-timers
```

**systemctl status api**

```text
× api.service - Orders API
     Loaded: loaded (/etc/systemd/system/api.service; ①enabled; preset: enabled)
     Active: failed (Result: ②exit-code) since Sat 2026-12-19 10:02:11 UTC; 3min ago
    Process: 4410 ExecStart=/srv/api/bin/server --port 8080 ③(code=exited, status=1/FAILURE)
   Main PID: 4410 (code=exited, status=1/FAILURE)
        CPU: 212ms
④Dec 19 10:02:11 web-01 server[4410]: listen tcp :8080: bind: address already in use
Dec 19 10:02:11 web-01 systemd[1]: api.service: Start request repeated too quickly. ⑤
```

**What each numbered field means:**

- **①** **enabled/disabled**: will it start at boot. Separate from whether it runs now.
- **②** **Result**: `exit-code` (non-zero exit), `signal` (killed, e.g. SIGKILL from OOM), `timeout`, `core-dump`, `oom-kill`.
- **③** **Exit status** from the program. 203/EXEC = binary not found or not executable; 217/USER = the User= doesn't exist; 200/CHDIR = bad WorkingDirectory.
- **④** **Last log lines**, the actual reason. Here port 8080 is taken: `ss -ltnp 'sport = :8080'` shows who holds it.
- **⑤** **Start rate limit** hit (StartLimitBurst). After fixing: `systemctl reset-failed api`.

## journalctl

**Reading logs**

```bash
$ journalctl -u api -f                  # follow one service
$ journalctl -u api --since "10 min ago" -p err
$ journalctl -b -1 -p warning           # previous boot (why did it reboot?)
$ journalctl -k | grep -i -E "oom|error|fail"   # kernel messages
$ journalctl --disk-usage ; sudo journalctl --vacuum-size=1G
$ dmesg -T | tail -50                   # kernel ring buffer, human time
```

Priorities: 0 emerg, 1 alert, 2 crit, 3 err, 4 warning, 5 notice, 6 info, 7 debug. Classic syslog files live in `/var/log` (`syslog`/`messages`, `auth.log`/`secure`, `kern.log`); `logrotate` rotates them from `/etc/logrotate.d/`.

> [!IMPORTANT]
> **Interview check — chapter 8**
>
> **Q: A service runs fine by hand but fails under systemd. What differs?** Environment (systemd gives a minimal env, no `.bashrc`, different PATH), user and working directory, resource limits (`LimitNOFILE`, not `limits.conf`), sandboxing options (`ProtectSystem`, `PrivateTmp`), SELinux context, and ordering (network not up yet → use `network-online.target`). Check `systemctl show api -p Environment,User,LimitNOFILE` and the journal.
>
> **Q: What's an initramfs for?** The kernel can't mount the real root if it needs drivers or setup (RAID, LVM, LUKS encryption, NVMe/network modules) that aren't built in. The initramfs is a small RAM filesystem with those tools; it prepares and mounts the real root, then `switch_root`s into it and execs `/sbin/init`.

---

[← Previous](07-processes-and-signals.md) · [Index](README.md) · [Next →](09-memory.md)
