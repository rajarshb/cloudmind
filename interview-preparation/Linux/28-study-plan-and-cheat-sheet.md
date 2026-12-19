# 30-day study plan

[← Previous](27-interview-question-bank.md) · [Index](README.md)

| Days | Read | Do on your VM | Prove it |
|---|---|---|---|
| 1–3 | Ch 1–3 | Navigate the whole FHS; make hard and soft links and compare `ls -li`; fill a small FS's inodes with `touch` in a loop | Explain inode vs dentry and ctime without notes |
| 4–6 | Ch 4–6 | Create users/groups, a shared setgid dir, a sticky dir, a sudoers rule with visudo | Explain why `passwd` works for normal users |
| 7–9 | Ch 5, 16 | Download a sample nginx log; answer 10 questions with awk/sort/uniq; write the template script from ch 16 | Pass `shellcheck` clean |
| 10–12 | Ch 7–8 | Create a zombie (a tiny C or Python parent that never waits); write a systemd unit; break it 3 ways and read `status` | Draw the boot sequence from memory |
| 13–16 | Ch 9–10 | `stress-ng --vm 2 --vm-bytes 90%` and watch free/vmstat/PSI; trigger an OOM in a cgroup with `systemd-run -p MemoryMax=100M`; CPU-burn and read mpstat | Explain load average with D-state |
| 17–19 | Ch 11 | Add a virtual disk, build LVM, grow it online; reproduce the deleted-open-file df/du mismatch; run fio and read iostat | Explain %util on NVMe |
| 20–24 | Ch 12 | Capture your own curl with tcpdump; create TIME_WAIT and CLOSE_WAIT on purpose with Python sockets; fill a listen backlog; write iptables DROP vs REJECT and compare | Whiteboard the TCP state diagram |
| 25–26 | Ch 13–14 | Build a container with `unshare` + cgroup files; nsenter into a Docker container | Explain a container to a non-engineer and to a kernel engineer |
| 27–28 | Ch 15, 17–18 | Run all 10 commands of the 60-second checklist under three different loads; try bcc tools | Narrate a diagnosis out loud |
| 29–30 | Ch 19 + Q&A bank | Mock interviews with a friend: they break a VM, you fix it while talking | All questions ticked |
| 31–33 | Ch 20–21 | Read `/proc/PID/maps` and smaps for a real service; reserve 2 MiB huge pages and watch HugePages_*; write a tiny contended-mutex program and find it with strace and pidstat -w | Explain a TLB miss and a futex from memory |
| 34–35 | Ch 22 | Build an mdadm RAID 1 from loop devices, fail and rebuild a member; take and merge an LVM snapshot; LUKS-format a loop device; pull the network on an NFS client | Read /proc/mdstat and lvs cold |
| 36–38 | Ch 23–24 | Write the nftables ruleset with an auto-revert; build the netns/bridge/NAT lab; trace a packet with nft monitor trace; add netem loss and watch retransmits | Draw the Docker network path |
| 39–40 | Ch 25–26 | Read chronyc tracking/sources on your VM; if you can access a GPU node, decode nvidia-smi, topo -m and lspci link status | Explain NTP offset math and a slow-node hunt in a GPU cluster |

## One-page cheat sheet

> [!NOTE]
> **First look at any host**
>
> `uptime` · `dmesg -T | tail` · `vmstat 1` · `mpstat -P ALL 1` · `pidstat 1` · `iostat -xz 1` · `free -m` · `sar -n DEV 1` · `sar -n TCP,ETCP 1` · `top`

> [!NOTE]
> **Processes**
>
> `ps -ef --forest` · `ps aux --sort=-%mem` · `pgrep -af` · `kill -TERM` · `/proc/PID/{status,fd,limits,stack}` · `strace -fp` · `lsof -p`

> [!NOTE]
> **Disk**
>
> `df -hT` · `df -i` · `du -xh --max-depth=1 | sort -rh` · `lsof +L1` · `lsblk -f` · `findmnt` · `iotop -oPa`

> [!NOTE]
> **Network**
>
> `ip -br a` · `ip route get IP` · `ss -ltnp` · `ss -s` · `nstat -az` · `dig +trace` · `getent hosts` · `curl -w` · `tcpdump -nn` · `mtr`

> [!NOTE]
> **Services and logs**
>
> `systemctl status/cat/edit` · `systemctl --failed` · `journalctl -u X -f` · `journalctl -b -1 -p err` · `systemd-analyze blame`

> [!NOTE]
> **Deep-dive commands**
>
> `cat /proc/PID/maps` · `grep -i huge /proc/meminfo` · `numactl -H` · `ps -L` · `strace -f -e futex` · `filefrag -v` · `cat /proc/mdstat` · `lvs` · `nft list ruleset` · `conntrack -L` · `ip netns` · `chronyc tracking` · `nvidia-smi topo -m` · `ibstat`

> [!NOTE]
> **Numbers to remember**
>
> Exit 137 = SIGKILL · 143 = SIGTERM · 127 not found · TIME_WAIT ≈ 60 s · ephemeral ports 32768–60999 · page 4 KiB · ext4 reserve 5% · NVMe latency &lt; 1 ms · load ÷ cores

---

[← Previous](27-interview-question-bank.md) · [Index](README.md)
