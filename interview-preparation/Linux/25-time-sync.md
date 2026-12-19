# 25 · Deep dive: time, clocks and synchronization

[← Previous](24-virtual-networking-lab.md) · [Index](README.md) · [Next →](26-gpu-ai-infrastructure.md)

## Start from zero: why computer clocks disagree

Every computer keeps time by counting the ticks of a **quartz crystal oscillator**. Crystals are cheap but imperfect: they run a few to a hundred parts per million (ppm) fast or slow, and the rate changes with temperature. 20 ppm sounds tiny, but it is **1.7 seconds per day**. Left alone, a fleet of servers drifts apart by seconds within days and minutes within months.

Linux represents time as **seconds since 1 January 1970 UTC** (the Unix epoch), regardless of time zone — time zones are only applied when displaying (`date` vs `date -u`). Servers should run in UTC so logs from different places line up.

The fix for drift is to continuously compare the local clock with more accurate clocks over the network and correct it gently: that is **NTP** (Network Time Protocol), implemented on modern Linux by **chrony**. At the top of the hierarchy are atomic clocks and GPS receivers; each server synchronised to them can serve time to others. When even NTP's millisecond accuracy isn't enough, **PTP** uses hardware timestamps to reach microseconds or better.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

Distributed systems quietly assume every machine agrees on the time. When they don't, you get TLS failures, authentication errors, wrong log ordering and even data loss. Time is a favourite IC5/IC6 topic because it connects the kernel, networking and distributed-systems design.

## The clocks on a Linux box

| Clock | What it is | Use it for |
|---|---|---|
| RTC (hardware clock) | Battery-backed chip; read at boot (`hwclock`). Should be kept in UTC | Only for boot |
| `CLOCK_REALTIME` | Wall-clock time (what `date` shows). Can jump backwards or forwards when set or stepped | Timestamps for humans, logs, certificates |
| `CLOCK_MONOTONIC` | Counts up steadily from an arbitrary point; never jumps (but is slewed by NTP) | **Timeouts, durations, rate limits** — using wall time for these is a classic bug when the clock steps |
| `CLOCK_BOOTTIME` | Monotonic that includes time suspended | Laptops, mobile |
| clocksource | The hardware counter the kernel reads: `tsc` (CPU timestamp counter), `kvm-clock`, `hpet` | `cat /sys/devices/system/clocksource/clocksource0/current_clocksource`. Falling back from tsc to hpet makes `clock_gettime` dramatically slower |

## How NTP measures offset

<p align="center"><img src="assets/24-ntp-four-timestamps.svg" alt="NTP four timestamps" width="760"></p>

*Figure: Four timestamps cancel out the network delay, assuming the path is symmetric. Any asymmetry between the outbound and return paths becomes offset error — up to half the round trip — which is why nearby servers with low delay give better time.*

> **Animation:** A yellow dot carries the NTP request and reply, marking where timestamps t1 to t4 are taken. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

The client **slews** the clock (runs it slightly fast or slow, max 500 ppm in classic NTP, so a 1-second error takes over half an hour to fix) to avoid jumps, and **steps** it only when the error is large and policy allows (chrony's `makestep`, typically only during boot). **Stratum** is the distance from a reference clock: stratum 0 = GPS/atomic clock, stratum 1 = server attached to it, and so on.

## chrony: reading its output

**chronyc tracking**

```text
Reference ID    : A9FEA97B (169.254.169.123)  ①
Stratum         : 4
Ref time (UTC)  : Sat Dec 19 10:41:58 2026
System time     : 0.000012843 seconds fast of NTP time  ②
Last offset     : -0.000004211 seconds
RMS offset      : 0.000021007 seconds    ③
Frequency       : 12.418 ppm slow        ④
Residual freq   : -0.001 ppm
Skew            : 0.019 ppm
Root delay      : 0.000412 seconds       ⑤
Root dispersion : 0.000301 seconds
Update interval : 16.1 seconds
Leap status     : Normal                 ⑥
```

**What each numbered field means:**

- **①** **The source currently followed.** 169.254.169.123 is the AWS Time Sync Service (link-local, available in every VPC); GCP uses metadata.google.internal, Azure its host via PTP/VMICTimeSync.
- **②** **Current error**: 12.8 µs fast. chrony is slewing it away.
- **③** **RMS offset**: long-term average error — the number to graph and alert on (e.g. &gt; 10 ms).
- **④** **Frequency**: how much the local oscillator drifts (12 ppm ≈ 1 s/day uncorrected). chrony compensates continuously.
- **⑤** **Root delay / dispersion**: accumulated delay and uncertainty back to the stratum-0 reference. Maximum error ≈ root dispersion + root delay / 2.
- **⑥** **Leap status**: "Normal", "Insert second", "Delete second", or "Not synchronised" — the last one should page someone on infra that depends on time.

**chronyc sources -v (legend trimmed)**

```text
MS Name/IP address         Stratum Poll Reach LastRx Last sample
===============================================================================
①^* 169.254.169.123               3   ②4   ③377    11   +1104ns[+1211ns] +/-  ④262us
^- time.cloudflare.com           3   6   377    42   -312us[ -312us] +/- 9851us
⑤^? 10.0.0.53                     0   7     0     -     +0ns[   +0ns] +/-    0ns
```

**What each numbered field means:**

- **①** `^` = server; `*` = currently selected; `+` = combined with the selected one; `-` = acceptable but not used; `x` = falseticker (disagrees with the majority); `~` = too variable.
- **②** **Poll** interval as a power of two: 4 → every 16 s.
- **③** **Reach**: octal bitmap of the last 8 polls. 377 = all 8 answered. 0 = never reached (firewall blocking UDP 123?).
- **④** **Error bound** for this source: ±262 µs, much tighter than the public server's ±9.8 ms.
- **⑤** `?` = unreachable. Configure at least 3–4 sources so one bad clock can be outvoted.

**Time toolkit**

```bash
$ timedatectl                      # 'System clock synchronized: yes', 'NTP service: active', RTC in local TZ should be 'no'
$ chronyc sourcestats ; chronyc makestep    # per-source drift; force an immediate step (careful in prod)
$ grep -E '^(server|pool|makestep|leapsec)' /etc/chrony.conf /etc/chrony/chrony.conf 2>/dev/null
# typical: pool 2.pool.ntp.org iburst   |   makestep 1.0 3  (step only if >1 s, only in first 3 updates)
$ ethtool -T eth0                  # hardware timestamping support (needed for PTP)
```

## Why clock skew breaks things

| System | Tolerance | Failure you'll see |
|---|---|---|
| TLS | Certificate notBefore / notAfter | Clock behind: a freshly issued cert is "not yet valid"; clock ahead: certs look expired. OCSP responses rejected |
| Kerberos / Active Directory | 5 minutes by default | "Clock skew too great" — logins and NFS-with-Kerberos fail |
| Cloud APIs (signed requests) | ≈ 5–15 minutes | AWS `RequestTimeTooSkewed`, signature-expired errors |
| JWT / OAuth tokens, TOTP 2FA | Seconds to a few minutes (exp, nbf, iat) | Tokens rejected as expired or not yet valid; 2FA codes fail |
| Distributed databases | CockroachDB default max offset 500 ms; Spanner uses TrueTime with explicit uncertainty bounds | Node shuts itself down, or transactions wait out the uncertainty; with naive last-write-wins (Cassandra), a node with a fast clock makes its writes "win" and newer writes get lost |
| Leases and leader election | Lease duration vs clock-rate drift | Two leaders at once if one node's clock runs fast (the reason good designs use monotonic clocks plus safety margins or fencing tokens) |
| Logs, tracing, metrics | Milliseconds | Events appear out of order across hosts; incident timelines lie |
| Build systems (make) | File mtimes | "Clock skew detected" warnings, files not rebuilt |

## Leap seconds

Earth's rotation is irregular, so UTC occasionally inserts a leap second: `23:59:59 → 23:59:60 → 00:00:00`. POSIX time can't represent 23:59:60, so the kernel either repeats a second (the clock goes backwards by one second in effect) or the time daemon **smears** it — slowing the clock slightly over many hours so no second repeats.

- **2012 incident**: a kernel bug in the leap-second insertion left high-resolution timers in a bad state; applications using futexes with timeouts (Java, MySQL, Hadoop) spun at 100% CPU across many companies until clocks were reset. It's the textbook example of time bugs causing fleet-wide outages.
- **Smearing**: Google, AWS and others smear over 24 hours (linear smear, noon to noon). Never mix smeared and non-smeared sources in one fleet: during the smear they disagree by up to 0.5 s. chrony supports `leapsecmode slew` and `smoothtime`.
- The last leap second was at the end of 2016, and the international timekeeping body (CGPM) voted in 2022 to stop adding them by 2035 — but systems must still handle the leap flag correctly until then.

## PTP: when milliseconds aren't enough

The Precision Time Protocol (IEEE 1588) reaches sub-microsecond accuracy using **hardware timestamps** taken by the NIC as packets go on and off the wire, plus PTP-aware switches that correct for their own delay. On Linux, `ptp4l` disciplines the NIC's PTP hardware clock (`/dev/ptp0`) and `phc2sys` copies it into the system clock; chrony can also use a PHC as a reference. Used for trading, telecom, and increasingly for databases and AI clusters; several clouds now offer PTP-backed clocks on newer instances.

> [!IMPORTANT]
> **Interview check — chapter 25**
>
> **Q: Your service's request timeouts fired early for every in-flight request at 02:00. What do you suspect?** A wall-clock step: NTP (or someone) stepped CLOCK_REALTIME forward, and the code computes timeouts from wall time. Check `journalctl -u chronyd` for "System clock wrong by … stepped". Fix the code to use a monotonic clock for durations and configure `makestep` so steps only happen at boot.
>
> **Q: Why can't NTP give you perfect time across a fleet?** It assumes symmetric network paths; asymmetry becomes error of up to half the round-trip time. Queuing jitter, oscillator drift between polls, and the reference's own error add up. Typical results: sub-millisecond in a datacentre with nearby sources, milliseconds over the internet. For tighter bounds use PTP with hardware timestamping, and design systems to tolerate a known bound (like Spanner's TrueTime) instead of assuming zero skew.

---

[← Previous](24-virtual-networking-lab.md) · [Index](README.md) · [Next →](26-gpu-ai-infrastructure.md)
