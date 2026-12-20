# 05 · Performance Engineering: IOPS, Latency, Throughput, Queues

> **Level:** Intermediate → IC6
> **Goal:** Reason quantitatively about storage performance, size systems, read benchmarks correctly, and find bottlenecks.

---

## 0. Start from zero: what do "fast" and "slow" actually mean for storage?

People say "the storage is slow" without saying what they mean. There are three different measurements, and mixing them up is the most common beginner mistake.

### 0.1 The three words, explained with a pizza kitchen

Imagine a pizza kitchen:

| Storage term | Kitchen equivalent | Unit |
|---|---|---|
| **Latency** | How long **one** customer waits from ordering to receiving *their* pizza | milliseconds (ms) or microseconds (µs) |
| **IOPS** | How many orders the kitchen completes **per second** | operations/second |
| **Throughput (bandwidth)** | How many **kilograms of pizza** leave the kitchen per second | MB/s or GB/s |

- A kitchen can finish 100 tiny orders a second (high IOPS) but still be slow for one customer (high latency) if every order sits in a long queue.
- One huge party order (one big sequential read) moves tons of pizza (high throughput) but counts as just one order (low IOPS).

**IO = one read or write request.** An "8 KB random read" is one IO.

### 0.2 How the three connect

```
Throughput  =  IOPS  ×  size of each IO
```
- 50,000 IOPS × 8 KB = 400 MB/s.
- 500 IOPS × 1 MB = 500 MB/s (far fewer operations, same bandwidth).

So an array "rated" for 100,000 IOPS is meaningless unless you also know the **IO size** (4 KB or 1 MB?), the **read/write mix**, and the **latency** at which it achieves that.

### 0.3 Concurrency: the part everyone forgets (Little's Law)

Take one cashier who serves a customer in 1 ms. That cashier handles **1,000 customers/second**, no matter how many are waiting. Now open 8 cashiers: 8,000/second. Storage works the same way:

```
Outstanding IOs (queue depth, QD)  =  IOPS  ×  latency (in seconds)
```
(This is **Little's Law**.) Rearranged: `IOPS = QD ÷ latency`.

**Worked example 1.** An application sends one IO at a time (QD = 1) to a fast array with 0.5 ms latency. IOPS = 1 ÷ 0.0005 = **2,000 IOPS**. You could connect the world's fastest array and a single-threaded program would still get 2,000 IOPS. *The bottleneck is the application's lack of parallelism, not the storage.*

**Worked example 2.** You want 100,000 IOPS at 0.5 ms. Required concurrency: 100,000 × 0.0005 = **50 IOs in flight at once**. So your database needs enough threads/connections to keep 50 IOs outstanding.

### 0.4 The hockey stick: why latency explodes near full load

When a device is lightly loaded, latency ≈ the time to do one IO (the **service time**). As more requests arrive, they start waiting behind each other. Queueing theory gives a simple picture:

```
response time ≈ service time ÷ (1 − utilisation)
```
- At 50% busy: 2× the service time.
- At 80% busy: 5×.
- At 95% busy: 20×.
- At 99% busy: 100×.

This is why you size storage to run at **60-70%** of its limit, not 100%: the last 30% of capacity costs you 10× latency. It is also why a sudden burst can turn a healthy system into a slow one in seconds.

### 0.5 Averages lie: percentiles and tail latency

If 99 IOs take 1 ms and 1 takes 100 ms, the **average** is ~2 ms ("great!") but one user in a hundred waits 100 ms. We therefore track **percentiles**: p50 (median), p95, p99, p99.9. If a web page needs 100 storage reads, nearly every page load hits at least one p99 delay, so *the tail becomes the typical experience.*

### 0.6 Where the time goes: a latency budget

A read request goes through layers (chapter 01's I/O path). Each adds delay:

```
App asks → OS queue  (0.05 ms)
        → HBA/NIC    (0.02 ms)
        → network    (0.05-0.2 ms)
        → array controller + cache (0.1 ms)
        → media (SSD 0.1 ms / HDD 8 ms)
Total seen by the application ≈ sum of all of them
```
**Detective rule:** measure latency in *two places* (host and array). If the host sees 4 ms and the array reports 0.4 ms, the missing 3.6 ms is **between** them (queueing, network, multipath, host CPU).

### 0.7 Reading real `iostat` output (a guided example)

```
$ iostat -x 1
Device   r/s    w/s   rkB/s   wkB/s  r_await w_await aqu-sz  %util
sdb    2400    600   19200    4800     1.2     3.8    3.0    72
```
Read it left to right:
- `r/s`, `w/s`: 2,400 reads + 600 writes per second = **3,000 IOPS** (80% reads).
- `rkB/s`, `wkB/s`: 19,200 / 2,400 = **8 KB per read**; 4,800 / 600 = **8 KB per write**. So an 8 KB workload.
- `r_await`/`w_await`: average **time per IO including waiting**, as the host sees it: 1.2 ms reads, 3.8 ms writes. Writes are slower; maybe the array is buffering/flushing.
- `aqu-sz`: average queue length = 3.0. Check Little's Law: IOPS × latency ≈ 3,000 × 0.0021 ≈ 6; roughly consistent given the mix.
- `%util`: how busy the device was; **misleading for SSD/NVMe/SAN LUNs** that handle many IOs in parallel (100% does not mean saturated).

### 0.8 Sequential vs random, small vs large

| Pattern | Looks like | Limited by | Good fit |
|---|---|---|---|
| **Random, small (4-8 KB)** | Databases, VMs | IOPS and latency | Flash/NVMe |
| **Sequential, large (256 KB-1 MB+)** | Backups, video, analytics, AI training reads | Throughput (MB/s) | Wide stripes, many disks, fast network |

The *same* array can look amazing for one and mediocre for the other, so always ask: **what is the pattern?**

### 0.9 The mental checklist for "storage is slow"

1. **Slow how?** (high latency? low throughput? timeouts?) For whom? Since when?
2. **Measure at the host and at the array.** Compare.
3. **Is the app generating enough concurrency?** (Little's Law.)
4. **Is anything near its limit?** (CPU, disks, ports, links: hockey stick.)
5. **What changed?** (deploys, snapshots, backups, rebuilds, firmware.)

---

## 1. The three metrics and how they relate (reference section)


```
Throughput (MB/s) = IOPS × I/O size
Little's Law:      Outstanding I/Os (QD) = IOPS × Latency
```

Examples:

- 50,000 IOPS × 8 KiB = 400 MB/s.
- To drive 100,000 IOPS at 0.5 ms latency you need **QD = 100,000 × 0.0005 = 50** outstanding I/Os.
- A single-threaded app with QD=1 at 0.5 ms gets **only 2,000 IOPS** no matter how fast the array is. *Always check concurrency before blaming storage.*

## 2. The latency vs load curve ("hockey stick")

![Latency versus load curve](assets/10-latency-vs-load.svg)

Latency stays flat until the system nears saturation, then rises sharply (queueing theory: wait ≈ service_time / (1 − utilisation)).

```
latency
 │                                  ╱
 │                                ╱
 │                             ╱
 │          ───────────────╱           ← "knee": ~70–80% of max IOPS
 └─────────────────────────────────── load (IOPS)
```

- Quote performance **at a latency target** (e.g. "200 K IOPS at < 1 ms"), never IOPS alone.
- Capacity-plan to stay left of the knee (typically ≤ 60–70% sustained utilisation).

## 3. Percentiles and tail latency

- Averages hide pain. **p50 / p95 / p99 / p99.9** matter. A DB with p99.9 = 80 ms will stall under fan-out requests (the "tail at scale" effect: with 100 parallel sub-requests, the user sees the p99 of the slowest).
- Causes of tails: GC on SSDs, snapshot deletion/dedupe background jobs, rebuild/scrub, noisy neighbours, retransmits, lock contention, CPU saturation on the controller.

## 4. Where time is spent (decompose latency)

```
App latency
 = Host (queue in kernel + scheduler)
 + HBA/NIC + driver
 + Network/fabric (switch hops, congestion, retransmits)
 + Controller (CPU, protocol, cache lookup)
 + Back-end (SSD/HDD, RAID)
```
Collect numbers at **two or more points** (host `iostat` vs array-side `qos statistics`) and subtract. The gap = network/fabric/queueing.

## 5. Host-side tools (Linux)

```bash
iostat -xz 1                         # r/s w/s rkB/s wkB/s r_await w_await aqu-sz %util
# await  = avg time (ms) incl. queueing   → host-observed latency
# aqu-sz = avg queue size                 → Little's Law check
# %util  = misleading on SSD/NVMe/multipath (100% ≠ saturated for parallel devices)

sar -d -p 1                          # historical
pidstat -d 1                         # per-process I/O
iotop -oPa                           # who is doing I/O
biolatency-bpfcc / biosnoop-bpfcc    # eBPF: latency histograms, per-I/O trace
nfsiostat 1 /mnt/nfs                 # NFS: ops/s, rtt, exe time
cat /proc/self/mountstats            # per-op NFS stats
```

### Reading `iostat`
| Symptom | Meaning |
|---|---|
| High `await`, low `aqu-sz` | Device/array is slow per I/O (media, controller or network latency) |
| High `aqu-sz`, rising `await` | Saturation / queueing |
| Low IOPS, low `aqu-sz`, app slow | App is not driving enough concurrency or is CPU/lock-bound |
| `%util`=100, `await` fine | Normal on parallel devices; ignore |

## 6. Benchmarking correctly with fio

```bash
# 4K random read, QD32, 4 jobs, direct I/O (bypass page cache)
fio --name=rr4k --filename=/dev/mapper/mpatha --rw=randread --bs=4k \
    --ioengine=libaio --iodepth=32 --numjobs=4 --direct=1 \
    --time_based --runtime=120 --ramp_time=30 --group_reporting \
    --lat_percentiles=1 --percentile_list=50:90:99:99.9

# 70/30 mixed OLTP-like, 8K
fio --name=oltp --rw=randrw --rwmixread=70 --bs=8k --iodepth=16 --numjobs=8 ...

# Sequential 1M write throughput
fio --name=seqw --rw=write --bs=1M --iodepth=8 --numjobs=4 ...
```
**Common benchmark mistakes**

1. Not using `--direct=1` → measuring RAM (page cache).
2. Testing a **thin/empty** LUN → reads return zeros from the array without touching media.
3. Test file smaller than the array cache → measuring cache.
4. Not preconditioning SSDs; running too short (< 10 min) to see GC/steady state.
5. Data patterns that dedupe/compress 100% → unrealistically good results. Use `--refill_buffers --buffer_compress_percentage=50`.
6. Running on a shared production array without QoS limits.

## 7. Array-side view (ONTAP examples)

```
cluster1::> qos statistics volume latency show -iterations 5
cluster1::> statistics show-periodic -object volume -instance vol1 -counter total_ops|avg_latency|read_data|write_data
cluster1::> node run -node node1 -command sysstat -x 1       # CPU, net, disk, cache hit %
cluster1::> statistics start -object workload_volume ; statistics show ...
```
Chapter 17 covers ONTAP troubleshooting in depth.

## 8. Sizing method (what an architect does)

1. **Collect workload profile** (IOPS, MB/s, read/write %, I/O size, working set, p99 target, growth 3 yrs).
2. Convert to **back-end** needs with write penalties and data-reduction effects.
3. Choose media tier mix (flash vs HDD with flash cache). Typical rule: *working set* in flash cache, cold in capacity.
4. Check **controller limits** (CPU, ports, NVRAM), not just drive count.
5. Add **headroom** (30–40%), **failure-mode headroom** (performance when one controller is down – an HA pair at 60% each can only handle 100% after a failover!), and **growth**.
6. Validate with a **proof of concept** using representative data and fio/vdbench.

> **HA pair rule:** if both controllers run at > 50% CPU/throughput, a failover will overload the survivor. State this explicitly in design reviews.

## 9. QoS and noisy neighbours

- **Max IOPS/throughput** limits protect neighbours; **min (floor)** guarantees protect critical tenants (ONTAP supports both; adaptive QoS scales IOPS/TB).
- Always cap batch jobs (backups, analytics, VM clones) so they cannot starve OLTP.

## 10. Interview Q&A chain

1. **"App team says storage is slow. What do you do?"** → Define "slow" (latency vs throughput, which volume, when). Get host `await`/`aqu-sz`, then array-side latency for the same time; compare; check network errors; check recent changes; look at concurrency.
2. **"What does 100K IOPS mean?"** → Missing: block size, read/write ratio, latency, QD, random/sequential, cache hit ratio.
3. **"Why can adding disks not improve a single-threaded workload?"** → Little's Law; latency-bound, not throughput-bound.
4. **"Array shows 0.4 ms, host shows 4 ms. Where is the 3.6 ms?"** → Host queueing (QD too high / HBA limit), fabric congestion/slow-drain, multipath path imbalance, CPU starvation, retransmits, wrong ALUA path.

### Weak vs strong

| Weak | Strong |
|---|---|
| "We need faster disks." | "Latency at the host is 4 ms vs 0.4 ms on the array; the 3.6 ms is outside the array. I'd check HBA queue depth, path distribution, and switch port discards before touching media." |

## Key takeaways

- **Throughput = IOPS × size; QD = IOPS × latency.** Memorise both.
- Judge performance by **latency percentiles under load**, not IOPS.
- Measure at multiple layers, and plan **failure-mode** headroom.
