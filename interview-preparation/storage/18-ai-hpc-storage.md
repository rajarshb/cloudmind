# 18 · AI / HPC Storage: Parallel File Systems, GPUDirect, Checkpointing

> **Level:** Advanced → IC6
> **Goal:** Understand what AI training/inference and HPC demand from storage, and the architectures that meet it.

---

## 0. Start from zero: why does AI need special storage?

### 0.1 What happens when a neural network "trains"

Training an AI model means showing it enormous amounts of data (text, images, video) over and over, adjusting millions or billions of numbers (**parameters**) each time so its answers improve. In very simplified form:

```
repeat for many EPOCHS:
    repeat for each BATCH of examples:
        1. READ the batch from storage                 ← storage's job
        2. COMPUTE on GPUs (forward + backward pass)   ← the expensive part
        3. Update the parameters
    every N minutes: CHECKPOINT = save all parameters to storage   ← storage's job again
```
**GPUs are extremely expensive** (tens of thousands of dollars each, thousands in a cluster). If a GPU has to wait for data, you are paying for a very expensive idle machine. So for AI the success metric of storage is not IOPS or latency; it's **"are the GPUs kept busy?"** (GPU utilisation).

### 0.2 Two very different storage demands

**(a) Reading training data: a firehose of reads.**
Thousands of GPU processes read different samples at the same time, repeatedly (once per epoch). Needs very high **aggregate read throughput** (hundreds of GB/s for big clusters), spread across many files and many clients.
*Rough sizing:* a vision model consuming 100,000 images/s of 150 KB each needs 100,000 × 150 KB = **15 GB/s**.

**(b) Checkpointing: a sudden, synchronised flood of writes.**
Periodically *every* GPU saves its portion of the model at the same moment. A checkpoint holds weights **plus optimiser state**, about **14-18 bytes per parameter**.
- 70-billion-parameter model ≈ 70 × 10⁹ × 16 B ≈ **1.1 TB**
- 405-billion-parameter model ≈ **6.5 TB**
- If training halts while the checkpoint writes, each minute of write time wastes minutes × thousands of GPUs. To write 6.5 TB in 60 s you need **~110 GB/s of write bandwidth**.

Solutions: **write quickly** (fast parallel storage), or **write asynchronously** (copy to local NVMe/RAM in seconds, let the GPUs resume, and drain to shared storage in the background).

### 0.3 Why ordinary NAS or SAN falls short

A normal filer has a few controllers; every byte flows through them, so their CPUs and network ports cap the throughput at tens of GB/s. And millions of small image files make the **metadata** (names, permissions) the bottleneck (chapter 07: each file costs several round trips).

### 0.4 Parallel file systems: take the single funnel away

![Parallel file system](assets/26-parallel-filesystem.svg)

**Idea:** split the job into two kinds of servers and let clients talk to *many* data servers directly and at the same time.

```
                     ┌─ Metadata servers (MDS): "which servers hold file X, and how is it laid out?"
GPU nodes (clients) ─┤
                     └─ Storage servers (OSS/OSD/NSD): hold the actual DATA, many in parallel
```
A big file is **striped** across many storage servers (like RAID 0 across servers: chunk 1 on server A, chunk 2 on server B ...). A client reads stripes from all servers simultaneously, so bandwidth = *sum* of all servers. Add servers, get more bandwidth. Examples: **Lustre, IBM Storage Scale (GPFS), BeeGFS, WEKA, VAST**; and NetApp offers **ONTAP FlexGroup** (a scale-out NAS), **E-Series with BeeGFS/Lustre** and **StorageGRID** for capacity.

Metadata is handled separately because it is many small operations; spreading metadata across several servers (and packing small files into large "shards", e.g. 1 GB containers of thousands of images) removes the small-file penalty.

### 0.5 The CPU is in the way: GPUDirect Storage

Normally data flows: storage → network card → **CPU memory** → copied again → **GPU memory**. The CPU copy wastes cycles and memory bandwidth.

**GPUDirect Storage (GDS)** lets the network/NVMe device send data **directly into GPU memory** over PCIe, skipping the CPU copy. It requires software support (the `cuFile` API, `nvidia-fs` driver) and a good **PCIe topology**: the NIC/NVMe and the GPU should hang off the same PCIe switch, or the direct path isn't possible. GDS helps when the CPU or memory bus is the bottleneck, not when the storage servers or network are.

### 0.6 The AI network: three separate fabrics

1. **Compute fabric:** GPUs exchanging gradients every step (InfiniBand or RoCE Ethernet, 400 Gb/s per GPU); latency-critical, loss-intolerant.
2. **Storage fabric:** moving datasets and checkpoints (100-400 Gb/s per node). Kept *separate* so a checkpoint burst can't slow down training communication.
3. **Management network.**
All are **non-blocking leaf-spine** (chapter 09), because storage and training traffic is bursty and synchronised (all GPUs act at once → "incast").

### 0.7 Practical techniques that fix most AI I/O problems

| Technique | Why it works |
|---|---|
| **Shard small files** into large objects/archives | Fewer metadata operations; sequential reads |
| **Local NVMe cache** per node (reread data served locally from epoch 2) | Takes load off shared storage |
| **Parallel data-loader workers + prefetch** | Hides storage latency behind GPU compute |
| **Asynchronous / multi-level checkpointing** | GPUs resume in seconds |
| **Tier cold data to object storage** | Keeps expensive flash for hot working sets |
| **Checksums in the data pipeline** | Detects silent corruption |

### 0.8 How to tell storage is the bottleneck

- GPU utilisation periodically drops to 0%, with the data-loader queue empty.
- First epoch much slower than later ones (cold cache).
- Training stalls in regular intervals matching checkpoint timing.
- One GPU rank is consistently slower than others (a straggler; maybe a bad path or node).
Benchmarks: `IOR` (bandwidth), `mdtest` (metadata), `elbencho`, `fio`, and **MLPerf Storage** (simulates training I/O).

### 0.9 One-paragraph summary

AI training needs storage that can (1) **feed thousands of GPUs** in parallel at hundreds of GB/s, (2) **absorb giant checkpoint bursts**, (3) handle **millions of small files** without choking on metadata, and (4) keep **cold data cheap**. The answer is parallel/scale-out file systems on fast NVMe, dedicated non-blocking networks, local caching, large sharded datasets, and tiering to object storage.

---

## 1. What AI/HPC workloads do to storage (reference section)


| Phase | Pattern | Needs |
|---|---|---|
| **Data ingest / ETL** | Many sources, mixed sizes, object/file | Capacity, scalable ingest, S3 |
| **Dataset prep / feature engineering** | Large scans, many small files | Metadata performance, throughput |
| **Training (read)** | Random reads of samples/shards, repeated each epoch; thousands of readers | Very high **aggregate read throughput** (100s GB/s–TB/s), low tail latency, caching |
| **Checkpointing (write)** | Bursty, huge synchronous writes (model + optimizer state), all ranks at once | High **write bandwidth**, low stall time |
| **Inference / RAG** | Mostly reads, model loads, vector DB/embeddings | Fast model load, low latency, concurrency |
| **Archive / lineage** | Versioned datasets, models | Cheap, durable, governance |

**GPU cost makes storage stalls expensive:** an idle 1,024-GPU cluster wastes thousands of dollars per hour. Storage success metric = **GPU utilisation**, not IOPS.

### Rough sizing
- Training read bandwidth ≈ `samples/s × bytes/sample`. E.g. vision model: 100 K images/s × 150 KB = 15 GB/s. LLM training token data is small per step, but **multimodal/video** is huge.
- **Checkpoint size:** ~14–18 bytes/parameter (BF16 weights + FP32 optimizer states + gradients). 70B parameters ≈ ~1 TB; 1T parameters ≈ ~14 TB+. If you checkpoint every 30 min and want writes to take < 1–2 min, you need ~100–200 GB/s for the 1T case, or use **asynchronous/multi-level checkpointing** (write to local NVMe/RAM, drain in background).
- **Metadata:** millions of small files (ImageNet-style) kill generic NAS → pack into **shards** (WebDataset/TFRecord/Parquet/Mosaic StreamingDataset).

## 2. Parallel file systems (PFS) concept

Separate **metadata** from **data** and **stripe** files across many storage servers so a single file or many clients can use aggregate bandwidth:

```
Clients (GPU nodes, many)
   │  (RDMA / IB / RoCE / TCP)
   ├── Metadata servers (MDS / MDT) : names, permissions, layouts
   └── Storage servers (OSS / OST / NSD): file stripes in parallel
```

| System | Key points |
|---|---|
| **Lustre** | Open source; MDS/MDT + OSS/OST; striping (`lfs setstripe -c 8 -S 4M`); used in most top HPC sites; DNE for distributed metadata; HSM/PCC options |
| **IBM Storage Scale (GPFS)** | Shared-disk/NSD, scale-out, ILM, AFM caching; enterprise features; ECE (Erasure Code Edition) |
| **BeeGFS** | Easy to deploy, metadata+storage services; commonly with E-Series/hardware RAID (NetApp BeeGFS building blocks) |
| **WEKA** | Software-defined, NVMe-first, DPDK/user-space, S3/POSIX/NFS/SMB, auto-tiering to object |
| **VAST Data** | Disaggregated shared-everything (DASE): stateless CNodes + NVMe-oF enclosures (DBoxes), QLC + SCM, global dedupe-like similarity reduction, NFS/S3/SMB |
| **DDN EXAScaler (Lustre)**, **Dell PowerScale**, **Pure FlashBlade**, **NetApp ONTAP FlexGroup / StorageGRID / E-Series+BeeGFS** | Common vendor options (NetApp AI reference architectures with NVIDIA DGX BasePOD/SuperPOD) |

### Design questions
- Where is **metadata** hosted and how does it scale (single MDS bottleneck, hot directory)?
- **Striping** policy for small vs large files, **stripe count & size** match I/O size & server count.
- **Client** support: kernel module vs FUSE vs NFS; RDMA; GPUDirect compatibility.
- Failure domains & **rebuild impact** at 10s–100s PB; erasure coding vs RAID.
- **Tiering** to S3/tape; **namespace consolidation** (hot FS + cold object).
- **Multi-tenancy/QoS** (avoid one job starving the rest).

## 3. GPUDirect Storage (GDS) and data path to GPU

![GPUDirect Storage path](assets/09-gpudirect-storage.svg)

Normally: storage → NIC → **CPU memory (bounce buffer)** → PCIe → GPU memory. This uses CPU cycles and memory bandwidth.

**GPUDirect Storage:** DMA directly between storage (NVMe or NIC) and **GPU memory**, bypassing the CPU bounce buffer → higher bandwidth, lower latency, lower CPU usage.

```
Without GDS:  NVMe/NIC → system RAM → cudaMemcpy → GPU HBM
With GDS:     NVMe/NIC ───────────(PCIe P2P DMA)───────────▶ GPU HBM   (via cuFile API / nvidia-fs driver)
```
- API: **cuFile** (`libcufile`), kernel module `nvidia-fs`, supported with NVMe local, NVMe-oF (RDMA), and parallel file systems that integrate (WEKA, DDN Lustre, GPFS, VAST NFS/RDMA, NetApp over NFS/RDMA in some configurations).
- Check: `gdscheck -p` (platform check), `/usr/local/cuda/gds/tools/gdsio` benchmark.
- **Topology matters:** GPU, NIC and NVMe should share the **same PCIe switch/root complex** (`nvidia-smi topo -m`); cross-socket paths (NODE/SYS) hurt P2P.
- Related: **GPUDirect RDMA** (NIC ↔ GPU memory for network collectives, NCCL), **NVMe-oF + RDMA**, **NFS over RDMA (NFS/RDMA)**, **BlueField DPU** offloads (storage protocol offload, encryption, NVMe-oF target/initiator emulation).

## 4. Networking for AI storage

- **Separate fabrics:** *compute fabric* (NCCL all-reduce; InfiniBand NDR 400G or RoCE/Spectrum-X) vs **storage fabric** (Ethernet/IB 100–400G per node) vs OOB management. Mixing compute and storage traffic risks interference.
- **Rail-optimised** topologies for compute; storage typically on dedicated NICs (e.g. BlueField-3 or ConnectX-7 per DGX/HGX node; e.g. DGX H100 has 2 dedicated storage/in-band ports).
- **Non-blocking** leaf–spine; PFC+ECN/DCQCN for RoCE; Adaptive routing on IB/Spectrum-X; MTU 9000; multiple paths (ECMP) to avoid hash polarisation.
- Fabric incast on write bursts (checkpoint) → congestion control critical.

## 5. Data pipeline optimisations (host side)

| Technique | Benefit |
|---|---|
| **Shard small files** into large objects (100 MB–1 GB) | Less metadata I/O, sequential reads |
| **Parallel data loader workers** (`num_workers`, prefetch, `pin_memory`) | Hide latency |
| **Local NVMe cache** (e.g. `/raid` scratch on DGX, `cachefilesd`, Alluxio, JuiceFS, NVIDIA DALI, GDS) | Epoch re-reads served locally |
| **Data format** (Parquet/Arrow/Lance, WebDataset tar) | Efficient column/chunk reads |
| **Async checkpoint** (torch DCP, NVIDIA NeMo/Megatron distributed async checkpoint, CheckFreq, multi-level) | Training continues during write |
| **Deduplicate & compress** data lake | Capacity |
| **FlexCache / AFM / WEKA tiering** | Move datasets near compute |

Linux tuning: large `read_ahead_kb` on parallel FS clients, `nconnect`, huge pages for pinned buffers, IOMMU/ATS settings for P2P, `numactl` pinning data-loader processes near the NIC, `irqbalance` off & NIC IRQ affinity.

## 6. Benchmarks and tools

```bash
# Distributed I/O benchmarks
fio --ioengine=libaio --direct=1 --bs=1M --rw=read --numjobs=32 --iodepth=16 ...
ior -a POSIX -b 16g -t 4m -F -w -r -C -e -o /mnt/pfs/testfile      # IOR: bandwidth
mdtest -n 100000 -d /mnt/pfs/mdt -u -F                              # mdtest: metadata ops/s
elbencho -w -r -t 64 -b 4m -s 16g /mnt/pfs/...                       # modern IOR+fio-like, supports GDS
gdsio -f /mnt/pfs/file -d 0 -w 8 -s 4G -i 1M -x 0 -I 1              # GPUDirect Storage tests
MLPerf Storage (MLCommons)                                           # benchmark simulating training I/O with emulated accelerators
```
**MLPerf Storage** reports number of accelerators supported at ≥ 90% utilisation per workload (e.g. UNet3D, ResNet-50, CosmoFlow) – a good vendor-neutral yardstick.

## 7. Failure modes unique to AI storage

| Symptom | Causes |
|---|---|
| GPU utilisation drops / "data loader bound" | Insufficient read BW, small-file metadata, slow first epoch (cold cache), CPU-bound decode, fabric congestion |
| Checkpoint stalls training for minutes | Write BW too low, incast, MDS overload creating thousands of files, synchronous design |
| Stragglers (slow ranks) | One bad NIC/path/storage node; tail latency; thermal; PFC pause storms |
| Job-start storm (all ranks open the same files) | Metadata hot spot; use broadcast/shared cache, stagger or use local copy |
| Silent data corruption | Missing end-to-end checksums; flaky DIMM/NIC; validate with checksums in data pipeline |
| Capacity runaway | Many checkpoint versions, duplicated datasets → lifecycle/retention policy |

## 8. NetApp-flavoured AI designs (conceptual)
- **ONTAP AFF + FlexGroup** for NAS AI datasets (NFS/pNFS, `nconnect`, 100/200 GbE, NFS over RDMA in latest releases), **SnapMirror/FlexCache** to move data between sites/clouds, **StorageGRID** as cold data lake.
- **NetApp AIPod / ONTAP AI** reference architectures validated with **NVIDIA DGX BasePOD/SuperPOD**; **E-Series + BeeGFS** (or Lustre) for HPC-class bandwidth.
- **Trident** to feed Kubernetes AI platforms; **Data Infrastructure Insights** for end-to-end visibility; **BlueXP classification** for data governance.
- Always read the **latest validated reference architecture** (they update frequently).

## 9. Interview Q&A chain

1. **"How would you design storage for a 1,024-GPU LLM training cluster?"** → Workload split: dataset reads (shards, local cache) vs checkpoint writes; target bandwidth numbers; PFS (WEKA/Lustre/VAST/GPFS) on dedicated NVMe fabric; GDS where supported; tiering/object for capacity; non-blocking 400G fabric; async checkpointing; monitoring GPU utilisation vs I/O; failure domains and rebuild; multi-tenant QoS.
2. **"Why GPUDirect Storage? When does it not help?"** → Removes CPU bounce; helps when CPU/memory-bandwidth-bound or large sequential reads; no help if bottleneck is storage servers/network, small I/O, or poor PCIe topology.
3. **"Checkpoint size and write bandwidth for a 405B-parameter model?"** → ~16 B/param ⇒ ~6.5 TB; to write in 60 s need ~100 GB/s aggregate; or async + local NVMe staging.
4. **"Metadata vs data bottleneck on a PFS: how to tell?"** → `mdtest` vs `IOR`; MDS CPU/latency; ops/s counters; many small files/huge dirs; **striping** misuse.
5. **"Separate storage and compute networks?"** → Congestion isolation, different traffic shapes, security, independent scaling.

## Key takeaways

- For AI the KPI is **GPU utilisation**; plan for **read throughput + checkpoint burst + metadata**.
- Parallel file systems split metadata/data and stripe across servers; GDS removes CPU copies; topology and fabric design decide outcomes.
- Avoid small files, use local caches and async checkpoints, and benchmark with **IOR/mdtest/elbencho/MLPerf Storage**.
