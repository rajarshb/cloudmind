# 26 · Deep dive: GPU and AI-infrastructure hosts

[← Previous](25-time-sync.md) · [Index](README.md) · [Next →](27-interview-question-bank.md)

## Start from zero: why AI runs on GPUs, and what the host has to do

A **CPU** has a few dozen powerful cores optimised to run varied, branching code quickly. A **GPU** has thousands of simpler cores that run the same instruction on many pieces of data at once, plus very fast on-package memory (HBM, several TB/s). Training and running neural networks is dominated by huge matrix multiplications — exactly the kind of uniform, parallel arithmetic a GPU is built for — so one GPU replaces racks of CPUs for this work.

A GPU is a **PCIe device**: a card connected to the CPU through lanes of a serial bus. Each PCIe generation doubles bandwidth per lane; an x16 slot gives roughly 32 GB/s per direction on Gen4 and 64 GB/s on Gen5. That is far slower than the GPU's own memory, so moving data to and from the host is a common bottleneck — which is why topology, pinned memory and NUMA placement matter.

Large models don't fit or train fast enough on one GPU, so a job spreads across many. GPUs in one server talk over **NVLink/NVSwitch**, a direct GPU-to-GPU interconnect much faster than PCIe. GPUs in different servers talk over the network, and every training step ends with a collective operation (all-reduce) where all GPUs exchange gradients — so the job runs at the speed of the slowest GPU or link. To make the network keep up, clusters use **RDMA** (InfiniBand or RoCE), where network cards move data directly between machines' memory, even GPU memory, without involving the CPU or kernel on the data path.

For an SRE, an AI node is therefore a Linux server where a single degraded PCIe link, a flapping InfiniBand port, a GPU memory error or a wrong NUMA pinning can slow down thousands of GPUs at once. The rest of this chapter is about seeing and fixing exactly those problems.

## Hands-on and in depth

With the concepts in place, the rest of this chapter shows the commands, how to read their output, and what interviewers ask.

AI training and inference servers are Linux boxes with extra moving parts: GPUs, high-speed interconnects (NVLink, NVSwitch), RDMA networks, and a strong dependence on PCIe and NUMA layout. Infrastructure interviews at NVIDIA, hyperscalers and AI labs expect you to debug these hosts with the same rigour as CPU and disk.

<p align="center"><img src="assets/25-gpu-server-topology.svg" alt="Topology of an 8-GPU style server simplified to 4 GPUs" width="760"></p>

*Figure: The dot is GPUDirect RDMA: data goes from GPU0's memory through PCIe switch A straight to NIC0 and out to the network, never touching CPU memory. GPU0 and NIC0 share a switch ("PIX" in topo output). If a job on GPU0 used NIC1 instead, traffic would cross the CPU sockets ("SYS") — far slower.*

> **Animation:** A yellow dot traces GPUDirect RDMA: from GPU0 memory through the shared PCIe switch straight to NIC0, never touching CPU memory. *(Animated SVG: GitHub plays it inline. If your viewer shows it still, open the SVG file in a browser.)*

## Reading `nvidia-smi`

**nvidia-smi**

```text
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 550.90.07       ①Driver Version: 550.90.07      ②CUDA Version: 12.4          |
|-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA H100 80GB HBM3        ③On  | ④00000000:18:00.0 Off |                  ⑤0 |
| N/A   41C  ⑥P0          ⑦312W /  700W | ⑧61207MiB /  81559MiB |   ⑨97%      Default |
|                                         |                        |           (10)Disabled |
+-----------------------------------------+------------------------+----------------------+
|   1  NVIDIA H100 80GB HBM3          On  |   00000000:2A:00.0 Off |                    2 |
| N/A   38C    P0            118W /  700W |       4MiB /  81559MiB |      0%      Default |
+-----------------------------------------+------------------------+----------------------+
| Processes:                                                                              |
|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |
|    0   N/A  N/A    (11)18842      C   python3 train.py                            61190MiB |
+-----------------------------------------------------------------------------------------+
```

**What each numbered field means:**

- **①** **Driver version**: the kernel module plus user-space libraries. They must match exactly; after a driver upgrade without a reboot or module reload you get "Driver/library version mismatch".
- **②** **CUDA Version**: the *highest* CUDA runtime this driver supports — not the toolkit installed. A container built for CUDA 12.6 won't run on this 12.4 driver (unless forward-compatibility packages are used).
- **③** **Persistence mode**: keeps the driver initialised when no process uses the GPU. Without it every job pays seconds of init. On servers, run `nvidia-persistenced`.
- **④** **PCI bus ID**: links to `lspci -s 18:00.0 -vv`, to Xid messages in dmesg, and to the NUMA node in `/sys/bus/pci/devices/0000:18:00.0/numa_node`.
- **⑤** **Uncorrectable ECC errors** since driver load. GPU 1 shows 2: its memory has a fault. Drain the node and check `nvidia-smi -q -d ECC,ROW_REMAPPER`; a pending row remap needs a GPU reset; repeated errors mean RMA.
- **⑥** **Performance state**: P0 = maximum performance, up to P12 = idle. A GPU stuck in a low P-state under load is a red flag.
- **⑦** **Power draw vs cap**. Training normally runs near the cap; well below the cap at 97% util usually means it's stalled on memory or communication.
- **⑧** **GPU memory** used / total. Running out gives CUDA OOM in the app, not a Linux OOM kill.
- **⑨** **GPU-Util** = percentage of time at least one kernel was running. It is *not* how busy the GPU's cores are: one tiny kernel running constantly shows 100%. Use DCGM's SM-activity and tensor-core-activity metrics for real efficiency.
- **(10)** **MIG mode**: Multi-Instance GPU partitions one GPU into isolated slices (GI/CI columns in the process list).
- **(11)** **Processes** using the GPU, with PIDs. Inside containers you often see no processes (PID namespace) even though memory is in use.

**Deeper GPU checks**

```bash
$ nvidia-smi -q -d PERFORMANCE         # clock throttle/event reasons: SW power cap, HW slowdown, thermal
$ nvidia-smi -q -d ECC,ROW_REMAPPER    # memory error counts and remapping status
$ nvidia-smi dmon -s pucvmet           # per-second power, util, clocks, violations, memory, ECC, temp
$ nvidia-smi nvlink -s                 # NVLink status per link
$ sudo dmesg -T | grep -i xid          # driver-reported GPU errors
$ dcgmi diag -r 2                      # DCGM health diagnostics (level 1-4)
$ systemctl status nvidia-fabricmanager  # required on NVSwitch systems; if down, CUDA init fails
```

| Xid | Meaning | Usually |
|---|---|---|
| 13, 31, 43 | Graphics engine exception / GPU memory page fault / GPU stopped processing | Application bug (bad kernel, out-of-bounds access); restart the job |
| 48, 94, 95 | Double-bit ECC error; contained / uncontained ECC error | Hardware memory fault; 95 needs a GPU reset; repeated → replace |
| 63, 64 | Row remapping event / failure | Memory repair; failure → RMA |
| 74 | NVLink error | Link or NVSwitch hardware; check `nvidia-smi nvlink` |
| 79 | GPU has fallen off the bus | PCIe, power or thermal hardware failure; node needs hands-on attention |

## PCIe and NUMA topology

**nvidia-smi topo -m**

```text
        GPU0  GPU1  GPU2  GPU3  NIC0  NIC1  CPU Affinity  NUMA Affinity
GPU0     X    ①NV18  NV18  NV18  ②PIX   ③SYS   ④0-55          0
GPU1    NV18   X    NV18  NV18  PIX   SYS   0-55          0
GPU2    NV18  NV18   X    NV18  SYS   PIX   56-111        1
GPU3    NV18  NV18  NV18   X    SYS   PIX   56-111        1
NIC0    PIX   PIX   SYS   SYS    X    SYS
NIC1    SYS   SYS   PIX   PIX   SYS    X
```

**What each numbered field means:**

- **①** **NV18**: connected through 18 bonded NVLinks (H100 SXM). GPU-to-GPU collective traffic (all-reduce) goes over NVLink, not PCIe.
- **②** **PIX**: at most one PCIe bridge apart — the best GPU↔NIC path, needed for fast GPUDirect RDMA. Other codes from best to worst: **PXB** (several PCIe bridges), **PHB** (through the CPU's PCIe host bridge), **NODE** (between host bridges within one NUMA node), **SYS** (across the inter-socket link).
- **③** **SYS**: GPU0 talking to NIC1 crosses sockets. NCCL picks the closest NIC automatically when topology detection works; misconfigured containers or VMs that hide topology cause slow jobs.
- **④** **CPU / NUMA affinity**: pin the data-loader and host process for GPU0 to cores 0-55 and memory node 0 (`numactl --cpunodebind=0 --membind=0`, or Kubernetes Topology Manager), otherwise host-to-GPU copies cross sockets.

**sudo lspci -s 18:00.0 -vv \| grep -E 'LnkCap\|LnkSta'**

```text
		LnkCap:	Port #0, Speed ①32GT/s, Width x16, ASPM not supported
		LnkSta:	Speed ②16GT/s (downgraded), Width ③x8 (downgraded)
```

**What each numbered field means:**

- **①** **Capability**: PCIe Gen5 (32 GT/s per lane) × 16 lanes ≈ 64 GB/s each direction.
- **②** **Negotiated speed** is Gen4: the link trained down.
- **③** **Width x8**: half the lanes. Together that's ~¼ of expected host↔GPU bandwidth. Causes: badly seated card or riser, damaged cable, BIOS setting, signal integrity. Compare across identical nodes; it's a classic "one slow node drags the whole training job" finding. (An idle GPU may also lower link speed to save power, so check under load.)

## Host memory for training: pinned pages, huge pages, /dev/shm

- **Pinned (page-locked) host memory.** GPUs copy from host RAM by DMA, which needs pages that can't be moved or swapped. Copies from ordinary pageable memory go through a staging buffer; `cudaHostAlloc` / PyTorch `pin_memory=True` makes them direct and asynchronous. Pinned memory counts against `RLIMIT_MEMLOCK` (`ulimit -l`) and can't be reclaimed — over-pinning starves the host.
- **memlock limits.** RDMA and GPUDirect register (pin) memory with the NIC; jobs fail with "cannot allocate memory" / "ibv_reg_mr failed" unless memlock is unlimited: `LimitMEMLOCK=infinity` for systemd services, `ulimit -l unlimited` in Slurm/launch scripts, and the container runtime's ulimits in Kubernetes.
- **Huge pages.** Large pinned buffers benefit from 2 MiB or 1 GiB pages (fewer TLB misses for the CPU and the IOMMU, fewer pages to register). THP in `madvise` mode is common; some stacks reserve hugetlbfs pages for registered buffers.
- **/dev/shm.** Data-loader worker processes and NCCL's intra-node transport use shared memory. Size it generously in containers (chapter 20).
- **NUMA.** Keep each GPU's feeding process and buffers on the GPU's local node; check with `numastat -p`.

## RDMA basics

**Remote Direct Memory Access** lets a NIC read or write another machine's memory directly, with no kernel network stack and no CPU copies on the data path. Applications talk to the NIC through **verbs**: they register memory regions (pinning them and giving the NIC keys), create **queue pairs** (send and receive queues), post work requests, and poll **completion queues**. Two common fabrics:

|   | InfiniBand | RoCEv2 (RDMA over Converged Ethernet) |
|---|---|---|
| Network | Dedicated IB fabric managed by a **subnet manager** (opensm or UFM) | Ordinary Ethernet/IP (UDP port 4791) |
| Loss handling | Credit-based flow control: lossless by design | Needs a lossless or congestion-controlled fabric: PFC + ECN/DCQCN configured on every switch, or performance collapses |
| Typical use | Large GPU training clusters (NDR 400 Gb/s) | Cloud and Ethernet-based AI clusters, storage |

**ibstat mlx5_0**

```text
CA 'mlx5_0'
	CA type: MT4129                    ①
	Firmware version: 28.39.1002
	Port 1:
		State: ②Active
		Physical state: ③LinkUp
		Rate: ④400
		SM lid: 1
		Link layer: ⑤InfiniBand
```

**What each numbered field means:**

- **①** Adapter model (MT4129 = ConnectX-7). Keep firmware consistent across the fleet.
- **②** **Logical state**: `Active` is good. `Initializing` with a physical link up means the subnet manager hasn't configured the port — check the SM.
- **③** **Physical state**: `LinkUp`; `Polling` / `Disabled` = cable, optic or switch port problem.
- **④** **Rate** in Gb/s. A port at 200 on a 400 fabric has trained down (bad cable or optic) and will slow every collective it participates in.
- **⑤** **Link layer**: InfiniBand, or Ethernet for RoCE (then check GIDs with `show_gids` and the switch's PFC/ECN config).

**RDMA and NCCL toolkit**

```bash
$ ibv_devinfo ; rdma link show            # devices, ports, state
$ lsmod | grep -E 'nvidia_peermem|ib_core|mlx5'   # nvidia_peermem needed for GPUDirect RDMA
$ ib_write_bw -d mlx5_0 --report_gbits    # on server; then: ib_write_bw -d mlx5_0 <server> on client
$ perfquery -x                            # port error counters (symbol errors, link downed, xmit discards)
$ NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET torchrun ...   # shows which NIC/transport NCCL chose (IB, Socket, P2P/NVLink)
$ ./all_reduce_perf -b 8 -e 8G -f 2 -g 8  # nccl-tests: bus bandwidth per message size
```

> [!WARNING]
> **Watch for "NET/Socket" in NCCL logs.** It means NCCL fell back to TCP sockets instead of InfiniBand/RoCE — usually missing RDMA devices inside the container, wrong `NCCL_IB_HCA`, or memlock limits — and training will be many times slower without any error.

> [!IMPORTANT]
> **Interview check — chapter 26**
>
> **Q: A 512-GPU training job is 30% slower than last week. How do you find the cause?** Collective operations run at the speed of the slowest participant, so look for one bad node or link. Compare per-node metrics: GPU clocks and throttle reasons (power or thermal), Xid and ECC errors, PCIe link width/speed, NVLink errors, IB port rate and error counters (`perfquery`), NCCL transport choice in logs. Run nccl-tests on subsets to bisect the slow node. Then check what changed: driver, NCCL or firmware versions, topology exposed to containers, CPU/NUMA pinning, data-loader starvation (low GPU util with high CPU wait).
>
> **Q: nvidia-smi shows 100% GPU-Util. Is the GPU fully used?** Not necessarily. GPU-Util is the fraction of time any kernel was running, regardless of how many of the GPU's SMs it occupied. Check DCGM metrics (SM activity, SM occupancy, tensor pipe activity, memory bandwidth) and power draw relative to the cap; low power at 100% util suggests memory-bound or poorly parallelised kernels.
>
> **Q: What is GPUDirect RDMA and what does it need?** The NIC reads and writes GPU memory directly over PCIe, so inter-node GPU traffic skips host memory and the CPU. It needs a capable NIC and GPU sharing a good PCIe path (ideally the same switch), the `nvidia_peermem` kernel module (or DMA-BUF support), registered memory with unlimited memlock, the IOMMU/ACS configured to allow peer-to-peer traffic, and NCCL configured to use it.

---

[← Previous](25-time-sync.md) · [Index](README.md) · [Next →](27-interview-question-bank.md)
