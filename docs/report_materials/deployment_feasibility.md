# Deployment feasibility

Measured on the lab AMD Ryzen 9 9950X3D and NVIDIA GeForce RTX 5070 Ti at batch size 1. Compare these results with the intended inspection cadence and leave headroom for acquisition, queueing and I/O.

| Category | Configuration | Median / P95 (ms) | Products/s | Peak process RSS (MiB) | Peak CUDA allocated / reserved (MiB) | Cadences meeting both criteria (products/s) |
|---|---|---:|---:|---:|---:|---|
| Bottle | Classical · CPU | 14.51 / 14.90 | 69.8 | 142.3 | CPU | 1, 10, 30, 60 |
| Bottle | PatchCore · CPU | 53.87 / 55.32 | 18.4 | 1118.1 | CPU | 1, 10 |
| Bottle | PatchCore · GPU | 16.49 / 16.63 | 60.6 | 1728.3 | 139.1 / 166.0 | 1, 10, 30, 60 |
| Leather | Classical · CPU | 21.45 / 23.11 | 47.2 | 143.7 | CPU | 1, 10, 30 |
| Leather | PatchCore · CPU | 63.01 / 64.99 | 15.9 | 1120.4 | CPU | 1, 10 |
| Leather | PatchCore · GPU | 23.49 / 25.21 | 43.0 | 1723.6 | 140.7 / 158.0 | 1, 10, 30 |
| Metal Nut | Classical · CPU | 9.45 / 9.59 | 105.9 | 140.1 | CPU | 1, 10, 30, 60 |
| Metal Nut | PatchCore · CPU | 51.54 / 53.53 | 19.2 | 1119.3 | CPU | 1, 10 |
| Metal Nut | PatchCore · GPU | 13.25 / 13.32 | 75.6 | 1726.4 | 140.3 / 158.0 | 1, 10, 30, 60 |

A cadence passes when the measured mean throughput meets the target and P95 latency fits within one product interval. This is an illustrative comparison without a queueing or deadline guarantee.

The standalone classical CPU process avoids the deep learning stack. PatchCore CPU is technically feasible on this tested workstation at 1 and 10 products/s under the measured conditions. At 30 products/s, the tested PatchCore CPU cases are undersized, so use measured accelerated capacity or test another deployment design before committing to that cadence.

The full checkpoint occupies 263.06 MiB on disk. With all three banks, PatchCore requires 294.01 MiB of model files. Three separate retained instances hold 315.94 MiB of persistent model tensors before runtime overhead.

The original illustrative ROI scenarios use hypothetical inspection and deployment costs. Treat these measurements as capacity and resource inputs, never as estimates of hardware purchase price, energy cost, or exact minimum system requirements.
