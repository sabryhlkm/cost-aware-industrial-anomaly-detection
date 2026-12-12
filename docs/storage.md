# Measured CPU installation storage

Measured on an existing validated Windows x64 installation using Python 3.12. Values are logical file lengths in decimal units. The measurement excludes MVTec AD, generated category fits, and any optional CUDA environment.

| Item | Measured size |
|---|---:|
| Compressed repository release ZIP | 30.41 MB (30,405,284 bytes) |
| Extracted tracked project files | 39.06 MB (39,060,759 bytes) |
| Installed CPU environment | 2.29 GB (2,293,157,508 bytes) |
| Pretrained WideResNet-50-2 weight file | 275.84 MB (275,835,296 bytes) |
| Complete pretrained-weight cache | 275.84 MB (275,844,816 bytes) |
| Total settled project footprint | 2.61 GB (2,608,137,678 bytes) |

The total includes the extracted tracked files, one CPU environment, and the full application cache (275,919,411 bytes, including the weight cache). It excludes Git metadata. The measured clone's Git metadata would add about 30.42 MB. The validated environment predates the runtime/dev dependency split.

**Allow 4 GB free for initial CPU installation, plus your dataset.** The recommendation includes headroom above the measured settled footprint for transient downloads and wheel extraction. Peak installation disk use was not measured. Optional CUDA installation and newly prepared categories require additional space.
