# Packaging: image and systemd

This directory contains reference packaging for serving DeepSeek-V4.1 on Intel
Gaudi2:

- `Containerfile` builds a serving image carrying `python/` and `devtools/hpu/`.
  The base image must be a Habana runtime image whose user-space libraries match
  the host driver; set `HABANA_BASE` to a tag available in your registry.
  Model checkpoints, native libraries, and devices stay on the host and are
  mounted at run time.
- `dsv41.service` is an example systemd unit for
  `devtools/hpu/dsv41_serve.sh --foreground`. It assumes the repository is
  checked out at `/opt/sglang-gaudi` and uses a profile from
  `devtools/hpu/profiles/`.
- `host/` records the Habana profile environment (`GC_KERNEL_PATH`,
  `HABANA_LOGS`, RDMA and thunk paths) that the launcher expects.
- `systemd/` holds a small node-exporter textfile collector for Gaudi device
  metrics (`gaudi-metrics.service`, `gaudi-metrics.timer`,
  `gaudi-node-metrics.py`).

The original cluster-specific Kubernetes manifests and host preparation notes
from the private deployment were removed from this snapshot. Adapt the
container and service files to your own storage paths, device visibility, and
orchestration setup.
