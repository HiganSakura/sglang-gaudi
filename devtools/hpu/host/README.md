# Host configuration

Systemd configuration for this host, kept here because it was applied by hand
and a reprovision would otherwise lose it.

This is **not** the same thing as [`../venv_patches`](../venv_patches), which
edits packages *inside* the venv. Nothing here is needed by SGLang.

## `vllm-gc-kernel-path.conf`

Installed into `vllm-1.service.d/` and `vllm-2.service.d/` as
`10-gc-kernel-path.conf`. It sets

```ini
[Service]
Environment=GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
```

`/etc/profile.d/habanalabs.sh` exports that variable, but systemd never sources
profile scripts, so under systemd the variable was unset. Every graph compile
then failed with `synStatus 26` ("Can not compile graph") and nothing logged
why.

SGLang does not need this drop-in. Its loader sets `GC_KERNEL_PATH` itself,
before the Habana bridge is imported, and `devtools/hpu/serve.sh` launches
through `devtools/hpu/launch.py`, which guarantees that ordering. The drop-in is
kept because the vLLM units are still installed: if they are started again, they
need it.

Note the value is a *single path* here too. Synapse accepts one, and a
colon-separated list breaks the HPU recipe cache — see the Gaudi page in
`docs/`.

Apply with:

```bash
devtools/hpu/host/install.sh
```

It skips units that are not installed, and reloads systemd when done. Override
`UNITS` to target others.

## Not recorded here

`vllm-1.service.d/90-batch-decode.conf` sets `VLLM_HPU_DSV41_BATCH_DECODE` and
`HCL_TP2_DIRECT_MAX_COUNT`. That one predates this work and belongs to the vLLM
deployment, so it is deliberately left alone rather than copied into this
repository.
