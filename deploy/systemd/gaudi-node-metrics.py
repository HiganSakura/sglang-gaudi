#!/usr/bin/env python3
"""node_exporter textfile collector for Intel Gaudi (Habana) card status.

Runs an `hl-smi` selective CSV query and writes Prometheus text-format metrics
into the node_exporter textfile collector directory. Invoked periodically by
`gaudi-metrics.timer`. Independent of any vLLM/HPU workload.
"""
import os
import subprocess
import sys
import tempfile

TEXTFILE_DIR = "/var/lib/node_exporter/textfile_collector"
OUT = os.path.join(TEXTFILE_DIR, "gaudi.prom")
MIB = 1024 * 1024

# power.limit is intentionally omitted: hl-smi reports it in mW but labels it
# "[W]" (550000). power.max is correct (550 W).
FIELDS = [
    "index", "name", "bus_id",
    "memory.used", "memory.free", "memory.total",
    "utilization.aip", "utilization.memory",
    "power.draw", "power.max",
    "temperature.aip", "clocks.current.soc",
]


def run_hl_smi():
    cmd = ["hl-smi", "-Q", ",".join(FIELDS), "-f", "csv,noheader,nounits"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        raise RuntimeError(f"hl-smi rc={res.returncode}: {res.stderr.strip()}")
    return res.stdout


def num(value):
    value = value.strip()
    try:
        return int(value)
    except ValueError:
        return float(value)


def render(rows):
    lines = []

    def emit(name, help_text, samples):
        if not samples:
            return
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} gauge")
        for labels, value in samples:
            lines.append(f"{name}{labels} {value}")

    info, used, free, total, uaip, umem, draw, pmax, temp, clk = ([] for _ in range(10))
    # hl-smi's `index` is a logical enumeration that reorders across reboots, so
    # it must not be used as the card identity: key on the stable PCI bus_id and
    # derive a deterministic `device` index from the sorted bus order. Otherwise
    # the same physical card shows up under two `device` labels in one query.
    for idx, r in enumerate(sorted(rows, key=lambda row: row[2].strip())):
        name, bus = r[1].strip(), r[2].strip()
        labels = f'{{device="{idx}",name="{name}",bus_id="{bus}"}}'
        info.append((labels, 1))
        used.append((labels, int(r[3]) * MIB))
        free.append((labels, int(r[4]) * MIB))
        total.append((labels, int(r[5]) * MIB))
        uaip.append((labels, num(r[6])))
        umem.append((labels, num(r[7])))
        draw.append((labels, num(r[8])))
        pmax.append((labels, num(r[9])))
        temp.append((labels, num(r[10])))
        clk.append((labels, num(r[11])))

    emit("gaudi_device_info", "Intel Gaudi device identity", info)
    lines.append("# HELP gaudi_device_count Number of Intel Gaudi devices")
    lines.append("# TYPE gaudi_device_count gauge")
    lines.append(f"gaudi_device_count {len(rows)}")
    emit("gaudi_hbm_memory_used_bytes", "Intel Gaudi HBM used bytes", used)
    emit("gaudi_hbm_memory_free_bytes", "Intel Gaudi HBM free bytes", free)
    emit("gaudi_hbm_memory_total_bytes", "Intel Gaudi HBM total bytes", total)
    emit("gaudi_utilization_aip_percent", "Intel Gaudi compute (AIP) utilization percent", uaip)
    emit("gaudi_utilization_memory_percent", "Intel Gaudi memory controller utilization percent", umem)
    emit("gaudi_power_draw_watts", "Intel Gaudi power draw (W)", draw)
    emit("gaudi_power_max_watts", "Intel Gaudi power cap (W)", pmax)
    emit("gaudi_temperature_aip_celsius", "Intel Gaudi AIP temperature (C)", temp)
    emit("gaudi_clock_soc_mhz", "Intel Gaudi SoC clock (MHz)", clk)
    lines.append("")
    return "\n".join(lines) + "\n"


def main():
    os.makedirs(TEXTFILE_DIR, exist_ok=True)
    try:
        rows = [ln.split(",") for ln in run_hl_smi().splitlines() if ln.strip()]
        text = render(rows)
    except Exception as exc:  # keep previous sample on failure; flag it
        text = (
            "# HELP gaudi_collector_success 1 when the Gaudi collector succeeded\n"
            "# TYPE gaudi_collector_success gauge\n"
            "gaudi_collector_success 0\n"
        )
        sys.stderr.write(f"gaudi collector error: {exc}\n")
    fd, tmp = tempfile.mkstemp(dir=TEXTFILE_DIR, prefix=".gaudi.", suffix=".tmp")
    with os.fdopen(fd, "w") as fh:
        fh.write(text)
    os.chmod(tmp, 0o644)  # node_exporter runs as a non-root user
    os.replace(tmp, OUT)


if __name__ == "__main__":
    main()
