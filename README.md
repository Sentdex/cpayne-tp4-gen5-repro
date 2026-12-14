# C-Payne CP-0551 (Switchtec PM50100) — Minimal TP4 PCIe Gen5 Wedge Reproducer

Zero-download, **100% public upstream `vllm/vllm-openai:latest`** reproducer for the hard upstream-link wedge (`4c:00.0 = ffffffff`, root port locked at `2.5 GT/s, DLActive-, Train+`, `UESta=0, CESta=0`, unrecoverable via Link Retrain / Link Disable / Secondary Bus Reset, requires hard power cycle).

Uses standard `DeepseekV3ForCausalLM` (FP8 MoE + MLA) with `--load-format dummy` (**`3.31 GiB`** model weights/GPU, zero model download, no private images or custom kernels) — sized to fit on **`4× RTX 5070 (12 GB)`** as well as `4× RTX PRO 6000`.

---

## Critical Prerequisite for GeForce RTX 5070 / 5090

NVIDIA's stock Linux driver disables GPU-to-GPU PCIe P2P (`cudaDeviceCanAccessPeer == 0`) on GeForce cards. If P2P is disabled, NCCL bounces traffic through CPU/SHM — which is identical to `NCCL_P2P_DISABLE=1` and **never** triggers the wedge.

Before running on `4× RTX 5070`:
1. Install the **`open-gpu-kernel-modules` PCIe P2P patch** (e.g. tinygrad's `nvidia-open` P2P patch) so `cudaDeviceCanAccessPeer == 1` across all 4 GPUs.
2. Disable PCIe ACS on the CP-0551 downstream ports if enabled by BIOS (`nvidia-smi topo -m` should show `PIX` between all 4 GPUs).
3. After starting the server, verify NCCL actually picked **P2P** (not `SHM`):
   ```bash
   docker logs cpayne-tp4-repro 2>&1 | grep -i "via P2P"
   ```
   You must see `via P2P/CUMEM` or `via P2P/IPC` (not `via SHM`).

---

## Quick Start (3 Commands)

**Host prerequisites:** Linux with Docker, `nvidia-container-toolkit`, `python3`, and `pciutils` (`setpci`, only needed for the optional Gen4↔Gen5 toggle).

```bash
git clone https://github.com/Sentdex/cpayne-tp4-gen5-repro
cd cpayne-tp4-gen5-repro
./run_server.sh
```
This pulls and runs official **`vllm/vllm-openai:latest`** (`v0.22.1`, public on Docker Hub, no auth required) with `model/config.json` (a shrunk 40-layer `DeepseekV3ForCausalLM` FP8 MoE + MLA config: `n_routed_experts=8`, `moe_intermediate_size=1024`, `--load-format dummy`).

Verified end-to-end footprint on Blackwell (`sm_120`):
- Model weights: **`3.31 GiB / GPU`** (loaded in `11.5 s`)
- **True peak `nvidia-smi` VRAM (boot through crash):** **`10.95 GiB / GPU`** (`11,180–11,211 MiB` — fits inside `12 GB RTX 5070` with no startup spike)
- **Peak GPU power:** **`197–226 W / GPU`** (`852 W` total — strictly under an RTX 5070's `250 W` TDP)

### Run the 8-way concurrent load hammer
```bash
python3 hammer.py --seconds 120
```
*(Use `--seconds 0` to run continuously until wedge.)*

Verified live from a fresh `git clone` of this repo:
- **Gen4 (`sudo ./set_pcie_gen.sh gen4`):** **PASS** — 8/8 waves (`30 s`), `195–223 W/GPU` (`846 W` peak), switch `46.1°C`, `0` errors.
- **Gen5 (`sudo ./set_pcie_gen.sh gen5` on the exact same container):** **HARD WEDGE on Wave 14 (`~26 s`)** at `195–222 W/GPU` (`852 W` peak), GPUs `42–45°C`, switch `49.5°C`, `AER=0`.

---

## Single-Boot Gen4 (PASS) → Gen5 (WEDGE) A/B Test

You can verify the exact 1-register Gen4 vs Gen5 cliff **without rebooting or restarting the container**:

```bash
# 1. Clamp the 4 switch downstream ports + 4 GPUs to Gen4 x16 (LnkCtl2 = 0x0024, SpeedDis+)
sudo ./set_pcie_gen.sh gen4

# 2. Start server & hammer on Gen4 — passes cleanly
./run_server.sh
python3 hammer.py --seconds 60

# 3. Flip the EXACT SAME live container to Gen5 x16 (LnkCtl2 = 0x0005)
sudo ./set_pcie_gen.sh gen5

# 4. Re-run the exact same hammer — wedges on Gen5!
python3 hammer.py --seconds 120
```

---

## Reference Evidence Summary (Andromeda, Single Corsair WS3000 3000W PSU)

All 4 CP-0551 downstream ports (`CN1+2, CN3+4, CN5+6, CN7+8`), all 4 GPUs, all 4 risers, and all 8 MCIO cables were individually verified healthy at `600 W` uncapped.

| Test Configuration | Links | Peak GPU Power | Peak SW Temp | Result |
|---|---|---|---|---|
| **TP3** Flare MXFP4 (`CN3+4, 5+6, 7+8`) @ 600 W | 3× Gen5 x16 | `1,782 W` | `53.8°C` | **PASS** (`lil-bench`, 0 errors) |
| **TP3** Flare MXFP4 (`CN1+2, 5+6, 7+8`) @ 600 W | 3× Gen5 x16 | `1,801 W` | `53.7°C` | **PASS** (`lil-bench`, 0 errors) |
| **TP4** vLLM DS-V4.1 `NCCL_P2P_DISABLE=1` @ 400 W | 4× Gen5 (no P2P) | `1,592 W` | `52.4°C` | **PASS** (15+ min, 13.7 TB USP) |
| **TP4** Flare MXFP4 @ 400 W (`LnkCtl2=0x0024`) | **4× Gen4 x16** | `1,630 W` | `49.6°C` | **PASS** (`lil-bench`, 54k prefill, 0 errors) |
| **TP4** Flare MXFP4 @ 400 W (`LnkCtl2=0x0005`, live flip) | **4× Gen5 x16** | `14–22 W` idle→warmup | `46.2°C` | **WEDGE in `< 1 s`** |
| **TP4** Dummy Dense Llama-14B (BF16) @ 400 W | 4× Gen5 x16 | `1,354 W` | `53.0°C` | **PASS** (33 waves / 60 s) |
| **TP4** Dummy DS-V4.1 (`10.0 GiB/GPU`) | **4× Gen4 x16** | `1,124 W` | `47.4°C` | **PASS** (19 waves / 46 s) |
| **TP4** Dummy DS-V4.1 (`10.0 GiB/GPU`, live flip) | **4× Gen5 x16** | `1,170 W` | `51.3°C` | **WEDGE in `43 s` (Wave 22)** |
| **TP4** Official `vllm/vllm-openai:latest` Dummy DS-V3 FP8 (`3.31 GiB` weights) | **4× Gen5 x16** | **`440 W`** (`103–122 W`/card) | **`51.2°C`** | **WEDGE on Wave 1 (`~14 s`)** |

### Post-Wedge Hardware Signature (Every Single Wedge)
- Upstream root port (`0000:40:03.1`): `UESta = 0`, `CESta = 0`, `SltSta: LinkState+`, `LnkSta: Speed 2.5GT/s, Width x16, DLActive-`
- Switchtec USP (`0000:4c:00.0`): config space reads `ff ff ff ff`
- Link Retrain, Link Disable (`0.5 s`) → Re-enable, and Secondary Bus Reset (`0.2 s`) all remain permanently stuck at `Speed 2.5GT/s, Train+, DLActive-` (control test on healthy switch immediately retrains back to `16 GT/s, x16, DLActive+`).
- **On-board LEDs at exact moment of wedge:** Red **`FAULT` LED turns ON**, **`HEARTBEAT` LED turns OFF** (confirming an on-board PMBus VRM / `LGA80D` rail fault & PM50100 power-down — which also explains why PCIe Link Retrain / Disable / SBR cannot recover it and why Switchtec non-volatile firmware crash logs are empty).
