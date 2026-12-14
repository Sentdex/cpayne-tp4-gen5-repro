#!/usr/bin/env bash
# set_pcie_gen.sh — Live-switch the 4 GPUs and their parent PCIe switch downstream ports
# between PCIe Gen4 x16 (with Hardware Autonomous Speed Disable, LnkCtl2=0x0024)
# and PCIe Gen5 x16 (LnkCtl2=0x0005), without rebooting or restarting vLLM.
#
# Usage:
#   sudo ./set_pcie_gen.sh gen4   # Lock downstream switch links to Gen4 (16 GT/s) -> PASS
#   sudo ./set_pcie_gen.sh gen5   # Restore downstream switch links to Gen5 (32 GT/s) -> WEDGE
set -euo pipefail

MODE="${1:-}"
if [[ "$MODE" != "gen4" && "$MODE" != "gen5" ]]; then
  echo "Usage: sudo $0 [gen4|gen5]" >&2
  exit 1
fi

if [[ "$MODE" == "gen4" ]]; then
  # Target Link Speed = 4 (16 GT/s) | Hardware Autonomous Speed Disable (bit 5 = 0x20)
  # Setting SpeedDis+ prevents Blackwell GPUs from continuously trying to upclock back to Gen5.
  VAL="0024"
else
  # Target Link Speed = 5 (32 GT/s) | SpeedDis-
  VAL="0005"
fi

mapfile -t GPUS < <(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | sed 's/^0000//; s/^://; s/^0000://; s/^/0000:/' | tr 'A-F' 'a-f')
if [[ "${#GPUS[@]}" -lt 2 ]]; then
  echo "ERROR: Could not detect GPUs via nvidia-smi" >&2
  exit 1
fi

DSPS=()
for gpu in "${GPUS[@]}"; do
  parent_path=$(readlink -f "/sys/bus/pci/devices/$gpu/..")
  parent_bdf=$(basename "$parent_path")
  DSPS+=("$parent_bdf")
done

echo "Mode: $MODE (LnkCtl2 low bits -> 0x$VAL)"
for dev in "${DSPS[@]}" "${GPUS[@]}"; do
  cur=$(setpci -s "$dev" CAP_EXP+30.w)
  new=$(printf "%04x" $(( (0x$cur & 0xffd0) | 0x$VAL )))
  setpci -s "$dev" CAP_EXP+30.w="$new"
  echo "  $dev: LnkCtl2 $cur -> $new"
done

for dsp in "${DSPS[@]}"; do
  ctl=$(setpci -s "$dsp" CAP_EXP+10.w)
  ctl_rt=$(printf "%04x" $(( 0x$ctl | 0x0020 )))
  setpci -s "$dsp" CAP_EXP+10.w="$ctl_rt"
done

sleep 1
echo "Current GPU PCIe link states:"
nvidia-smi --query-gpu=index,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,power.limit --format=csv,noheader
