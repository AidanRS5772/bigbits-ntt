#!/usr/bin/env bash
# Bootstrap an Ubuntu/Debian GCP VM for AVX-512 & NVIDIA Vulkan GPU testing of `bigbits-ntt`.
#
#   ./scripts/gcp-setup.sh [options]
#
# Options:
#   --driver PKG     specific non-headless NVIDIA driver package (default: auto-detect latest
#                    nvidia-driver-*-open or nvidia-driver-* from apt)
#   --with-cuda      also install CUDA Toolkit (nvidia-cuda-toolkit) for docs/plans/cuda.md
#   --skip-driver    skip NVIDIA driver install (use on CPU-only AVX-512 VMs like c4d/c4)
#   --skip-apt       skip all apt-get installs
#   --skip-rustup    keep existing Rust installation
#   --no-fetch       skip `cargo fetch`
#   -h, --help       show this help
#
# Note: Installs the FULL non-headless NVIDIA driver (NOT nvidia-headless-*) so libnvidia-gl-*
# and nvidia_icd.json are present for wgpu's Vulkan backend on headless Linux. If the NVIDIA
# driver is newly installed, reboot and re-run this script once to verify Vulkan + shaderInt64.
set -euo pipefail

usage() { sed -n '2,18p' "$0" >&2; exit 0; }

DRIVER_PKG=""
WITH_CUDA=0
SKIP_DRIVER=0
SKIP_APT=0
SKIP_RUSTUP=0
NO_FETCH=0

while [ $# -gt 0 ]; do
    case "$1" in
        --driver) DRIVER_PKG=$2; shift ;;
        --driver=*) DRIVER_PKG=${1#--driver=} ;;
        --with-cuda) WITH_CUDA=1 ;;
        --skip-driver) SKIP_DRIVER=1 ;;
        --skip-apt) SKIP_APT=1 ;;
        --skip-rustup) SKIP_RUSTUP=1 ;;
        --no-fetch) NO_FETCH=1 ;;
        -h | --help) usage ;;
        *) echo "gcp-setup.sh: unknown option '$1'" >&2; usage ;;
    esac
    shift
done

ROOT=$(cd "$(dirname "$0")/.." && pwd)
log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }

NEEDS_REBOOT=0

# 1. Base OS packages + Vulkan loader
if [ "$SKIP_APT" = 0 ]; then
    if command -v apt-get >/dev/null 2>&1; then
        log "installing OS build tools, kernel headers, and Vulkan loader via apt-get"
        export DEBIAN_FRONTEND=noninteractive
        sudo apt-get update
        sudo apt-get install -y \
            build-essential \
            pkg-config \
            git \
            curl \
            ca-certificates \
            python3 \
            rsync \
            pciutils \
            util-linux \
            libvulkan1 \
            vulkan-tools \
            "linux-headers-$(uname -r)" || {
                log "warning: exact linux-headers-$(uname -r) unavailable; installing linux-headers-generic"
                sudo apt-get install -y linux-headers-generic
            }
    else
        log "warning: apt-get not found; install gcc, pkg-config, git, curl, python3, rsync, libvulkan1, vulkan-tools manually"
    fi
else
    log "skipping base apt-get packages (--skip-apt)"
fi

# 2. NVIDIA driver (full non-headless driver so Vulkan ICD + libnvidia-gl are installed)
HAS_NVIDIA_PCI=0
if command -v lspci >/dev/null 2>&1 && lspci | grep -qi nvidia; then
    HAS_NVIDIA_PCI=1
fi

nvidia_vulkan_ready() {
    command -v nvidia-smi >/dev/null 2>&1 \
        && nvidia-smi >/dev/null 2>&1 \
        && command -v vulkaninfo >/dev/null 2>&1 \
        && vulkaninfo --summary 2>/dev/null | grep -qi 'DRIVER_ID_NVIDIA_PROPRIETARY'
}

if [ "$SKIP_APT" = 0 ] && [ "$SKIP_DRIVER" = 0 ]; then
    if [ "$HAS_NVIDIA_PCI" = 0 ]; then
        log "no NVIDIA GPU detected on PCI bus (lspci); skipping NVIDIA driver install"
    elif nvidia_vulkan_ready; then
        log "NVIDIA driver and Vulkan ICD are already active and verified"
    else
        if [ -z "$DRIVER_PKG" ]; then
            # Prefer full non-headless -open drivers (supported by L4/T4/A100/H100) then proprietary
            for cand in \
                nvidia-driver-575-open \
                nvidia-driver-570-open \
                nvidia-driver-565-open \
                nvidia-driver-550-open \
                nvidia-driver-570 \
                nvidia-driver-550 \
                nvidia-driver-535; do
                if apt-cache show "$cand" >/dev/null 2>&1; then
                    DRIVER_PKG=$cand
                    break
                fi
            done
        fi
        if [ -z "$DRIVER_PKG" ]; then
            log "error: could not find a non-headless nvidia-driver-* package via apt-cache; pass --driver <pkg>"
            exit 1
        fi
        log "installing full non-headless NVIDIA driver ($DRIVER_PKG) for Vulkan + nvidia-smi support"
        export DEBIAN_FRONTEND=noninteractive
        sudo apt-get install -y "$DRIVER_PKG"
        if ! nvidia_vulkan_ready; then
            NEEDS_REBOOT=1
        fi
    fi

    if [ "$WITH_CUDA" = 1 ]; then
        log "installing CUDA Toolkit (nvidia-cuda-toolkit) as requested by --with-cuda"
        export DEBIAN_FRONTEND=noninteractive
        sudo apt-get install -y nvidia-cuda-toolkit
    fi
else
    log "skipping NVIDIA driver installation (--skip-driver or --skip-apt)"
fi

# 3. Rust toolchain via rustup
if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
fi

if [ "$SKIP_RUSTUP" = 0 ]; then
    if ! command -v rustup >/dev/null 2>&1; then
        log "installing rustup (stable toolchain)"
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
        # shellcheck source=/dev/null
        . "$HOME/.cargo/env"
    else
        log "updating rustup stable toolchain"
        rustup update stable
        rustup default stable
    fi
    rustup component add clippy rustfmt
else
    log "skipping rustup (--skip-rustup)"
fi

if ! command -v rustc >/dev/null 2>&1; then
    echo "error: rustc not found on PATH; run without --skip-rustup or source ~/.cargo/env" >&2
    exit 1
fi

# 4. Pre-fetch Cargo dependencies (includes bigbits-ntt-old git dev-dependency)
if [ "$NO_FETCH" = 0 ] && [ -f "$ROOT/Cargo.toml" ]; then
    log "pre-fetching Cargo dependencies in $ROOT"
    if ! (cd "$ROOT" && cargo fetch); then
        log "warning: cargo fetch failed (if bigbits-ntt is private, ensure GitHub SSH agent forwarding or credentials are active)"
    fi
fi

# 5. Readiness report
log "=== Environment Summary ==="
uname -srm
if [ -r /proc/cpuinfo ]; then
    MODEL=$(grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //' || true)
    FLAGS=$(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -E '^(avx|avx2|fma|bmi2|avx512f|avx512dq|avx512vl|avx512bw)$' | sort -u | tr '\n' ' ' || true)
    echo "CPU model : ${MODEL:-unknown}"
    echo "vCPUs     : $(nproc 2>/dev/null || echo unknown)"
    echo "SIMD flags: ${FLAGS:-none}"
    if ! printf '%s\n' "$FLAGS" | grep -qw avx512f; then
        echo "WARNING   : avx512f NOT detected (30-bit AVX-512 lanes will not run)." >&2
    fi
    if ! printf '%s\n' "$FLAGS" | grep -qw avx512dq; then
        echo "WARNING   : avx512dq NOT detected (60-bit AVX-512 lanes will not run)." >&2
    fi
fi
free -h 2>/dev/null | head -n 2 || true
df -h "$ROOT" 2>/dev/null || true
echo "rustc     : $(rustc -V)"
echo "cargo     : $(cargo -V)"

if [ "$HAS_NVIDIA_PCI" = 1 ]; then
    echo
    echo "=== NVIDIA GPU & Vulkan Status ==="
    if [ "$NEEDS_REBOOT" = 1 ]; then
        cat <<'EOF'
NVIDIA driver packages were just installed and require a reboot to load the kernel module.
Run:
    sudo reboot

After reconnecting via SSH, re-run `./scripts/gcp-setup.sh` to verify nvidia-smi and Vulkan!
EOF
        exit 0
    fi

    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv
    else
        echo "WARNING: nvidia-smi failed — reboot or inspect driver installation." >&2
    fi

    if [ -f /usr/share/vulkan/icd.d/nvidia_icd.json ] || [ -f /etc/vulkan/icd.d/nvidia_icd.json ]; then
        echo "Vulkan ICD: found nvidia_icd.json"
    else
        echo "WARNING: nvidia_icd.json not found in /usr/share/vulkan/icd.d or /etc/vulkan/icd.d!" >&2
        echo "         Make sure libnvidia-gl-* (non-headless driver) is installed." >&2
    fi

    if command -v vulkaninfo >/dev/null 2>&1; then
        VSUM=$(vulkaninfo --summary 2>&1 || true)
        echo "$VSUM" | grep -E 'deviceName|driverID|driverInfo|apiVersion' || true
        if ! printf '%s\n' "$VSUM" | grep -qi 'DRIVER_ID_NVIDIA_PROPRIETARY'; then
            echo "WARNING: vulkaninfo did NOT report DRIVER_ID_NVIDIA_PROPRIETARY (may be hitting llvmpipe or no device)." >&2
        fi
        SH64=$(vulkaninfo 2>/dev/null | grep -m1 'shaderInt64' || true)
        echo "Vulkan 64b: ${SH64:-unknown}"
    fi
fi

cat <<'EOF'

Setup complete. If `cargo` is not yet in your current shell PATH, run:
    source "$HOME/.cargo/env"

Next steps:
    ./scripts/avx512-gpu-bench.sh --quick   # fast AVX-512 + NVIDIA GPU smoke run
    ./scripts/avx512-gpu-bench.sh           # full correctness, benchmarks & GPU utilization report
EOF
