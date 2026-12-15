#!/usr/bin/env bash
# AVX-512 + NVIDIA GPU correctness, benchmark, and GPU utilization collector for `bigbits-ntt`.
#
#   ./scripts/avx512-gpu-bench.sh [options]
#
# Options:
#   --quick                  faster smoke test + smaller benchmark matrix (skips tune --only device)
#   --only-correctness       run only correctness tests (AVX-512 + GPU)
#   --only-cpu               run only AVX-512 correctness & CPU benchmarks (skip GPU steps)
#   --only-gpu               run only NVIDIA GPU correctness, GPU vs CPU timings & utilization
#   --no-criterion           skip Criterion `cargo bench --bench ntt` (keep ab.py + profile_one)
#   --tune-device            run `examples/tune --only device` (on by default in full mode)
#   --no-tune-device         skip `examples/tune --only device`
#   --costs                  also run `profile_costs` on the AVX-512 build (logs/costs-avx512.txt)
#   --pairs N                paired interleaved rounds for scripts/ab.py (default: 5, quick: 3)
#   --poll-ms MS             nvidia-smi telemetry polling interval in ms (default: 100)
#   --out DIR                output directory (default: target/gcp-run-<YYYYMMDD-HHMMSS>)
#   --allow-no-avx512        continue even if avx512f/avx512dq are absent from /proc/cpuinfo
#   --allow-no-gpu           continue even if nvidia-smi/Vulkan NVIDIA GPU is absent
#   --allow-non-nvidia       allow non-NVIDIA Vulkan adapters in GPU correctness verification
#   -h, --help               show this help
#
# Outputs under <out>/:
#   summary.md               full report: hardware, correctness, AVX-512 vs AVX2, GPU utilization,
#                            and GPU-vs-CPU crossover tables
#   cpu-benchmarks.csv       structured profile_one CPU timings (scalar, avx2, avx512, native)
#   gpu-benchmarks.csv       structured GPU & matching CPU timings (including int64/native64 A/B)
#   gpu-utilization.csv      raw nvidia-smi telemetry during GPU benchmark workloads
#   gpu-phases.csv           start/end timestamps for each GPU workload (used to slice telemetry)
#   gpu-utilization-tune.csv raw nvidia-smi telemetry during `examples/tune --only device`
#   criterion/               saved Criterion baselines (`avx2`, `avx512`, `native`) for later diffs
#   env.txt, gpu-info.txt, vulkan-info.txt, logs/
#
# Exit status: 0 if all enabled checks pass, 1 if any correctness check, build, or GPU check fails.
set -euo pipefail

usage() { sed -n '2,34p' "$0" >&2; exit 0; }

QUICK=0
RUN_CORRECTNESS=1
RUN_BENCH=1
RUN_CPU=1
RUN_GPU=1
RUN_CRITERION=1
TUNE_DEVICE=""
RUN_COSTS=0
AB_PAIRS=""
POLL_MS=100
OUT=""
ALLOW_NO_AVX512=0
ALLOW_NO_GPU=0
ALLOW_NON_NVIDIA=0

while [ $# -gt 0 ]; do
    case "$1" in
        --quick) QUICK=1 ;;
        --only-correctness) RUN_CORRECTNESS=1; RUN_BENCH=0 ;;
        --only-cpu) RUN_CPU=1; RUN_GPU=0 ;;
        --only-gpu) RUN_CPU=0; RUN_GPU=1 ;;
        --no-criterion) RUN_CRITERION=0 ;;
        --tune-device) TUNE_DEVICE=1 ;;
        --no-tune-device) TUNE_DEVICE=0 ;;
        --costs) RUN_COSTS=1 ;;
        --pairs) AB_PAIRS=$2; shift ;;
        --pairs=*) AB_PAIRS=${1#--pairs=} ;;
        --poll-ms) POLL_MS=$2; shift ;;
        --poll-ms=*) POLL_MS=${1#--poll-ms=} ;;
        --out) OUT=$2; shift ;;
        --out=*) OUT=${1#--out=} ;;
        --allow-no-avx512) ALLOW_NO_AVX512=1 ;;
        --allow-no-gpu) ALLOW_NO_GPU=1 ;;
        --allow-non-nvidia) ALLOW_NON_NVIDIA=1 ;;
        -h | --help) usage ;;
        *) echo "avx512-gpu-bench.sh: unknown option '$1'" >&2; usage ;;
    esac
    shift
done

if [ -z "$TUNE_DEVICE" ]; then
    if [ "$QUICK" = 1 ]; then TUNE_DEVICE=0; else TUNE_DEVICE=1; fi
fi
if [ -z "$AB_PAIRS" ]; then
    if [ "$QUICK" = 1 ]; then AB_PAIRS=3; else AB_PAIRS=5; fi
fi

if [ -f "$HOME/.cargo/env" ]; then
    # shellcheck source=/dev/null
    . "$HOME/.cargo/env"
fi

ROOT=$(cd "$(dirname "$0")/.." && pwd)
STAMP=$(date '+%Y%m%d-%H%M%S')
if [ -z "$OUT" ]; then
    OUT="$ROOT/target/gcp-run-$STAMP"
else
    case "$OUT" in
        /*) ;;
        *) OUT="$ROOT/$OUT" ;;
    esac
fi

LOGS="$OUT/logs"
TARGETS="$ROOT/target/gcp-builds"
CRIT_HOME="$OUT/criterion"
SUMMARY="$OUT/summary.md"
ENV_FILE="$OUT/env.txt"
GPU_INFO="$OUT/gpu-info.txt"
VULKAN_INFO="$OUT/vulkan-info.txt"
CPU_CSV="$OUT/cpu-benchmarks.csv"
GPU_CSV="$OUT/gpu-benchmarks.csv"
GPU_UTIL_CSV="$OUT/gpu-utilization.csv"
GPU_TUNE_UTIL_CSV="$OUT/gpu-utilization-tune.csv"
GPU_PHASES_CSV="$OUT/gpu-phases.csv"

mkdir -p "$LOGS" "$TARGETS"

log() { printf '[%s] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }

NSMI_PID=""
cleanup() {
    if [ -n "$NSMI_PID" ] && kill -0 "$NSMI_PID" 2>/dev/null; then
        kill "$NSMI_PID" 2>/dev/null || true
        wait "$NSMI_PID" 2>/dev/null || true
    fi
    NSMI_PID=""
}
trap 'cleanup; exit 130' INT TERM HUP
trap 'cleanup' EXIT

cpu_model() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 'model name' /proc/cpuinfo | sed 's/.*: //'
    else
        sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m
    fi
}

cpu_flags() {
    if [ -r /proc/cpuinfo ]; then
        grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' \
            | grep -E '^(avx|avx2|fma|bmi2|avx512f|avx512dq|avx512vl|avx512bw)$' \
            | sort -u | tr '\n' ' '
    fi
}

FLAGS=$(cpu_flags)
CPU_MODEL=$(cpu_model)
VCPUS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)
SHA=$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)
BRANCH=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)
DIRTY=$([ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null || true)" ] && echo "-dirty" || true)
RUSTC_V=$(rustc -V)

# Pre-flight hardware validation
if [ "$RUN_CPU" = 1 ]; then
    if [ "$(uname -m)" != "x86_64" ] \
        || ! printf '%s\n' "$FLAGS" | grep -qw avx512f \
        || ! printf '%s\n' "$FLAGS" | grep -qw avx512dq; then
        if [ "$ALLOW_NO_AVX512" = 0 ]; then
            log "error: AVX-512F + AVX-512DQ not detected (arch=$(uname -m), flags='${FLAGS}'). Pass --allow-no-avx512 or --only-gpu."
            exit 1
        fi
        log "warning: AVX-512F + AVX-512DQ not fully detected; continuing due to --allow-no-avx512"
    fi
fi

HAS_NSMI=0
GPU_SUMMARY_LINE="none"
if [ "$RUN_GPU" = 1 ]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        HAS_NSMI=1
        GPU_SUMMARY_LINE=$(nvidia-smi --query-gpu=name,driver_version,memory.total,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader | head -n 1 || echo "NVIDIA GPU")
    elif [ "$ALLOW_NO_GPU" = 0 ]; then
        log "error: nvidia-smi failed or not installed. Run ./scripts/gcp-setup.sh (and reboot), or pass --only-cpu / --allow-no-gpu."
        exit 1
    else
        log "warning: nvidia-smi unavailable; continuing due to --allow-no-gpu"
    fi

    if command -v vulkaninfo >/dev/null 2>&1; then
        if ! vulkaninfo --summary 2>/dev/null | grep -qi 'DRIVER_ID_NVIDIA_PROPRIETARY'; then
            if [ "$ALLOW_NON_NVIDIA" = 0 ] && [ "$ALLOW_NO_GPU" = 0 ]; then
                log "error: vulkaninfo --summary does not show DRIVER_ID_NVIDIA_PROPRIETARY. Ensure the full non-headless NVIDIA driver (libnvidia-gl-* + nvidia_icd.json) is installed."
                exit 1
            fi
            log "warning: vulkaninfo --summary did not report DRIVER_ID_NVIDIA_PROPRIETARY"
        fi
    fi
fi

# Capture static hardware & driver info
{
    echo "date: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "repo: bigbits-ntt"
    echo "git: $BRANCH @ $SHA$DIRTY"
    echo "host: $(uname -srm)"
    echo "cpu: $CPU_MODEL"
    echo "vcpus: $VCPUS"
    echo "flags: $FLAGS"
    echo "rustc: $RUSTC_V"
    echo "cargo: $(cargo -V)"
    echo "quick: $QUICK  cpu: $RUN_CPU  gpu: $RUN_GPU  criterion: $RUN_CRITERION  tune_device: $TUNE_DEVICE"
    echo
    echo "=== lscpu ==="
    lscpu 2>/dev/null || true
    echo
    echo "=== free -h ==="
    free -h 2>/dev/null || true
} >"$ENV_FILE"

if [ "$HAS_NSMI" = 1 ]; then
    {
        echo "=== nvidia-smi ==="
        nvidia-smi
        echo
        echo "=== nvidia-smi -q (summary & PCIe/memory/clocks) ==="
        nvidia-smi -q
    } >"$GPU_INFO" 2>&1 || true
fi

if command -v vulkaninfo >/dev/null 2>&1; then
    {
        echo "=== vulkaninfo --summary ==="
        vulkaninfo --summary
        echo
        echo "=== shaderInt64 & compute limits ==="
        vulkaninfo | grep -E 'deviceName|driverName|driverInfo|shaderInt64|maxStorageBufferRange|maxComputeSharedMemorySize|maxComputeWorkGroupInvocations|maxComputeWorkGroupCount|maxBufferSize' | head -n 80
    } >"$VULKAN_INFO" 2>&1 || true
fi

{
    echo "# bigbits-ntt AVX-512 & NVIDIA GPU Run ($STAMP)"
    echo
    echo "- **Date**: $(date '+%Y-%m-%d %H:%M:%S %z')"
    echo "- **Commit**: \`$SHA$DIRTY\` (\`$BRANCH\`)"
    echo "- **Host**: $(uname -srm)"
    echo "- **CPU**: $CPU_MODEL ($VCPUS vCPUs)"
    echo "- **SIMD flags**: \`$FLAGS\`"
    echo "- **GPU**: \`$GPU_SUMMARY_LINE\`"
    echo "- **Rust**: \`$RUSTC_V\`"
    echo "- **Mode**: quick=$QUICK, cpu=$RUN_CPU, gpu=$RUN_GPU, ab_pairs=$AB_PAIRS, poll_ms=$POLL_MS"
    echo
} >"$SUMMARY"

FAILED=0

# run_step NAME CHECK_MODE CMD...
# CHECK_MODE: plain | no-not-checked | nvidia-device
run_step() {
    local name=$1 mode=$2
    shift 2
    local logf="$LOGS/$name.log"
    local start secs rc status note
    log "step [$name]: $*"
    start=$(date +%s)
    rc=0
    (cd "$ROOT" && "$@") >"$logf" 2>&1 || rc=$?
    secs=$(($(date +%s) - start))
    status="PASS"
    note=""
    if [ "$rc" -ne 0 ]; then
        status="FAIL (exit $rc)"
        grep -qE 'SIGILL|signal: 4' "$logf" && status="FAIL (SIGILL)"
        FAILED=1
    else
        case "$mode" in
            no-not-checked)
                if [ "$ALLOW_NO_AVX512" = 0 ] && grep -q 'NOT checked' "$logf"; then
                    status="FAIL (AVX-512 NOT checked)"
                    FAILED=1
                fi
                ;;
            nvidia-device)
                if [ "$ALLOW_NO_GPU" = 0 ] && grep -q 'NOT checked' "$logf"; then
                    status="FAIL (GPU NOT checked)"
                    FAILED=1
                elif [ "$ALLOW_NON_NVIDIA" = 0 ] && [ "$ALLOW_NO_GPU" = 0 ]; then
                    if grep -qiE 'llvmpipe|lavapipe|SwiftShader' "$logf"; then
                        status="FAIL (ran on software Vulkan)"
                        FAILED=1
                    elif ! grep -qi 'on .*NVIDIA' "$logf"; then
                        status="FAIL (adapter not NVIDIA)"
                        FAILED=1
                    fi
                fi
                note=$(grep -m1 ' on ' "$logf" | sed 's/.* on /adapter: /' || true)
                ;;
        esac
    fi
    log "step [$name]: $status (${secs}s)${note:+ [$note]}"
    printf '| `%s` | %s%s | %ss | `logs/%s.log` |\n' \
        "$name" "$status" "${note:+ ($note)}" "$secs" "$name" >>"$SUMMARY"
    if [ "$status" != "PASS" ]; then
        {
            echo
            echo "<details><summary>Failure excerpt: $name</summary>"
            echo
            echo '```'
            grep -E '^test result|panicked|FAILED|failures:|SIGILL|NOT checked|^error' "$logf" | head -n 40 || tail -n 30 "$logf"
            echo '```'
            echo "</details>"
            echo
        } >>"$SUMMARY"
    fi
    return 0
}

# Build unit-test lib binary in isolated target dir and print executable path
build_lib_test_exe() {
    local label=$1 flags=$2 extra_features=$3
    local tdir="$TARGETS/$label"
    local jfile="$LOGS/build-$label.json"
    local feat_args=()
    [ -n "$extra_features" ] && feat_args=(--features "$extra_features")
    log "building release unit-test binary [$label] (RUSTFLAGS='$flags' features='${extra_features:-default}')"
    if ! (cd "$ROOT" && CARGO_TARGET_DIR="$tdir" RUSTFLAGS="$flags" \
        cargo test --release --lib --no-run ${feat_args[@]+"${feat_args[@]}"} --message-format=json \
        >"$jfile" 2>"$LOGS/build-$label.stderr"); then
        log "error: failed to build unit-test binary [$label] (see $LOGS/build-$label.stderr)"
        return 1
    fi
    python3 - "$jfile" <<'PY'
import json, sys
exe = ""
with open(sys.argv[1]) as f:
    for line in f:
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if msg.get("reason") == "compiler-artifact" and msg.get("profile", {}).get("test") and msg.get("executable"):
            if "lib" in msg.get("target", {}).get("kind", []):
                exe = msg["executable"]
if not exe:
    sys.exit("could not locate lib unit-test executable in cargo JSON output")
print(exe)
PY
}

# Run profile_one on an already-built binary and print the time in ns
run_profile_one() {
    local exe=$1 kind=$2 n=$3 extra_env=$4
    local out val
    # shellcheck disable=SC2086
    out=$(env $extra_env NTT_ONE="$kind" NTT_N="$n" "$exe" profile::profile_one --exact --ignored --nocapture 2>&1) || {
        log "error: profile_one failed (kind=$kind n=$n env='$extra_env'): $(printf '%s' "$out" | tail -n 5)"
        return 1
    }
    val=$(printf '%s\n' "$out" | awk '$1 == "one" && NF == 4 { print $4; exit }')
    if [ -z "$val" ]; then
        log "error: no 'one' line from profile_one (kind=$kind n=$n): $(printf '%s' "$out" | tail -n 5)"
        return 1
    fi
    printf '%s' "$val"
}

start_gpu_sampler() {
    local outfile=$1
    if [ "$HAS_NSMI" = 1 ]; then
        log "starting nvidia-smi telemetry sampler (${POLL_MS}ms) -> $outfile"
        nvidia-smi \
            --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,clocks.gr,clocks.mem,power.draw,temperature.gpu,pstate \
            --format=csv,nounits \
            --loop-ms="$POLL_MS" >"$outfile" 2>&1 &
        NSMI_PID=$!
        sleep 0.3
    fi
}

stop_gpu_sampler() {
    if [ -n "$NSMI_PID" ] && kill -0 "$NSMI_PID" 2>/dev/null; then
        sleep 0.3
        kill "$NSMI_PID" 2>/dev/null || true
        wait "$NSMI_PID" 2>/dev/null || true
        NSMI_PID=""
        log "stopped nvidia-smi telemetry sampler"
    fi
}

# --- Part 1 & 2: Correctness ---
if [ "$RUN_CORRECTNESS" = 1 ]; then
    {
        echo "## 1. Correctness Scorecard"
        echo
        echo "| Check | Status | Time | Log |"
        echo "|---|---|---:|---|"
    } >>"$SUMMARY"

    if [ "$RUN_CPU" = 1 ]; then
        # Generic runtime detection of AVX-512F + AVX-512DQ
        run_step "generic-cpu-detect" plain \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test test_the_cpu_is_asked_as_std_asks -- --nocapture
        run_step "generic-vector-lanes" no-not-checked \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test test_vector_lanes_agree_with_one -- --nocapture
        run_step "generic-debug" plain \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test
        run_step "generic-release" plain \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
            cargo test --release
        if [ "$QUICK" = 0 ]; then
            run_step "generic-nostd" plain \
                env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
                cargo test --no-default-features --test no_std
            run_step "generic-files" plain \
                env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
                cargo test --features files
            run_step "generic-doc" plain \
                env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
                cargo test --doc
            run_step "generic-api-tour" plain \
                env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" \
                cargo run --example api_tour
        fi
        FUZZ_N=3000
        [ "$QUICK" = 1 ] && FUZZ_N=500
        run_step "generic-fuzz-$FUZZ_N" plain \
            env CARGO_TARGET_DIR="$TARGETS/generic" RUSTFLAGS="" NTT_FUZZ="$FUZZ_N" \
            cargo test --release test_any_tuning

        # Compile-time AVX-512F + AVX-512DQ builds
        if [ "$QUICK" = 0 ]; then
            run_step "avx512-debug" plain \
                env CARGO_TARGET_DIR="$TARGETS/avx512" RUSTFLAGS="-C target-feature=+avx512f,+avx512dq" \
                cargo test
        fi
        run_step "avx512-release" plain \
            env CARGO_TARGET_DIR="$TARGETS/avx512" RUSTFLAGS="-C target-feature=+avx512f,+avx512dq" \
            cargo test --release
        run_step "avx512-nostd" plain \
            env CARGO_TARGET_DIR="$TARGETS/avx512" RUSTFLAGS="-C target-feature=+avx512f,+avx512dq" \
            cargo test --no-default-features --test no_std

        # Native & AVX2 builds
        run_step "native-release" plain \
            env CARGO_TARGET_DIR="$TARGETS/native" RUSTFLAGS="-C target-cpu=native" \
            cargo test --release
        if [ "$QUICK" = 0 ]; then
            run_step "avx2-release" plain \
                env CARGO_TARGET_DIR="$TARGETS/avx2" RUSTFLAGS="-C target-feature=+avx2" \
                cargo test --release
            run_step "clippy-avx512" plain \
                env CARGO_TARGET_DIR="$TARGETS/avx512" RUSTFLAGS="-C target-feature=+avx512f,+avx512dq" \
                cargo clippy --features files,wgpu --all-targets -- -D warnings
        fi
    fi

    if [ "$RUN_GPU" = 1 ]; then
        run_step "gpu-device-release" nvidia-device \
            env CARGO_TARGET_DIR="$TARGETS/wgpu" RUSTFLAGS="" \
            cargo test --release --features wgpu device -- --nocapture
        if [ "$QUICK" = 0 ]; then
            run_step "gpu-device-debug" nvidia-device \
                env CARGO_TARGET_DIR="$TARGETS/wgpu" RUSTFLAGS="" \
                cargo test --features wgpu device -- --nocapture
        fi
    fi

    echo >>"$SUMMARY"
fi

# --- Part 3: CPU AVX-512 vs AVX2 Benchmarks ---
if [ "$RUN_BENCH" = 1 ] && [ "$RUN_CPU" = 1 ]; then
    log "=== Part 3: CPU AVX-512 vs AVX2 Benchmarks ==="
    EXE_AVX2=$(build_lib_test_exe "bench-avx2" "-C target-feature=+avx2" "") || FAILED=1
    EXE_AVX512=$(build_lib_test_exe "bench-avx512" "-C target-feature=+avx512f,+avx512dq" "") || FAILED=1
    EXE_NATIVE=$(build_lib_test_exe "bench-native" "-C target-cpu=native" "") || FAILED=1

    # 3A. Interleaved paired comparison via scripts/ab.py (beats cloud jitter)
    if [ -n "${EXE_AVX2:-}" ] && [ -n "${EXE_AVX512:-}" ]; then
        log "running scripts/ab.py avx2 vs avx512 (@one, pairs=$AB_PAIRS)"
        python3 "$ROOT/scripts/ab.py" "$EXE_AVX2" "$EXE_AVX512" @one --pairs "$AB_PAIRS" \
            >"$LOGS/ab-avx2-vs-avx512-one.txt" 2>&1 || { log "warning: ab.py @one exited non-zero"; FAILED=1; }

        if [ "$QUICK" = 0 ]; then
            log "running scripts/ab.py avx2 vs avx512 (@pool, pairs=$AB_PAIRS)"
            python3 "$ROOT/scripts/ab.py" "$EXE_AVX2" "$EXE_AVX512" @pool --pairs "$AB_PAIRS" \
                >"$LOGS/ab-avx2-vs-avx512-pool.txt" 2>&1 || { log "warning: ab.py @pool exited non-zero"; FAILED=1; }

            if [ -n "${EXE_NATIVE:-}" ]; then
                log "running scripts/ab.py avx2 vs native (@one, pairs=$AB_PAIRS)"
                python3 "$ROOT/scripts/ab.py" "$EXE_AVX2" "$EXE_NATIVE" @one --pairs "$AB_PAIRS" \
                    >"$LOGS/ab-avx2-vs-native-one.txt" 2>&1 || { log "warning: ab.py native @one exited non-zero"; FAILED=1; }
            fi
        fi
    fi

    # 3B. Structured profile_one CSV across scalar / avx2 / avx512 / native
    echo "kind,size,threads,build,ns" >"$CPU_CSV"
    if [ "$QUICK" = 1 ]; then
        CPU_MATRIX=(
            "forward:65536:1"
            "forward:1048576:1"
            "convolution:65536:1"
            "convolution:1048576:1"
            "pool_product:65536:1"
            "pool_product:1048576:1"
            "forward64:65536:1"
            "forward64:1048576:1"
            "convolution64:65536:1"
            "convolution64:1048576:1"
            "wide_product:65536:1"
            "wide_product:1048576:1"
            "pool_product_gated:1048576:$VCPUS"
            "wide_product_gated:1048576:$VCPUS"
        )
    else
        CPU_MATRIX=(
            "forward:16384:1"
            "forward:65536:1"
            "forward:262144:1"
            "forward:1048576:1"
            "backward:1048576:1"
            "convolution:65536:1"
            "convolution:983040:1"
            "convolution:1048576:1"
            "pool_product:16384:1"
            "pool_product:65536:1"
            "pool_product:262144:1"
            "pool_product:1048576:1"
            "pool_carried:1048576:1"
            "crt5:65536:1"
            "forward64:16384:1"
            "forward64:65536:1"
            "forward64:262144:1"
            "forward64:1048576:1"
            "backward64:1048576:1"
            "convolution64:65536:1"
            "convolution64:983040:1"
            "convolution64:1048576:1"
            "wide_product:65536:1"
            "wide_product:262144:1"
            "wide_product:1048576:1"
            "wide_carried:1048576:1"
            "crt64:65536:1"
            "pool_product_gated:262144:$VCPUS"
            "pool_product_gated:1048576:$VCPUS"
            "wide_product_gated:262144:$VCPUS"
            "wide_product_gated:1048576:$VCPUS"
        )
    fi

    log "collecting structured CPU profile_one matrix -> $CPU_CSV"
    for row in "${CPU_MATRIX[@]}"; do
        IFS=: read -r kind sz th <<EOF
$row
EOF
        extra=""
        if [ "$th" -gt 1 ]; then
            extra="RAYON_NUM_THREADS=$th NTT_GATES=preset"
        fi
        # Scalar baseline (1 lane via NTT_LANES_CAP=1 on the avx2 test binary)
        if [ -n "${EXE_AVX2:-}" ]; then
            if val=$(run_profile_one "$EXE_AVX2" "$kind" "$sz" "NTT_LANES_CAP=1 $extra"); then
                echo "$kind,$sz,$th,scalar,$val" >>"$CPU_CSV"
            fi
            if val=$(run_profile_one "$EXE_AVX2" "$kind" "$sz" "$extra"); then
                echo "$kind,$sz,$th,avx2,$val" >>"$CPU_CSV"
            fi
        fi
        if [ -n "${EXE_AVX512:-}" ]; then
            if val=$(run_profile_one "$EXE_AVX512" "$kind" "$sz" "$extra"); then
                echo "$kind,$sz,$th,avx512,$val" >>"$CPU_CSV"
            fi
        fi
        if [ -n "${EXE_NATIVE:-}" ]; then
            if val=$(run_profile_one "$EXE_NATIVE" "$kind" "$sz" "$extra"); then
                echo "$kind,$sz,$th,native,$val" >>"$CPU_CSV"
            fi
        fi
    done

    # 3C. Criterion `bench --bench ntt` saved baselines (avx2, avx512, native)
    if [ "$RUN_CRITERION" = 1 ]; then
        mkdir -p "$CRIT_HOME"
        CRIT_FILTER=""
        CRIT_OPTS=(--bench --noplot)
        if [ "$QUICK" = 1 ]; then
            CRIT_FILTER='^(product|forward transform)'
            CRIT_OPTS+=(--warm-up-time 1 --measurement-time 1 --sample-size 10)
        fi
        for spec in "avx2:-C target-feature=+avx2" "avx512:-C target-feature=+avx512f,+avx512dq" "native:-C target-cpu=native"; do
            bname=${spec%%:*}
            bflags=${spec#*:}
            bdir="$TARGETS/crit-$bname"
            bjson="$LOGS/build-crit-$bname.json"
            log "building Criterion bench ntt [$bname]"
            if ! (cd "$ROOT" && CARGO_TARGET_DIR="$bdir" RUSTFLAGS="$bflags" \
                cargo bench --bench ntt --no-run --message-format=json >"$bjson" 2>"$LOGS/build-crit-$bname.stderr"); then
                log "warning: Criterion build failed for $bname (see $LOGS/build-crit-$bname.stderr)"
                FAILED=1
                continue
            fi
            bexe=$(python3 - "$bjson" <<'PY'
import json, sys
exe = ""
with open(sys.argv[1]) as f:
    for line in f:
        try:
            msg = json.loads(line)
        except Exception:
            continue
        if msg.get("reason") == "compiler-artifact" and msg.get("target", {}).get("name") == "ntt" and msg.get("executable"):
            exe = msg["executable"]
if not exe:
    sys.exit("could not locate ntt bench executable")
print(exe)
PY
            )
            log "running Criterion bench ntt [$bname] -> baseline '$bname'"
            set +e
            if [ -n "$CRIT_FILTER" ]; then
                (cd "$ROOT" && CRITERION_HOME="$CRIT_HOME" "$bexe" "$CRIT_FILTER" "${CRIT_OPTS[@]}" --save-baseline "$bname") \
                    2>&1 | tee "$LOGS/crit-$bname.log" | grep -E 'time:|^[a-zA-Z0-9 _-]+/' >&2
            else
                (cd "$ROOT" && CRITERION_HOME="$CRIT_HOME" "$bexe" "${CRIT_OPTS[@]}" --save-baseline "$bname") \
                    2>&1 | tee "$LOGS/crit-$bname.log" | grep -E 'time:|^[a-zA-Z0-9 _-]+/' >&2
            fi
            rc=${PIPESTATUS[0]}
            set -e
            if [ "$rc" -ne 0 ]; then
                log "warning: Criterion bench [$bname] exited $rc"
                FAILED=1
            fi
        done
    fi

    # 3D. Optional AVX-512 cost table run
    if [ "$RUN_COSTS" = 1 ] && [ -n "${EXE_AVX512:-}" ]; then
        log "running profile_costs on AVX-512 (NTT_ROUNDS=30) -> $LOGS/costs-avx512.txt"
        NTT_ROUNDS=30 "$EXE_AVX512" profile::profile_costs --exact --ignored --nocapture \
            >"$LOGS/costs-avx512.txt" 2>&1 || FAILED=1
    fi
fi

# --- Part 4: NVIDIA GPU Benchmarks & Utilization Telemetry ---
if [ "$RUN_BENCH" = 1 ] && [ "$RUN_GPU" = 1 ]; then
    log "=== Part 4: NVIDIA GPU Benchmarks & Utilization Telemetry ==="
    EXE_GPU=$(build_lib_test_exe "bench-wgpu" "-C target-cpu=native" "wgpu") || {
        # Fallback to generic host flags if --allow-no-avx512 / unusual host
        EXE_GPU=$(build_lib_test_exe "bench-wgpu-generic" "" "wgpu") || FAILED=1
    }

    echo "category,kind,size,variant,ns" >"$GPU_CSV"
    echo "phase,start_epoch,end_epoch" >"$GPU_PHASES_CSV"

    if [ -n "${EXE_GPU:-}" ]; then
        if [ "$QUICK" = 1 ]; then
            GPU_WORKLOADS=(
                "cold:cold_device_product:262144:default:"
                "product32:device_product:65536:default:"
                "product32:device_product:262144:default:"
                "product32:device_product:1048576:default:"
                "product64:device_product64:262144:default:"
                "product64:device_product64:1048576:default:"
                "carried32:device_carried:262144:default:"
                "carried32:device_carried:1048576:default:"
                "carried64:device_carried64:1048576:default:"
                "unbalanced:device_unbalanced:1048576:m=65536:NTT_M=65536"
                "spectrum32:device_spectrum_batch:65536:default:"
                "spectrum32:device_spectrum_batch:1048576:default:"
                "spectrum32:device_spectrum_batch_fused:1048576:default:"
                "spectrum64:device_spectrum_batch64:1048576:default:"
                "knob32:device_product:1048576:int64=0:NTT_TUNE=device_int64=0"
                "knob32:device_product:1048576:int64=1:NTT_TUNE=device_int64=1"
                "knob64:device_product64:1048576:native64=0:NTT_TUNE=device_native64=0"
                "knob64:device_product64:1048576:native64=1:NTT_TUNE=device_native64=1"
            )
            CPU_COMPARE=(
                "product32:pool_product:65536:cpu-1t:"
                "product32:pool_product:262144:cpu-1t:"
                "product32:pool_product:1048576:cpu-1t:"
                "product32:pool_product_gated:65536:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product32:pool_product_gated:262144:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product32:pool_product_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product:262144:cpu-1t:"
                "product64:wide_product:1048576:cpu-1t:"
                "product64:wide_product_gated:262144:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried32:pool_carried:262144:cpu-1t:"
                "carried32:pool_carried:1048576:cpu-1t:"
                "carried32:pool_carried_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried64:wide_carried:1048576:cpu-1t:"
                "carried64:wide_carried_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "spectrum32:spectrum_batch:65536:cpu-1t:"
                "spectrum32:spectrum_batch:1048576:cpu-1t:"
                "spectrum32:spectrum_batch:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
                "spectrum64:spectrum_batch64:1048576:cpu-1t:"
                "spectrum64:spectrum_batch64:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
            )
        else
            GPU_WORKLOADS=(
                "cold:cold_device_product:65536:default:"
                "cold:cold_device_product:262144:default:"
                "cold:cold_device_product:1048576:default:"
                "product32:device_product:16384:default:"
                "product32:device_product:65536:default:"
                "product32:device_product:262144:default:"
                "product32:device_product:1048576:default:"
                "product32:device_product:2097152:default:"
                "product64:device_product64:65536:default:"
                "product64:device_product64:262144:default:"
                "product64:device_product64:1048576:default:"
                "product64:device_product64:2097152:default:"
                "product64:device_product64:4194304:default:"
                "carried32:device_carried:65536:default:"
                "carried32:device_carried:262144:default:"
                "carried32:device_carried:1048576:default:"
                "carried32:device_carried:2097152:default:"
                "carried64:device_carried64:262144:default:"
                "carried64:device_carried64:1048576:default:"
                "carried64:device_carried64:2097152:default:"
                "unbalanced:device_unbalanced:1048576:m=65536:NTT_M=65536"
                "spectrum32:device_spectrum_batch:16384:default:"
                "spectrum32:device_spectrum_batch:65536:default:"
                "spectrum32:device_spectrum_batch:1048576:default:"
                "spectrum32:device_spectrum_batch:4194304:default:"
                "spectrum32:device_spectrum_batch_fused:1048576:default:"
                "spectrum32:device_spectrum_batch_fused:4194304:default:"
                "spectrum64:device_spectrum_batch64:65536:default:"
                "spectrum64:device_spectrum_batch64:1048576:default:"
                "spectrum64:device_spectrum_batch64:4194304:default:"
                "spectrum64:device_spectrum_batch_fused64:1048576:default:"
                "knob32:device_product:1048576:int64=0:NTT_TUNE=device_int64=0"
                "knob32:device_product:1048576:int64=1:NTT_TUNE=device_int64=1"
                "knob64:device_product64:1048576:native64=0:NTT_TUNE=device_native64=0"
                "knob64:device_product64:1048576:native64=1:NTT_TUNE=device_native64=1"
            )
            CPU_COMPARE=(
                "product32:pool_product:16384:cpu-1t:"
                "product32:pool_product:65536:cpu-1t:"
                "product32:pool_product:262144:cpu-1t:"
                "product32:pool_product:1048576:cpu-1t:"
                "product32:pool_product:2097152:cpu-1t:"
                "product32:pool_product_gated:65536:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product32:pool_product_gated:262144:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product32:pool_product_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product32:pool_product_gated:2097152:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product:65536:cpu-1t:"
                "product64:wide_product:262144:cpu-1t:"
                "product64:wide_product:1048576:cpu-1t:"
                "product64:wide_product:2097152:cpu-1t:"
                "product64:wide_product_gated:262144:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product_gated:2097152:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "product64:wide_product_gated:4194304:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried32:pool_carried:262144:cpu-1t:"
                "carried32:pool_carried:1048576:cpu-1t:"
                "carried32:pool_carried:2097152:cpu-1t:"
                "carried32:pool_carried_gated:262144:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried32:pool_carried_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried32:pool_carried_gated:2097152:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried64:wide_carried:1048576:cpu-1t:"
                "carried64:wide_carried:2097152:cpu-1t:"
                "carried64:wide_carried_gated:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "carried64:wide_carried_gated:2097152:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATES=preset"
                "spectrum32:spectrum_batch:65536:cpu-1t:"
                "spectrum32:spectrum_batch:1048576:cpu-1t:"
                "spectrum32:spectrum_batch:4194304:cpu-1t:"
                "spectrum32:spectrum_batch:65536:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
                "spectrum32:spectrum_batch:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
                "spectrum32:spectrum_batch:4194304:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
                "spectrum64:spectrum_batch64:65536:cpu-1t:"
                "spectrum64:spectrum_batch64:1048576:cpu-1t:"
                "spectrum64:spectrum_batch64:4194304:cpu-1t:"
                "spectrum64:spectrum_batch64:1048576:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
                "spectrum64:spectrum_batch64:4194304:cpu-${VCPUS}t:RAYON_NUM_THREADS=$VCPUS NTT_GATED=1 NTT_GATES=preset"
            )
        fi

        # Run GPU workloads with continuous 100ms nvidia-smi telemetry
        start_gpu_sampler "$GPU_UTIL_CSV"
        for row in "${GPU_WORKLOADS[@]}"; do
            IFS=: read -r cat kind sz var extra <<EOF
$row
EOF
            phase="${kind}@${sz}${var:+($var)}"
            log "GPU bench [$phase]"
            t0=$(python3 -c 'import time; print(f"{time.time():.3f}")')
            if val=$(run_profile_one "$EXE_GPU" "$kind" "$sz" "$extra"); then
                echo "$cat,$kind,$sz,$var,$val" >>"$GPU_CSV"
            else
                FAILED=1
            fi
            t1=$(python3 -c 'import time; print(f"{time.time():.3f}")')
            echo "$phase,$t0,$t1" >>"$GPU_PHASES_CSV"
        done
        stop_gpu_sampler

        # Run matching CPU baselines on the same VM for crossover comparison
        log "collecting matching CPU baselines for GPU-vs-CPU crossover"
        for row in "${CPU_COMPARE[@]}"; do
            IFS=: read -r cat kind sz var extra <<EOF
$row
EOF
            if val=$(run_profile_one "$EXE_GPU" "$kind" "$sz" "$extra"); then
                echo "$cat,$kind,$sz,$var,$val" >>"$GPU_CSV"
            fi
        done
    fi

    # Optional: examples/tune --only device with its own utilization trace
    if [ "$TUNE_DEVICE" = 1 ]; then
        log "running examples/tune --only device --threads 1,$VCPUS (with GPU utilization capture)"
        start_gpu_sampler "$GPU_TUNE_UTIL_CSV"
        rc=0
        (cd "$ROOT" && CARGO_TARGET_DIR="$TARGETS/wgpu" \
            cargo run --release --features wgpu --example tune -- --only device --threads "1,$VCPUS") \
            >"$LOGS/tune-device.log" 2>&1 || rc=$?
        stop_gpu_sampler
        if [ "$rc" -ne 0 ]; then
            log "warning: examples/tune --only device exited $rc (see $LOGS/tune-device.log)"
            FAILED=1
        fi
    fi
fi

# --- Part 5: Aggregate all benchmarks & GPU utilization telemetry into summary.md ---
log "generating final report -> $SUMMARY"
PY_RC=0
python3 - "$OUT" "$SUMMARY" "$VCPUS" "$HAS_NSMI" "$ALLOW_NO_GPU" <<'PY' || PY_RC=$?
import csv, datetime, json, math, os, statistics, sys

out_dir, summary_path, vcpus, has_nsmi, allow_no_gpu = sys.argv[1:6]
has_nsmi = has_nsmi == "1"
allow_no_gpu = allow_no_gpu == "1"
logs_dir = os.path.join(out_dir, "logs")
cpu_csv = os.path.join(out_dir, "cpu-benchmarks.csv")
gpu_csv = os.path.join(out_dir, "gpu-benchmarks.csv")
gpu_util_csv = os.path.join(out_dir, "gpu-utilization.csv")
gpu_tune_util_csv = os.path.join(out_dir, "gpu-utilization-tune.csv")
gpu_phases_csv = os.path.join(out_dir, "gpu-phases.csv")
crit_home = os.path.join(out_dir, "criterion")

def fmt_ns(ns):
    if ns >= 1e9:
        return f"{ns/1e9:.3f} s"
    if ns >= 1e6:
        return f"{ns/1e6:.2f} ms"
    if ns >= 1e3:
        return f"{ns/1e3:.2f} us"
    return f"{ns:.1f} ns"

def to_float(s):
    try:
        return float(s.strip())
    except Exception:
        return None

def parse_nsmi_ts(ts_str):
    # nvidia-smi timestamp: "YYYY/MM/DD HH:MM:SS.mmm" (local time)
    s = ts_str.strip()
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            dt = datetime.datetime.strptime(s, fmt)
            return dt.timestamp()
        except Exception:
            pass
    return None

def load_nsmi(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path) as f:
        r = csv.reader(f)
        header = next(r, None)
        if not header:
            return rows
        for row in r:
            if len(row) < 11:
                continue
            ts = parse_nsmi_ts(row[0])
            gpu_u = to_float(row[3])
            mem_u = to_float(row[4])
            mem_used = to_float(row[5])
            mem_tot = to_float(row[6])
            clk_gr = to_float(row[7])
            clk_mem = to_float(row[8])
            pwr = to_float(row[9])
            temp = to_float(row[10])
            pstate = row[11].strip() if len(row) > 11 else ""
            if gpu_u is None:
                continue
            rows.append({
                "ts": ts, "gpu": gpu_u, "mem": mem_u,
                "vram_used": mem_used, "vram_tot": mem_tot,
                "clk_gr": clk_gr, "clk_mem": clk_mem,
                "pwr": pwr, "temp": temp, "pstate": pstate,
            })
    return rows

def summarize_samples(samples):
    if not samples:
        return None
    gpus = [s["gpu"] for s in samples]
    mems = [s["mem"] for s in samples if s["mem"] is not None]
    vrams = [s["vram_used"] for s in samples if s["vram_used"] is not None]
    vtots = [s["vram_tot"] for s in samples if s["vram_tot"] is not None]
    clks = [s["clk_gr"] for s in samples if s["clk_gr"] is not None]
    pwrs = [s["pwr"] for s in samples if s["pwr"] is not None]
    temps = [s["temp"] for s in samples if s["temp"] is not None]
    active_gpus = [g for g in gpus if g > 0]
    sorted_g = sorted(gpus)
    p95 = sorted_g[min(len(sorted_g) - 1, int(0.95 * (len(sorted_g) - 1)))]
    return {
        "n": len(samples),
        "gpu_peak": max(gpus),
        "gpu_p95": p95,
        "gpu_mean": statistics.mean(gpus),
        "gpu_active_mean": statistics.mean(active_gpus) if active_gpus else 0.0,
        "mem_peak": max(mems) if mems else 0.0,
        "mem_mean": statistics.mean(mems) if mems else 0.0,
        "vram_peak": max(vrams) if vrams else 0.0,
        "vram_tot": max(vtots) if vtots else 0.0,
        "clk_peak": max(clks) if clks else 0.0,
        "pwr_peak": max(pwrs) if pwrs else 0.0,
        "temp_peak": max(temps) if temps else 0.0,
    }

zero_gpu_util_failure = False

with open(summary_path, "a") as out:
    # --- Section 2: CPU AVX-512 vs AVX2 ---
    ab_files = [
        ("ab.py: AVX2 vs AVX-512 (`@one`)", "ab-avx2-vs-avx512-one.txt"),
        ("ab.py: AVX2 vs AVX-512 (`@pool`)", "ab-avx2-vs-avx512-pool.txt"),
        ("ab.py: AVX2 vs native (`@one`)", "ab-avx2-vs-native-one.txt"),
    ]
    wrote_cpu_hdr = False
    for title, fname in ab_files:
        p = os.path.join(logs_dir, fname)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            if not wrote_cpu_hdr:
                out.write("## 2. CPU Benchmarks: AVX-512 vs AVX2\n\n")
                wrote_cpu_hdr = True
            out.write(f"### {title}\n\n```\n")
            out.write(open(p).read().strip() + "\n```\n\n")

    if os.path.exists(cpu_csv):
        rows = {}
        order = []
        with open(cpu_csv) as f:
            for rec in csv.DictReader(f):
                key = (rec["kind"], int(rec["size"]), int(rec["threads"]))
                if key not in rows:
                    rows[key] = {}
                    order.append(key)
                rows[key][rec["build"]] = float(rec["ns"])
        if order:
            if not wrote_cpu_hdr:
                out.write("## 2. CPU Benchmarks: AVX-512 vs AVX2\n\n")
                wrote_cpu_hdr = True
            out.write("### Structured `profile_one` Matrix (`cpu-benchmarks.csv`)\n\n")
            out.write("| Kind | Size | Threads | Scalar | AVX2 | AVX-512 | Native | AVX-512 / AVX2 | Native / AVX2 |\n")
            out.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|\n")
            for key in order:
                kind, sz, th = key
                m = rows[key]
                def g(k): return fmt_ns(m[k]) if k in m else "n/a"
                sp512 = f"{m['avx2']/m['avx512']:.3f}x" if "avx2" in m and "avx512" in m and m["avx512"] > 0 else "n/a"
                spnat = f"{m['avx2']/m['native']:.3f}x" if "avx2" in m and "native" in m and m["native"] > 0 else "n/a"
                out.write(f"| `{kind}` | {sz:,} | {th}t | {g('scalar')} | {g('avx2')} | {g('avx512')} | {g('native')} | {sp512} | {spnat} |\n")
            out.write("\n")

    # Criterion summary (if collected)
    if os.path.isdir(crit_home):
        builds = ["avx2", "avx512", "native"]
        cdata = {}
        for root, dirs, files in os.walk(crit_home):
            if "estimates.json" not in files:
                continue
            base = os.path.basename(root)
            if base not in builds:
                continue
            rel = os.path.relpath(os.path.dirname(root), crit_home)
            if rel.startswith("report"):
                continue
            try:
                est = json.load(open(os.path.join(root, "estimates.json")))
                cdata.setdefault(rel, {})[base] = est["median"]["point_estimate"]
            except Exception:
                pass
        if cdata:
            if not wrote_cpu_hdr:
                out.write("## 2. CPU Benchmarks: AVX-512 vs AVX2\n\n")
            out.write("### Criterion Baselines (`criterion/`)\n\n")
            out.write("| Benchmark | AVX2 | AVX-512 | Native | AVX-512 / AVX2 | Native / AVX2 |\n")
            out.write("|---|---:|---:|---:|---:|---:|\n")
            for bid in sorted(cdata.keys()):
                m = cdata[bid]
                def g(k): return fmt_ns(m[k]) if k in m else "n/a"
                sp512 = f"{m['avx2']/m['avx512']:.3f}x" if "avx2" in m and "avx512" in m and m["avx512"] > 0 else "n/a"
                spnat = f"{m['avx2']/m['native']:.3f}x" if "avx2" in m and "native" in m and m["native"] > 0 else "n/a"
                out.write(f"| `{bid}` | {g('avx2')} | {g('avx512')} | {g('native')} | {sp512} | {spnat} |\n")
            out.write("\n")

    # --- Section 3: NVIDIA GPU Utilization & Crossover Benchmarks ---
    wrote_gpu_hdr = False
    util_samples = load_nsmi(gpu_util_csv)
    if util_samples:
        wrote_gpu_hdr = True
        out.write("## 3. NVIDIA GPU Utilization & Benchmarks\n\n")
        ov = summarize_samples(util_samples)
        if ov["gpu_peak"] <= 0.0 and not allow_no_gpu:
            zero_gpu_util_failure = True
            out.write("> **WARNING / CHECK FAILED:** Peak NVIDIA GPU utilization was **0%** across all samples! Verify `wgpu` actually dispatched onto the NVIDIA GPU and not a software fallback.\n\n")
        out.write("### Overall GPU Utilization Telemetry (`gpu-utilization.csv`)\n\n")
        out.write("| Metric | Value |\n|---|---:|\n")
        out.write(f"| Telemetry samples | {ov['n']} |\n")
        out.write(f"| Peak SM / GPU utilization | **{ov['gpu_peak']:.0f}%** (p95: {ov['gpu_p95']:.0f}%) |\n")
        out.write(f"| Mean GPU utilization (all / active >0%) | {ov['gpu_mean']:.1f}% / {ov['gpu_active_mean']:.1f}% |\n")
        out.write(f"| Peak / Mean memory controller utilization | {ov['mem_peak']:.0f}% / {ov['mem_mean']:.1f}% |\n")
        vram_pct = (100.0 * ov['vram_peak'] / ov['vram_tot']) if ov['vram_tot'] > 0 else 0.0
        out.write(f"| Peak VRAM used | {ov['vram_peak']:.0f} MiB / {ov['vram_tot']:.0f} MiB ({vram_pct:.1f}%) |\n")
        out.write(f"| Peak SM clock | {ov['clk_peak']:.0f} MHz |\n")
        out.write(f"| Peak power / temperature | {ov['pwr_peak']:.1f} W / {ov['temp_peak']:.0f} C |\n\n")

        # Per-workload telemetry slice
        if os.path.exists(gpu_phases_csv):
            phases = []
            with open(gpu_phases_csv) as f:
                for rec in csv.DictReader(f):
                    phases.append((rec["phase"], float(rec["start_epoch"]), float(rec["end_epoch"])))
            if phases:
                out.write("### Per-Workload GPU Utilization (`gpu-phases.csv`)\n\n")
                out.write("| Workload | Samples | GPU Peak % | GPU Mean % | Mem Peak % | Peak VRAM (MiB) | Peak Power (W) |\n")
                out.write("|---|---:|---:|---:|---:|---:|---:|\n")
                for pname, t0, t1 in phases:
                    sub = [s for s in util_samples if s["ts"] is not None and (t0 - 0.15) <= s["ts"] <= (t1 + 0.15)]
                    st = summarize_samples(sub)
                    if st:
                        out.write(f"| `{pname}` | {st['n']} | {st['gpu_peak']:.0f}% | {st['gpu_mean']:.1f}% | {st['mem_peak']:.0f}% | {st['vram_peak']:.0f} | {st['pwr_peak']:.1f} |\n")
                    else:
                        out.write(f"| `{pname}` | 0 | n/a | n/a | n/a | n/a | n/a |\n")
                out.write("\n")

    tune_util = load_nsmi(gpu_tune_util_csv)
    if tune_util:
        if not wrote_gpu_hdr:
            wrote_gpu_hdr = True
            out.write("## 3. NVIDIA GPU Utilization & Benchmarks\n\n")
        tv = summarize_samples(tune_util)
        out.write(f"### Tuner GPU Telemetry (`gpu-utilization-tune.csv`)\n\n")
        out.write(f"- Samples: {tv['n']}, Peak GPU util: **{tv['gpu_peak']:.0f}%** (mean {tv['gpu_mean']:.1f}%), Peak Mem util: {tv['mem_peak']:.0f}%, Peak VRAM: {tv['vram_peak']:.0f} MiB, Peak Power: {tv['pwr_peak']:.1f} W\n\n")

    # GPU vs CPU crossover table + shader int64/native64 A/B
    if os.path.exists(gpu_csv):
        by_cat_size = {}  # (cat, size) -> {variant: (kind, ns)}
        raw_rows = []
        with open(gpu_csv) as f:
            for rec in csv.DictReader(f):
                cat = rec["category"]
                kind = rec["kind"]
                sz = int(rec["size"])
                var = rec["variant"] or "default"
                ns = float(rec["ns"])
                raw_rows.append((cat, kind, sz, var, ns))
                key = (cat, sz)
                by_cat_size.setdefault(key, {})[f"{kind}:{var}"] = ns

        if raw_rows:
            if not wrote_gpu_hdr:
                wrote_gpu_hdr = True
                out.write("## 3. NVIDIA GPU Utilization & Benchmarks\n\n")

            out.write("### GPU vs CPU Timings (`gpu-benchmarks.csv`)\n\n")
            out.write(f"| Category | Size | GPU | CPU (1t) | CPU ({vcpus}t) | GPU vs 1t | GPU vs {vcpus}t |\n")
            out.write("|---|---:|---:|---:|---:|---:|---:|\n")
            cpu_nt_tag = f"cpu-{vcpus}t"
            pairs = [
                ("product32", "device_product:default", "pool_product:cpu-1t", f"pool_product_gated:{cpu_nt_tag}"),
                ("product64", "device_product64:default", "wide_product:cpu-1t", f"wide_product_gated:{cpu_nt_tag}"),
                ("carried32", "device_carried:default", "pool_carried:cpu-1t", f"pool_carried_gated:{cpu_nt_tag}"),
                ("carried64", "device_carried64:default", "wide_carried:cpu-1t", f"wide_carried_gated:{cpu_nt_tag}"),
                ("spectrum32", "device_spectrum_batch:default", "spectrum_batch:cpu-1t", f"spectrum_batch:{cpu_nt_tag}"),
                ("spectrum64", "device_spectrum_batch64:default", "spectrum_batch64:cpu-1t", f"spectrum_batch64:{cpu_nt_tag}"),
            ]
            for cat, gk, c1k, cnk in pairs:
                sizes = sorted(sz for (c, sz) in by_cat_size if c == cat and gk in by_cat_size[(c, sz)])
                for sz in sizes:
                    m = by_cat_size[(cat, sz)]
                    gns = m.get(gk)
                    c1 = m.get(c1k)
                    cn = m.get(cnk)
                    sp1 = f"{c1/gns:.2f}x" if gns and c1 else "n/a"
                    spn = f"{cn/gns:.2f}x" if gns and cn else "n/a"
                    out.write(
                        f"| `{cat}` | {sz:,} | {fmt_ns(gns) if gns else 'n/a'} | "
                        f"{fmt_ns(c1) if c1 else 'n/a'} | {fmt_ns(cn) if cn else 'n/a'} | {sp1} | {spn} |\n"
                    )
            out.write("\n")

            # Extra GPU rows: cold, unbalanced, fused spectra, int64/native64 knobs
            extras = [r for r in raw_rows if r[0] in ("cold", "unbalanced", "knob32", "knob64") or "fused" in r[1]]
            if extras:
                out.write("### Additional GPU Benchmarks (Cold, Unbalanced, Fused Spectra, Shader 64-bit Knobs)\n\n")
                out.write("| Category | Kind | Size | Variant | Time |\n")
                out.write("|---|---|---:|---|---:|\n")
                for cat, kind, sz, var, ns in extras:
                    out.write(f"| `{cat}` | `{kind}` | {sz:,} | `{var}` | {fmt_ns(ns)} |\n")
                out.write("\n")

    tune_log = os.path.join(logs_dir, "tune-device.log")
    if os.path.exists(tune_log) and os.path.getsize(tune_log) > 0:
        out.write("### `examples/tune --only device` Result (`logs/tune-device.log`)\n\n```\n")
        lines = open(tune_log).read().splitlines()
        out.write("\n".join(lines[-40:]) + "\n```\n\n")

if zero_gpu_util_failure:
    sys.exit(2)
PY
if [ "$PY_RC" = 2 ]; then
    log "ERROR: Peak NVIDIA GPU utilization was 0% during GPU workloads! Check $SUMMARY and $GPU_UTIL_CSV."
    FAILED=1
elif [ "$PY_RC" != 0 ]; then
    log "ERROR: Report generation failed (exit $PY_RC)"
    FAILED=1
fi

log "done -> $SUMMARY"
if [ "$FAILED" != 0 ]; then
    log "ONE OR MORE CHECKS FAILED — inspect $SUMMARY and $LOGS"
    exit 1
fi
exit 0
