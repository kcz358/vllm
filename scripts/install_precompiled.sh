#!/usr/bin/env bash
#
# install_precompiled.sh
# ---------------------------------------------------------------------------
# 用官方预编译 wheel 安装当前 vLLM（editable），跳过 CUDA/C++ 本地编译。
#
# 背景 / 为什么需要这个脚本：
#   `VLLM_USE_PRECOMPILED=1` 会按【当前 commit hash】去
#     https://wheels.vllm.ai/<commit>/<variant>/vllm/metadata.json
#   查找官方 nightly / release wheel。
#
#   有两个常见坑：
#   1) 自动探测 CUDA 变体时，会把 nvidia-smi 报的 "12.8" 映射成 `cu128`，
#      但官方只发布了 cu129 / cu130，所以自动探测会 404。
#      => 必须显式指定 VLLM_PRECOMPILED_WHEEL_VARIANT=cu129。
#   2) 若当前 commit 恰好不是 nightly 构建过的那个，就会 404。
#      本脚本会在安装前主动探测，命中则继续，否则给出明确提示。
#
# 用法：
#   bash scripts/install_precompiled.sh                # 自动探测 variant
#   VLLM_PRECOMPILED_WHEEL_VARIANT=cu129 \
#       bash scripts/install_precompiled.sh            # 手动指定 variant
#   或直接： scripts/install_precompiled.sh cu130
#
# 注意：预编译 wheel 内的 C++/CUDA 内核是【该 commit】的。
#   若你本地改过 *.cu / *.cpp / *.h / CMake 等，这些改动不会生效。
#   纯 Python 改动不受影响。
# ---------------------------------------------------------------------------
set -euo pipefail

# ----------------------------- 定位仓库根 -----------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

info()  { printf '\033[1;34m[info]\033[0m  %s\n' "$*"; }
warn()  { printf '\033[1;33m[warn]\033[0m  %s\n' "$*"; }
error() { printf '\033[1;31m[error]\033[0m %s\n' "$*" >&2; }

# ----------------------------- 前置检查 -----------------------------
if [[ ! -f setup.py ]]; then
  error "在 ${REPO_ROOT} 找不到 setup.py，请确认这是 vLLM 仓库根目录。"
  exit 1
fi

# uv：优先用 PATH 里的 uv
if ! command -v uv >/dev/null 2>&1; then
  error "找不到 uv。请先安装：curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

# venv：优先使用仓库内的 .venv
if [[ -d "${REPO_ROOT}/.venv" ]]; then
  VENV_DIR="${REPO_ROOT}/.venv"
elif [[ -n "${VIRTUAL_ENV:-}" ]]; then
  VENV_DIR="${VIRTUAL_ENV}"
else
  warn "未检测到 .venv 或已激活的虚拟环境，将安装到 uv 默认环境。"
  VENV_DIR=""
fi
if [[ -n "${VENV_DIR}" ]]; then
  info "使用虚拟环境: ${VENV_DIR}"
  export VIRTUAL_ENV="${VENV_DIR}"
  export PATH="${VENV_DIR}/bin:${PATH}"
fi

# git / commit
if ! command -v git >/dev/null 2>&1 || ! git rev-parse --git-dir >/dev/null 2>&1; then
  error "当前目录不是 git 仓库或未安装 git，无法获取 commit hash。"
  exit 1
fi
COMMIT="$(git rev-parse HEAD)"
info "当前 commit: ${COMMIT}"
info "当前分支:   $(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo '(detached)')"

# --------------------- 决定 CUDA variant ---------------------
# 可用命令行第一个参数覆盖，其次环境变量，最后自动探测（12.8 -> cu129 修正）。
detect_variant() {
  local cuda_ver=""
  # 1) 从已安装 torch 读
  if python -c "import torch" >/dev/null 2>&1; then
    cuda_ver="$(python - <<'PY'
import torch
print(torch.version.cuda or "")
PY
)"
  fi
  # 2) 从 nvidia-smi 读
  if [[ -z "${cuda_ver}" ]] && command -v nvidia-smi >/dev/null 2>&1; then
    cuda_ver="$(nvidia-smi | sed -nE 's/.*CUDA Version: *([0-9]+\.[0-9]+).*/\1/p' | head -1)"
  fi
  # 3) 默认
  cuda_ver="${cuda_ver:-12.9}"
  # 官方只发布 cu129 / cu130；把其它 12.x 归一到 cu129
  local major="${cuda_ver%%.*}"
  case "${major}" in
    12) echo "cu129" ;;
    13) echo "cu130" ;;
    *)  echo "cu129" ;;
  esac
}

VARIANT="${1:-${VLLM_PRECOMPILED_WHEEL_VARIANT:-$(detect_variant)}}"
info "使用 wheel variant: ${VARIANT}"

# --------------------- 探测该 commit 是否有 wheel ---------------------
META_URL="https://wheels.vllm.ai/${COMMIT}/${VARIANT}/vllm/metadata.json"
info "探测预编译 wheel: ${META_URL}"

if ! command -v curl >/dev/null 2>&1; then
  warn "未找到 curl，跳过预检，直接尝试安装。"
else
  HTTP_CODE="$(curl -s -o /dev/null -w '%{http_code}' -m 30 "${META_URL}" || echo 000)"
  if [[ "${HTTP_CODE}" != "200" ]]; then
    warn "该 commit (${COMMIT}) 的 ${VARIANT} 预编译 wheel 未找到 (HTTP ${HTTP_CODE})。"
    warn "可能原因："
    warn "  - 你所在分支/commit 不是官方 nightly 构建过的 commit"
    warn "  - variant 不匹配（官方仅提供 cu129 / cu130）"
    warn "解决办法（任选其一）："
    warn "  a) 指定一个确实有 wheel 的 commit（需为当前 HEAD 的祖先，避免内核不匹配）："
    warn "       VLLM_PRECOMPILED_WHEEL_COMMIT=<short42sha> bash $0 ${VARIANT}"
    warn "  b) 直接用官方 nightly wheel（不含你本地改动）："
    warn "       uv pip install vllm --torch-backend=auto --extra-index-url https://wheels.vllm.ai/nightly"
    warn "  c) 不设 VLLM_USE_PRECOMPILED，改为本地编译。"
    warn "仍要继续尝试安装（可能失败）... (5s 后继续，Ctrl-C 取消)"
    sleep 5
  else
    info "命中预编译 wheel metadata ✅"
    RESOLVED_COMMIT="${COMMIT}"
  fi
fi

# --------------------- 环境变量 & 安装 ---------------------
export VLLM_USE_PRECOMPILED=1
export VLLM_PRECOMPILED_WHEEL_VARIANT="${VARIANT}"

# 【重要】setup.py 在特性分支上默认不使用当前 HEAD 的 commit，而是用
#   git merge-base(upstream/main, 当前分支) 作为 commit 去查 wheel，
#   那个 base commit 通常没有 wheel，于是必然 404。
# 因此这里显式把 commit 固定为"当前 HEAD"（已探测到有 wheel）。
if [[ -n "${VLLM_PRECOMPILED_WHEEL_COMMIT:-}" ]]; then
  info "使用外部指定的 VLLM_PRECOMPILED_WHEEL_COMMIT=${VLLM_PRECOMPILED_WHEEL_COMMIT}"
elif [[ -n "${RESOLVED_COMMIT:-}" ]]; then
  export VLLM_PRECOMPILED_WHEEL_COMMIT="${RESOLVED_COMMIT}"
  info "已固定 VLLM_PRECOMPILED_WHEEL_COMMIT=${VLLM_PRECOMPILED_WHEEL_COMMIT} (当前 HEAD)"
else
  warn "未能确认当前 HEAD 有对应 wheel，将不设置 WHEEL_COMMIT，交给 setup.py 自动推断（可能 404）。"
fi

info "开始安装（editable，使用预编译 wheel，跳过 CUDA 编译）..."
set -x
uv pip install --editable . --torch-backend=auto
set +x

info "完成。"
info "提示：可用下面命令验证扩展是否来自预编译 wheel（应无本地 *.so 编译产物时间戳更新）："
info "  python -c 'import vllm; print(vllm.__version__)'"
