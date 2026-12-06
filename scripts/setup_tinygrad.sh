#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/patches/TINYGRAD_BASE"
TARGET="${1:-$ROOT/qwen4-tg/tinygrad}"

if [ ! -d "$TARGET/.git" ]; then
  git clone "$TINYGRAD_REMOTE" "$TARGET"
fi
git -C "$TARGET" fetch origin "$TINYGRAD_COMMIT"
git -C "$TARGET" checkout --detach "$TINYGRAD_COMMIT"
git -C "$TARGET" apply --check "$ROOT/patches/tinygrad.patch"
git -C "$TARGET" apply "$ROOT/patches/tinygrad.patch"
echo "[neon] tinygrad ready at $TARGET ($TINYGRAD_COMMIT + patches/tinygrad.patch)"
