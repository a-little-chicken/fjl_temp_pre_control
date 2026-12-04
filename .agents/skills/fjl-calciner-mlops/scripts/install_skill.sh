#!/usr/bin/env bash
# 跨 Harness 通用 Skill 一键安装/链接脚本
# 支持: Antigravity (~/.gemini/config/skills), Claude Code (~/.claude/skills),
#       Codex / OpenCode / Agent Skills 标准 (~/.agents/skills), Cursor (~/.cursor/skills)
#
# 用法:
#   bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --all
#   bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --claude --codex --gemini
#   bash .agents/skills/fjl-calciner-mlops/scripts/install_skill.sh --uninstall

set -euo pipefail

SKILL_NAME="fjl-calciner-mlops"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_SRC="$(cd "$SCRIPT_DIR/.." && pwd)"

TARGETS=()
UNINSTALL=0

usage() {
  cat <<EOF
用法: $0 [--all | --claude | --codex | --gemini | --cursor | --uninstall]

选项:
  --all        同时安装软链接至所有主流 Harness 的全局 skills 目录
  --claude     安装至 Claude Code (~/.claude/skills/$SKILL_NAME)
  --codex      安装至 Open Agent Skills / Codex / OpenCode (~/.agents/skills/$SKILL_NAME)
  --gemini     安装至 Antigravity / Gemini CLI (~/.gemini/config/skills/$SKILL_NAME)
  --cursor     安装至 Cursor (~/.cursor/skills/$SKILL_NAME)
  --uninstall  移除上述全部目录中指向本 Skill 的软链接
EOF
}

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --all)
      TARGETS=("$HOME/.claude/skills" "$HOME/.agents/skills" "$HOME/.gemini/config/skills" "$HOME/.cursor/skills")
      ;;
    --claude)
      TARGETS+=("$HOME/.claude/skills")
      ;;
    --codex)
      TARGETS+=("$HOME/.agents/skills")
      ;;
    --gemini)
      TARGETS+=("$HOME/.gemini/config/skills")
      ;;
    --cursor)
      TARGETS+=("$HOME/.cursor/skills")
      ;;
    --uninstall)
      UNINSTALL=1
      TARGETS=("$HOME/.claude/skills" "$HOME/.agents/skills" "$HOME/.gemini/config/skills" "$HOME/.cursor/skills")
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "未知参数: $1" >&2
      usage
      exit 1
      ;;
  esac
  shift
done

for base in "${TARGETS[@]}"; do
  dest="$base/$SKILL_NAME"
  if [[ "$UNINSTALL" -eq 1 ]]; then
    if [[ -L "$dest" ]]; then
      rm -f "$dest"
      echo "[UNINSTALLED] 已移除软链接: $dest"
    fi
  else
    mkdir -p "$base"
    if [[ -e "$dest" && ! -L "$dest" ]]; then
      echo "[SKIP] $dest 已存在且非软链接，请手动确认后重试" >&2
      continue
    fi
    ln -sfn "$SKILL_SRC" "$dest"
    echo "[INSTALLED] $dest -> $SKILL_SRC"
  fi
done
