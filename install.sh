#!/usr/bin/env bash
# User-local ScholarDevClaw preview. Keep all work inside main for piped installs.
set -euo pipefail

main() {
    local version=2.1.0a2
    local digest=161d4e4b2e2d8213dafd1955abd3c5969ea43f1475342868f6e53b0f83a09718
    local wheel="scholardevclaw-$version-py3-none-any.whl"
    local url="https://github.com/Ronak-IIITD/ScholarDevClaw/releases/download/preview-v$version"
    local base="${HOME:?}/.local/share/scholardevclaw" bin="$HOME/.local/bin"
    local python="" candidate cmd
    if (( $# )); then
        echo "Usage: bash install.sh (no options)" >&2
        exit 1
    fi
    for candidate in python3.12 python3.11 python3.10 python3; do
        if "$candidate" -I -c 'import sys, venv, ensurepip; sys.exit(not (3,10) <= sys.version_info[:2] <= (3,12))' 2>/dev/null; then
            python=$candidate
            break
        fi
    done
    if [[ -z "$python" ]]; then
        echo "Install Python 3.10–3.12 with venv and ensurepip (python3-venv on Ubuntu)." >&2
        exit 1
    fi
    for cmd in scholardevclaw nanogpt-opt; do
        if [[ -e "$bin/$cmd" || -L "$bin/$cmd" ]]; then
            if [[ ! -L "$bin/$cmd" || $(readlink "$bin/$cmd") != "$base/current/bin/$cmd" ]]; then
                echo "Refusing to overwrite $bin/$cmd. Move it aside and retry." >&2
                exit 1
            fi
        fi
    done
    if [[ -e "$base/current" && ! -L "$base/current" ]]; then
        echo "Refusing to replace $base/current" >&2
        exit 1
    fi
    umask 077
    unset PYTHONHOME PYTHONPATH PIP_TARGET PIP_PREFIX PIP_USER
    mkdir -p "$bin" "$base"
    work=$(mktemp -d "$base/install.XXXXXXXX")
    trap 'rm -rf -- "$work"' EXIT
    cd "$work"
    echo "Installing ScholarDevClaw $version with $python..."
    target="$base/$version"
    if [[ ! -f "$target/.installed" ]]; then
        curl -fsSL --proto '=https' --retry 2 --max-time 120 --output "$work/$wheel" "$url/$wheel"
        "$python" -I -c '
import hashlib, pathlib, sys
if hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest() != sys.argv[2]:
    sys.exit("Wheel checksum mismatch. Installation stopped.")
' "$work/$wheel" "$digest"
        mkdir "$target" || { echo "Check incomplete installation at $target" >&2; exit 1; }
        trap 'rm -rf -- "$work" "$target"' EXIT
        "$python" -I -m venv "$target"
        "$target/bin/python" -I -m pip install --disable-pip-version-check --no-input -q "$work/$wheel"
        "$target/bin/python" -I -m pip check
        "$target/bin/scholardevclaw" agent help >/dev/null
        touch "$target/.installed"
        trap 'rm -rf -- "$work"' EXIT
    fi
    for cmd in scholardevclaw nanogpt-opt; do
        [[ $("$target/bin/$cmd" --version) == "$cmd $version" ]] || exit 1
    done
    ln -s "$target" "$work/current"
    "$python" -I -c 'import os, sys; os.replace(*sys.argv[1:])' "$work/current" "$base/current"
    for cmd in scholardevclaw nanogpt-opt; do
        if [[ ! -L "$bin/$cmd" ]]; then
            ln -s "$base/current/bin/$cmd" "$bin/$cmd"
        fi
    done
    echo "Installed ScholarDevClaw $version in $target"
    if [[ $(command -v scholardevclaw || :) != "$bin/scholardevclaw" || $(command -v nanogpt-opt || :) != "$bin/nanogpt-opt" ]]; then
        echo 'Run: export PATH="$HOME/.local/bin:$PATH"'
    fi
    echo 'Start in a trusted project: scholardevclaw agent --repo .'
    echo 'Preview a repository: nanogpt-opt sdpa .'
}

main "$@"
