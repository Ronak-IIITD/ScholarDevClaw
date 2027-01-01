#!/usr/bin/env bash
# Compatibility entry point for local checkouts.
exec bash "$(dirname "$0")/../landing/install.sh" "$@"
