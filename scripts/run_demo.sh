#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python -m vtetree --data demo/examples --output runs/demo "$@"
