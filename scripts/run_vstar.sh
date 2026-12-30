#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
python -m vtetree --vstar --data data/vstar/processed --output runs/vstar "$@"
