#!/bin/bash
cd "$(dirname "$0")"
for c in "$@"; do ./run.sh runs/$c/fsi; echo "$c done $(date)" >> runs/fsi_progress.txt; done
