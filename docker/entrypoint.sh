#!/bin/bash
set -e

# If the command passed to the container starts with - or --, assume we must run the python runner with those arguments
if [[ "${1#-}" != "$1" ]]; then
    set -- python src/runner/mujoco_runner.py "$@"
fi

exec "$@"
