#!/bin/sh
# Module entrypoint: create the venv on first start (./setup.sh), then run the module.
cd `dirname $0`
./setup.sh >&2 || exit 1
exec venv/bin/python src/main.py "$@"
