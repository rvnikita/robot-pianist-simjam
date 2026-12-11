#!/bin/sh
# Package the module for the registry: sources + assets; run.sh makes the venv on first start.
cd `dirname $0`
mkdir -p dist
tar -czf dist/archive.tar.gz meta.json run.sh setup.sh requirements.txt src/main.py src/models/*.py src/pianist/*.py assets
