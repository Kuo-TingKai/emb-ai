#!/usr/bin/env bash
# Run Python ResNet inference. Pass an image path.
set -e
cd "$(dirname "$0")/.."
if [ ! -d "venv" ] && [ ! -d ".venv" ]; then
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
elif [ -d "venv" ]; then
    source venv/bin/activate
else
    source .venv/bin/activate
fi
if [ -z "$1" ]; then
    echo "Usage: $0 <image_path>"
    echo "Example: $0 test.jpg"
    exit 1
fi
python python/inference_resnet.py "$1"
