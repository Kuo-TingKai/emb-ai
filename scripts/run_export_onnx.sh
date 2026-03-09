#!/usr/bin/env bash
# Export ResNet to ONNX under models/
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
python python/export_onnx.py
echo "Done. Model: models/resnet18.onnx"
echo "Simulate with TensorRT: trtexec --onnx=models/resnet18.onnx --fp16 --avgRuns=100"
