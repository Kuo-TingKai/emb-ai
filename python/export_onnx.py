"""
2. Model Optimization & Accelerator - ONNX Export
Export PyTorch model to ONNX for TensorRT / OpenVINO / embedded runtimes.
"""
import torch
import torchvision.models as models
import sys
import os

# Same preprocessing constants as inference (for dummy input shape)
INPUT_SIZE = 224
BATCH_SIZE = 1
CHANNELS = 3


def export_resnet_onnx(
    model_name: str = "resnet18",
    output_path: str = "model.onnx",
    opset_version: int = 17,
    dynamic_axes: bool = False,
):
    """
    Export ResNet to ONNX. Use same input shape as embedded (1, 3, 224, 224).
    """
    model = getattr(models, model_name)(pretrained=True)
    model.eval()

    dummy_input = torch.randn(BATCH_SIZE, CHANNELS, INPUT_SIZE, INPUT_SIZE)
    if dynamic_axes:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={
                "input": {0: "batch"},
                "output": {0: "batch"},
            },
        )
    else:
        torch.onnx.export(
            model,
            dummy_input,
            output_path,
            export_params=True,
            opset_version=opset_version,
            input_names=["input"],
            output_names=["output"],
        )
    print(f"Exported {model_name} to {output_path} (opset {opset_version})")


def main():
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
    os.makedirs(output_dir, exist_ok=True)
    out_path = os.path.join(output_dir, "resnet18.onnx")

    model_name = sys.argv[1] if len(sys.argv) > 1 else "resnet18"
    export_resnet_onnx(model_name=model_name, output_path=out_path)
    print("Next: use TensorRT trtexec for simulation: trtexec --onnx=models/resnet18.onnx --fp16 --avgRuns=100")


if __name__ == "__main__":
    main()
