import numpy as np
import torch
from esp_ppq.api import espdl_quantize_onnx

ONNX_PATH = "model.onnx"
ESPDL_OUTPUT_PATH = "model.espdl"
TARGET_CHIP = "esp32s3"

# Multi-input shapes: [Debris Tensor, Host Satellite]
INPUT_SHAPES = [[1, 15, 8], [1, 5]]

# Generate 32 dummy calibration pairs (Debris, Host)
calib_samples = [
    [
        torch.from_numpy(np.random.randn(1, 15, 8).astype(np.float32)),
        torch.from_numpy(np.random.randn(1, 5).astype(np.float32)),
    ]
    for _ in range(32)
]

espdl_quantize_onnx(
    onnx_import_file=ONNX_PATH,
    espdl_export_file=ESPDL_OUTPUT_PATH,
    calib_dataloader=calib_samples,
    calib_steps=32,
    input_shape=INPUT_SHAPES,
    target=TARGET_CHIP,
    quant_type="w8a8",
    device="cpu",
)
