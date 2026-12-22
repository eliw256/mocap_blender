"""GFLOPs per frame for the S2 bake-off: the student (torch FlopCounterMode, one 378 px crop) and RTMW (counted from the
ONNX graph: Conv, MatMul, Gemm; 2 FLOPs per multiply-add).

  .venv-trt/bin/python tools/count_flops.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def onnx_gflops(path, input_shape):
    import onnx
    from onnx import shape_inference
    m = onnx.load(path)
    m.graph.input[0].type.tensor_type.shape.dim[0].dim_value = input_shape[0]
    m = shape_inference.infer_shapes(m)
    shapes = {}
    for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output):
        shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
    for init in m.graph.initializer:
        shapes[init.name] = list(init.dims)
    total = 0
    for node in m.graph.node:
        if node.op_type == "Conv":
            w = shapes.get(node.input[1])
            y = shapes.get(node.output[0])
            if w and y and all(y):
                g = next((a.i for a in node.attribute if a.name == "group"), 1)
                cout, cin_g, kh, kw = w
                total += 2 * y[0] * cout * y[2] * y[3] * cin_g * kh * kw
        elif node.op_type in ("MatMul", "Gemm"):
            a, b = shapes.get(node.input[0]), shapes.get(node.input[1])
            y = shapes.get(node.output[0])
            if a and b and y and all(y) and all(a):
                k = a[-1]
                total += 2 * int(np.prod(y)) * k
    return total / 1e9


def student_gflops():
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from mocap.distill.smoke import Student
    m = Student("dinov2_vitb14").eval()
    x = torch.randn(1, 3, 378, 378)
    with FlopCounterMode(display=False) as fc:
        m(x)
    return fc.get_total_flops() / 1e9


if __name__ == "__main__":
    from mocap.distill.rtmw_trt import paths
    out = {"student_vitb14_378": round(student_gflops(), 1)}
    for k in ("l", "x"):
        src, _, _, (w, h) = paths(k)
        out[f"rtmw_{k}_{w}x{h}"] = round(onnx_gflops(src, (1, 3, h, w)), 2)
    print(out)
