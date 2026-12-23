"""Export the 3 bundled Google MediaPipe TFLite models to verified standard ONNX for the native OBS plugin.

Usage:
    uv run --python 3.12 --with "tensorflow>=2.18,<2.20" --with tf2onnx --with onnx --with onnxruntime --with ai-edge-litert \
        python obs/scripts/export_models.py
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
from ai_edge_litert.interpreter import Interpreter
from onnx import helper, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parents[2]
TASK_PATH = ROOT / "assets" / "models" / "face_landmarker.task"
SEG_TFL = ROOT / "assets" / "models" / "selfie_segmenter.tflite"
OUT_DIR = ROOT / "obs" / "data" / "models"


def patch_selfie_segmenter(onnx_path: pathlib.Path) -> None:
    """Replace MediaPipe's single custom TFL_Convolution2DTransposeBias op with standard ONNX ConvTranspose."""
    m = onnx.load(str(onnx_path))
    inits = {t.name: t for t in m.graph.initializer}
    removed_inits: set[str] = set()
    new_nodes = []

    for n in m.graph.node:
        if n.op_type == "TFL_Convolution2DTransposeBias":
            x_name, w_name, b_name = n.input
            out_name = n.output[0]
            w_arr = numpy_helper.to_array(inits[w_name])  # TFLite OHWI: (out_c, kH, kW, in_c)
            w_iohw = np.transpose(w_arr, (3, 0, 1, 2)).copy()  # ONNX ConvTranspose IOHW: (in_c, out_c, kH, kW)
            w_new = w_name + "_iohw"
            m.graph.initializer.append(numpy_helper.from_array(w_iohw, name=w_new))
            removed_inits.add(w_name)

            x_nchw = x_name + "_nchw"
            ct_nchw = out_name + "_nchw"
            new_nodes.append(helper.make_node("Transpose", [x_name], [x_nchw], perm=[0, 3, 1, 2]))
            new_nodes.append(
                helper.make_node(
                    "ConvTranspose",
                    [x_nchw, w_new, b_name],
                    [ct_nchw],
                    kernel_shape=[2, 2],
                    strides=[2, 2],
                    pads=[0, 0, 0, 0],
                )
            )
            new_nodes.append(helper.make_node("Transpose", [ct_nchw], [out_name], perm=[0, 2, 3, 1]))
        else:
            new_nodes.append(n)

    del m.graph.node[:]
    m.graph.node.extend(new_nodes)

    kept_inits = [t for t in m.graph.initializer if t.name not in removed_inits]
    del m.graph.initializer[:]
    m.graph.initializer.extend(kept_inits)

    keep_ops = [op for op in m.opset_import if op.domain in ("", "ai.onnx")]
    del m.opset_import[:]
    m.opset_import.extend(keep_ops)

    onnx.checker.check_model(m)
    onnx.save(m, str(onnx_path))


def convert_and_verify(tfl_path: pathlib.Path, out_path: pathlib.Path, *, patch_seg: bool = False) -> str:
    subprocess.run(
        [sys.executable, "-m", "tf2onnx.convert", "--tflite", str(tfl_path), "--output", str(out_path), "--opset", "17"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    if patch_seg:
        patch_selfie_segmenter(out_path)
    else:
        onnx.checker.check_model(onnx.load(str(out_path)))

    # Numerical parity check against TFLite
    interp = Interpreter(model_path=str(tfl_path))
    interp.allocate_tensors()
    ins = interp.get_input_details()
    outs = interp.get_output_details()
    rng = np.random.default_rng(42)
    x = rng.random(ins[0]["shape"], dtype=np.float32)
    interp.set_tensor(ins[0]["index"], x)
    interp.invoke()
    tfl_outs = [interp.get_tensor(o["index"]) for o in outs]

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    onx_outs = sess.run(None, {sess.get_inputs()[0].name: x})
    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(tfl_outs, onx_outs))
    if max_diff > 1e-3:
        raise RuntimeError(f"Parity failed for {out_path.name}: max_abs_diff={max_diff}")

    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"OK {out_path.name:32s} {out_path.stat().st_size/1024:7.1f} KB  max_diff={max_diff:.2e}  sha256={sha[:12]}...")
    return sha


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sums: list[str] = []

    with tempfile.TemporaryDirectory() as tmp:
        tdir = pathlib.Path(tmp)
        with zipfile.ZipFile(TASK_PATH) as z:
            for name in ("face_detector.tflite", "face_landmarks_detector.tflite"):
                (tdir / name).write_bytes(z.read(name))

        specs = [
            (tdir / "face_detector.tflite", OUT_DIR / "face_detector.onnx", False),
            (tdir / "face_landmarks_detector.tflite", OUT_DIR / "face_landmarks_detector.onnx", False),
            (SEG_TFL, OUT_DIR / "selfie_segmenter.onnx", True),
        ]
        for tfl, out, patch_seg in specs:
            sha = convert_and_verify(tfl, out, patch_seg=patch_seg)
            sums.append(f"{sha}  {out.name}")

    (OUT_DIR / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'SHA256SUMS'}")


if __name__ == "__main__":
    main()
