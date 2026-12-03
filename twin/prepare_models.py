"""Collect the ONNX models the twin's laptop backend needs into twin/models/.

  python twin/prepare_models.py
The detector ONNX is cut to its two raw outputs (DFL logits 64 x 18,900 and class scores 6 x 18,900),
exactly like the HEF, so the laptop runs the same post-processing as the Pi.
"""
import shutil
from pathlib import Path

import onnx.utils

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'twin' / 'models'
OUT.mkdir(parents=True, exist_ok=True)
for n in ('water', 'horizon', 'seastate'):
    shutil.copy(ROOT / 'scene_export' / f'{n}.onnx', OUT / f'{n}.onnx')
onnx.utils.extract_model(str(ROOT / 'hailo' / 'hailo_export' / 'maritime6_960.onnx'), str(OUT / 'detector.onnx'),
                         ['images'], ['/model.22/Split_output_0', '/model.22/Sigmoid_output_0'])
print('models in', OUT, [p.name for p in OUT.iterdir()])
