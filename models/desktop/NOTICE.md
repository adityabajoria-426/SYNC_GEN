# Desktop model provenance and terms

The bundled chest256.onnx is a CPU inference conversion of the EMA generator from Purino's grayscale chest X-ray StyleGAN2-ADA checkpoint at 500 kimg. Purino is the trainer. Architecture and original implementation are from NVIDIA StyleGAN3 (StyleGAN2 network). Copyright (c) 2021, NVIDIA Corporation & affiliates. All rights reserved. The bundled graph is distributed under the accompanying **NVIDIA Source Code License for StyleGAN3**, which limits use to non-commercial purposes. See LICENSE.txt for the full terms.

The trainer used 5,216 pediatric chest X-rays in the public training split, at their natural class proportions. Inputs were stretched to 256×256. Class labels were not used by the generator. The desktop app therefore gives no disease or projection label. Generated text-like markings may also occur. Pixel intensity is an 8-bit rendered appearance. The model does not simulate calibrated X-ray acquisition.

- Model revision: 9f6e759670e129ee426771126411973e5fedc3c0, checkpoints/nimg-000000500000/.
- Public model card: https://huggingface.co/Purino/stylegan2-ada-chest-xray-pneumonia-256-gray-scratch
- Public data and attribution: https://huggingface.co/datasets/Purino/chest-xray-pneumonia-256-fullframe-gray
- Original data: Kermany, Zhang and Goldbaum, Mendeley Data, https://data.mendeley.com/datasets/rscbjbr9sj/2
- Upstream architecture: https://github.com/NVlabs/stylegan3
- Conversion: fixed batch one, float32, constant synthesis noise, full latent diversity (truncation 1), ONNX opset 17. ONNX Runtime basic offline optimizations fold constants. The final graph runs through the CPU provider.

To reproduce the conversion, download source.zip and rank-0.pt from the specified checkpoint. Use Python 3.12 with torch 2.5.1 CPU, numpy 2.3.5, onnx 1.17.0, onnxruntime 1.23.2, requests, scipy, and setuptools 80.9.0. Run the script by path from the project root.

```sh
python models/desktop/export_onnx.py source.zip rank-0.pt rebuilt.onnx
```

The script checks both upstream hashes, uses restricted weight loading, compares a fixed seed against the fused original PyTorch generator, and writes a fresh graph.
