# torchao — PyTorch Native Quantization & Sparsity

## What is torchao?

**torchao** (PyTorch Architecture Optimization) is PyTorch's native library for making models faster and smaller through quantization and sparsity — without leaving the PyTorch ecosystem.

It converts model weights and activations from float32/float16 to lower-precision formats (INT8, INT4, Float8), reducing memory usage and accelerating inference by leveraging GPU tensor cores designed for these data types.


### The key differentiator: composability

Most quantization tools are **standalone**: you export your model, convert it, and run it in a separate runtime. torchao works **inside PyTorch**:

```python
# This is the entire quantization workflow
from torchao.quantization import quantize_, Int8DynamicActivationInt8WeightConfig

quantize_(model, Int8DynamicActivationInt8WeightConfig())  # quantize in-place
model = torch.compile(model)                                # compile on top
```

### Compared to specific tools

- **vs GPTQ/AWQ**: These are inference-only, post-training quantization methods. torchao also supports Quantization-Aware Training (QAT) that recovers ~96% of accuracy lost during quantization.
- **vs bitsandbytes**: bitsandbytes focuses on memory-efficient training (8/4-bit optimizers). torchao covers both training AND inference, and integrates with `torch.compile` for kernel fusion.
- **vs TensorRT / ONNX Runtime**: These require exporting your model to a different format and running a separate runtime. torchao stays in PyTorch — your model is still a `nn.Module` you can inspect, debug, and modify.

## Supported techniques

- **Weight-only quantization** (INT8, INT4) — compress weights, dequantize at runtime
- **Dynamic activation quantization** (INT8) — quantize both weights and activations for INT8 tensor core math
- **Float8 training** — 1.4-1.5x faster pre-training on Hopper GPUs
- **2:4 Semi-structured sparsity** — prune 50% of weights in a structured pattern
- **Quantization-Aware Training (QAT)** — fine-tune with quantization in the loop

## Demo

See [demo.ipynb](demo.ipynb) — a demo comparing float32 baseline vs INT8 quantization on ViT-B/16, running on a Colab T4 GPU.

## Links

- [GitHub](https://github.com/pytorch/ao)
- [Documentation](https://docs.pytorch.org/ao/stable/)
- [Tutorials](https://docs.pytorch.org/ao/stable/eager_tutorials/index.html)
