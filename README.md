# Aidge Export NumPy Script

Export an Aidge `GraphView` as traceable Python source. Generated models run with NumPy and the standard library. Original Aidge names, operator types, and ports appear next to each operation.

## Use

Install compatible Aidge modules and the exporter with `python -m pip install .`. The following example assumes a local copy of the official EclipseAidge `lenet_mnist.onnx`.

```python
import aidge_backend_cpu
import aidge_core
import aidge_onnx
import numpy as np

from aidge_export_numpy_script import export

graph = aidge_onnx.load_onnx("lenet_mnist.onnx")
shape = (1, 1, 28, 28)
graph.compile("cpu", aidge_core.dtype.float32, dims=[list(shape)])
export(graph, "lenet_numpy", example_inputs=[np.zeros(shape, dtype=np.float32)])
```

Run `python lenet_numpy/main.py`, or import `Model` from the generated `model.py` and call it with NumPy arrays. Outputs are always a tuple in graph output order.

`weights.npz` contains Producer tensors when needed. The runner accepts `--inputs inputs.npz` and `--output outputs.npz`. Create an input archive with `np.savez("inputs.npz", *inputs)` in graph input order. Without `--inputs` the runner uses bundled examples when available. Choose a new directory when regenerating.

## Operator mapping

This first port implements **65 of the 66 operator types** in the Torch exporter. The ONNX column gives the closest schema or representation, including cases like `FC` where multiple ONNX forms can lower to one Aidge node. The supported configurations are the ones in this exporter's registry.

- Direct NumPy calls still depend on compatible input dtypes and layout. The exporter targets the supported feed-forward CPU configurations and preserves the graph’s ordered inputs and outputs. Numerical parity is tolerance-based.
- Convolution uses channels-first layouts and the existing Aidge kernel stride and dilation, with optional bias. Pooling is 2D channels-first. Max pooling emits full-input row-major indices when used. Average pooling requires unit dilation and zero `ignore_pads`.
- Batch normalization is inference-only. Pad supports constant, edge, and reflect. Resize supports linear and nearest modes with edge padding and stretch, with configuration checks for unsupported modes. Split requires explicit section sizes.
- `Erf` remains unsupported because NumPy has no native elementwise `erf` ufunc. Quantization, recurrent and stateful operators, grouped convolution nodes, cubic Resize, ROI and antialiasing are outside this first port.

| Aidge | ONNX counterpart | Torch exporter | NumPy exporter |
| --- | --- | --- | --- |
| `Abs` | Abs | `torch.abs` | `np.abs` |
| `Acos` | Acos | `torch.acos` | `np.arccos` |
| `Acosh` | Acosh | `torch.acosh` | `np.arccosh` |
| `Add` | Add | `torch.add` | `np.add` |
| `And` | And | `torch.logical_and` | `np.logical_and` |
| `Asin` | Asin | `torch.asin` | `np.arcsin` |
| `Asinh` | Asinh | `torch.asinh` | `np.arcsinh` |
| `Atan` | Atan | `torch.atan` | `np.arctan` |
| `Atanh` | Atanh | `torch.atanh` | `np.arctanh` |
| `AvgPooling2D` | AveragePool | `torch.nn.functional.avg_pool2d` | Window view → mean, excluding implied ceil padding |
| `BatchNorm2D` | BatchNormalization | `torch.nn.functional.batch_norm` | Channel-wise broadcasting of running statistics, affine scale and bias |
| `Cast` | Cast | `Tensor.to(dtype=...)` | `ndarray.astype` with mapped dtype |
| `Ceil` | Ceil | `torch.ceil` | `np.ceil` |
| `Clip` | Clip | `torch.clamp` | `numpy.clip` with scalar attribute or connected bounds |
| `Concat` | Concat | `torch.cat` | `numpy.concatenate` with graph axis |
| `Conv1D` | Conv | `torch.nn.functional.conv1d` | Window view → `numpy.tensordot` → channel layout and optional bias |
| `Conv2D` | Conv | `torch.nn.functional.conv2d` | Window view → `numpy.tensordot` → channel layout and optional bias |
| `Conv3D` | Conv | `torch.nn.functional.conv3d` | Window view → `numpy.tensordot` → channel layout and optional bias |
| `Cos` | Cos | `torch.cos` | `np.cos` |
| `Cosh` | Cosh | `torch.cosh` | `np.cosh` |
| `Div` | Div | `torch.div` | `np.divide` |
| `Equal` | Equal | `torch.eq` | `np.equal` |
| `Erf` | Erf | `torch.erf` | Unsupported |
| `Exp` | Exp | `torch.exp` | `np.exp` |
| `FC` | Gemm / MatMul + Add | `torch.nn.functional.linear` | `numpy.matmul` with transposed weights and optional bias |
| `Flatten` | Flatten | `Tensor.reshape` | Runtime products on both sides of the axis → 2D reshape |
| `Floor` | Floor | `torch.floor` | `np.floor` |
| `Gather` | Gather | `Tensor indexing` | `numpy.take` with the graph axis and integer index tensor |
| `Greater` | Greater | `torch.gt` | `np.greater` |
| `GreaterOrEqual` | GreaterOrEqual | `torch.ge` | `np.greater_equal` |
| `Identity` | Identity | `Python assignment` | Input alias |
| `LeakyReLU` | LeakyRelu | `torch.nn.functional.leaky_relu` | `numpy.where` and negative-slope multiplication |
| `Less` | Less | `torch.lt` | `np.less` |
| `LessOrEqual` | LessOrEqual | `torch.le` | `np.less_equal` |
| `Ln` | Log | `torch.log` | `np.log` |
| `LogSoftmax` | LogSoftmax | `torch.log_softmax` | Maximum shift → exp → sum → log → subtract |
| `MatMul` | MatMul | `torch.matmul` | `np.matmul` |
| `Max` | Max | `torch.maximum` | Pairwise `numpy.maximum` in input order |
| `MaxPooling2D` | MaxPool | `torch.nn.functional.max_pool2d` | Window reduction with optional argmax converted to row-major full-input indices |
| `Min` | Min | `torch.minimum` | Pairwise `numpy.minimum` in input order |
| `Mod` | Mod | `torch.fmod` / `torch.remainder` | `numpy.fmod` or integer `numpy.remainder` |
| `Mul` | Mul | `torch.mul` | `np.multiply` |
| `Neg` | Neg | `torch.neg` | `np.negative` |
| `Not` | Not | `torch.logical_not` | `np.logical_not` |
| `Pad` | Pad | `torch.nn.functional.pad` / `Tensor.index_select` | Normalize axes and crop negative widths → `numpy.pad` |
| `Pow` | Pow | `torch.pow` | `np.power` |
| `Producer` | initializer / Constant | `Module.register_buffer` | Read an array from `weights.npz` |
| `ReLU` | Relu | `torch.relu` | `numpy.maximum(x, 0)` |
| `Reciprocal` | Reciprocal | `torch.reciprocal` | `np.reciprocal` |
| `Reshape` | Reshape | `Tensor.reshape` | Translate copied zero dimensions where required → `ndarray.reshape` |
| `Resize` | Resize | `torch.nn.functional.interpolate` / `Tensor.index_select` | Compute source coordinates → nearest rounding or separable weighted `numpy.take` |
| `Shape` | Shape | `Tensor.shape → torch.tensor` | Slice runtime shape with inclusive Aidge end → int64 array |
| `Sigmoid` | Sigmoid | `torch.sigmoid` | Exponentiation and sign-dependent stable formula |
| `Sign` | Sign | `torch.sign` | `np.sign` |
| `Sin` | Sin | `torch.sin` | `np.sin` |
| `Sinh` | Sinh | `torch.sinh` | `np.sinh` |
| `Softmax` | Softmax | `torch.softmax` | Maximum shift → exp → sum → divide |
| `Split` | Split | `torch.split` | Convert section sizes to cumulative split points → `numpy.split` |
| `Sqrt` | Sqrt | `torch.sqrt` | `np.sqrt` |
| `Squeeze` | Squeeze | `Tensor.squeeze` | `numpy.squeeze` with graph axes |
| `Sub` | Sub | `torch.sub` | `np.subtract` |
| `Tan` | Tan | `torch.tan` | `np.tan` |
| `Tanh` | Tanh | `torch.tanh` | `np.tanh` |
| `Transpose` | Transpose | `Tensor.permute` | `ndarray.transpose` with full permutation |
| `Unsqueeze` | Unsqueeze | `Tensor.unsqueeze` | `numpy.expand_dims` with graph axes |
| `Where` | Where | `torch.where` | `np.where` |
