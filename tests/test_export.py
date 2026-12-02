import importlib.util
import subprocess
import sys

import aidge_backend_cpu  # Register the CPU kernels.
import aidge_core as ai
import numpy as np
import pytest

from aidge_export_numpy_script import ExportError, export


def load_model(directory):
    spec = importlib.util.spec_from_file_location("generated_numpy_model", directory / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Model()


def reference(graph, arrays):
    tensors = [ai.Tensor(np.array(array, order="C", copy=True)) for array in arrays]
    return tuple(np.array(value) for value in ai.SequentialScheduler(graph).forward(data=tensors))


def assert_parity(graph, model, arrays):
    outputs = model(*arrays)
    expected = reference(graph, arrays)
    assert len(outputs) == len(expected)
    for actual, ref in zip(outputs, expected):
        assert actual.dtype == ref.dtype
        assert actual.shape == ref.shape
        np.testing.assert_allclose(actual, ref, rtol=2e-5, atol=2e-6)


def initialize_weights(graph):
    rng = np.random.default_rng(42)
    for node in graph.get_ordered_nodes():
        if node.type() == "Producer":
            tensor = node.get_operator().get_output(0)
            tensor.copy_from(ai.Tensor(rng.normal(size=tensor.dims).astype(np.float32)))


def test_traceability_and_runner(tmp_path):
    constant = ai.Producer(ai.Tensor(np.array([2.0], dtype=np.float32)), "a-b")
    add, sub = ai.Add("a_b"), ai.Sub("second")
    constant.link_to(add, 0, 1)
    constant.link_to(sub, 0, 0)
    graph = ai.GraphView().push(constant, add, sub)
    graph.set_ordered_inputs([ai.Port(sub, 1), ai.Port(add, 0)])
    graph.set_ordered_outputs([ai.Port(add, 0), ai.Port(sub, 0)])
    graph.compile("cpu", ai.dtype.float32, dims=[[2], [2]])
    arrays = [np.array([1., 3.], np.float32), np.array([4., 8.], np.float32)]
    directory = export(graph, tmp_path / "export", example_inputs=arrays)
    assert add.get_operator().backend() == "cpu"
    source = (directory / "model.py").read_text()
    assert "Aidge Producer 'a-b' output[0]" in source
    assert "Aidge Add 'a_b' output[0]" in source
    assert "Aidge Sub 'second' input[1]" in source
    assert_parity(graph, load_model(directory), arrays)
    result = tmp_path / "result.npz"
    cmd = [sys.executable, "-s", str(directory / "main.py"), "--output", str(result)]
    subprocess.run(cmd, check=True, cwd=tmp_path)
    np.savez(tmp_path / "input.npz", *arrays[::-1])
    subprocess.run([*cmd, "--inputs", "input.npz"], check=True, cwd=tmp_path)
    with np.load(result, allow_pickle=False) as archive:
        for i, expected in enumerate(reference(graph, arrays[::-1])):
            np.testing.assert_array_equal(archive[f"arr_{i}"], expected)
    with pytest.raises(ExportError, match="already contains"):
        export(graph, directory)


def test_cnn(tmp_path):
    graph = (
        ai.Conv2D(1, 3, [3, 3], name="conv")
        >> ai.BatchNorm2D(3, name="batchnorm")
        >> ai.ReLU("relu")
        >> ai.MaxPooling2D([2, 2], stride_dims=[2, 2], name="pool")
        >> ai.Flatten(name="flatten")
        >> ai.FC(27, 2, name="scores")
    )
    x = np.arange(128, dtype=np.float32).reshape(2, 1, 8, 8) / 128
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    initialize_weights(graph)
    bn = next(node for node in graph.get_ordered_nodes() if node.type() == "BatchNorm2D")
    variance = bn.inputs()[4].node.get_operator().get_output(0)
    variance.copy_from(ai.Tensor(np.array([1, 2, 3], dtype=np.float32)))
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


@pytest.mark.parametrize("node,shape", [
    (ai.Gather(1, [2, 0], [2]), (2, 3)),
    (ai.Reshape([0, -1]), (2, 3, 4)),
    (ai.Pad([1, 2, 0, 1], axes=[0, 1], constant_value=-3.0), (2, 3)),
    (ai.Pad([1, 0, 0, 1], axes=[0, 1], mode="reflect"), (2, 3)),
    (ai.Resize(scale=[1., 1., 1.75, 2.], interpolation_mode="round_prefer_floor"), (1, 2, 3, 4)),
    (ai.Resize(size=[1, 2, 5, 7], interpolation_mode="linear"), (1, 2, 3, 4)),
    (ai.MaxPooling2D([2, 2], stride_dims=[2, 2]), (2, 2, 4, 4)),
    (ai.AvgPooling2D([2, 2], stride_dims=[2, 2]), (2, 2, 4, 4)),
    (ai.Split(2, split=[1, 2], axis=-1), (2, 3)),
    (ai.Softmax(-1), (2, 3)),
    (ai.LogSoftmax(-1), (2, 3)),
])
def test_adapted_operators(tmp_path, node, shape):
    graph = ai.GraphView().push(node)
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 10
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


def test_unsupported_node(tmp_path):
    graph = ai.GraphView().push(ai.Erf("unmapped erf"))
    with pytest.raises(ExportError, match="Erf 'unmapped erf'.*unsupported"):
        export(graph, tmp_path / "export")
    assert not (tmp_path / "export").exists()


@pytest.mark.parametrize("node,shape", [
    (ai.MaxPooling2D([2, 2], stride_dims=[2, 2], ceil_mode=True), (2, 2, 5, 5)),
    (ai.AvgPooling2D([2, 2], stride_dims=[2, 2], ceil_mode=True), (2, 2, 5, 5)),
    (ai.MaxPooling2D([2, 2], stride_dims=[2, 2], dilations=[2, 2]), (2, 2, 5, 5)),
])
def test_pooling_boundaries(tmp_path, node, shape):
    graph = ai.GraphView().push(node)
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    graph.compile("cpu", ai.dtype.float32, dims=[list(shape)])
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])


@pytest.mark.parametrize("rank", [1, 3])
def test_convolution_ranks(tmp_path, rank):
    conv = {1: ai.Conv1D, 3: ai.Conv3D}[rank]
    graph = ai.GraphView().push(conv(2, 3, [2] * rank, stride_dims=[2] * rank,
                                     dilation_dims=[2] * rank, no_bias=True))
    x = np.arange(2 * 5**rank, dtype=np.float32).reshape(1, 2, *([5] * rank)) / 250
    graph.compile("cpu", ai.dtype.float32, dims=[list(x.shape)])
    initialize_weights(graph)
    assert_parity(graph, load_model(export(graph, tmp_path / "export")), [x])
