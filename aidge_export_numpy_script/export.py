"""Emit a standalone, traceable NumPy model and its inference application."""

import keyword
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .operators import SUPPORTED_OPERATORS, NUMPY_DTYPES, expression


_TEMPLATES = Environment(
    loader=FileSystemLoader(Path(__file__).parent / "templates"),
    undefined=StrictUndefined,
    keep_trailing_newline=True,
    trim_blocks=True,
    lstrip_blocks=True,
)
_TEMPLATES.filters["repr"] = repr


class ExportError(ValueError):
    """The graph cannot be faithfully represented by this exporter."""


def _name(original, used):
    name = re.sub(r"[^a-zA-Z0-9_]", "_", original)
    if not name or not name.isidentifier() or keyword.iskeyword(name):
        name = f"node_{name}"
    candidate = name
    suffix = 2
    while candidate in used:
        candidate = f"{name}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _port(port):
    return port.node, port.index


def _label(node, index, direction):
    return f"Aidge {node.type()} {node.name()!r} {direction}[{index}]"


def _as_array(value):
    if hasattr(value, "to_backend") and value.backend not in ("", "cpu"):
        value = value.clone()
        value.to_backend("cpu")
    array = np.array(value, copy=True, order="C")
    if array.dtype.kind not in "biuf":
        raise ExportError(f"Unsupported array dtype {array.dtype}")
    return array


def _dtype(value):
    if value is None or value.dtype is None or value.dtype.name == "any":
        return None
    return NUMPY_DTYPES[value.dtype.name]


def _plan(graph):
    nodes = list(graph.get_ordered_nodes(reversed=False))
    if not nodes or len(nodes) != len(graph.get_nodes()):
        raise ExportError("Expected a non-empty graph with a complete topological order")

    used = {"self", "np", "math", "float", "_max_pool2d", "_gather", "_pad", "_reshape", "_axes_call", "_resize", "_conv", "_pool", "_batch_norm", "_linear", "_softmax", "_sigmoid", "_split"}
    names = {node: _name(node.name() or node.type().lower(), used) for node in nodes}
    input_ports = [
        (node, index) for node, index in map(_port, graph.get_ordered_inputs())
        if not node.is_optional_input(index)
    ]
    output_ports = list(map(_port, graph.get_ordered_outputs()))
    if not output_ports:
        raise ExportError("The graph has no outputs")

    inputs = {
        (node, index): _name(f"{names[node]}_input_{index}", used)
        for node, index in input_ports
    }
    input_dtypes = []
    for node, index in input_ports:
        try:
            input_dtypes.append(_dtype(node.get_operator().get_input(index)))
        except KeyError as error:
            raise ExportError(f"{_label(node, index, 'input')}: unsupported dtype {error}") from error

    used_outputs = set(output_ports)
    used_outputs.update(_port(port) for node in nodes for port in node.inputs())
    values, weights, lines = {}, {}, []
    for node in nodes:
        kind = node.type()
        name = names[node]
        try:
            if kind not in SUPPORTED_OPERATORS:
                raise ValueError("unsupported operator")
            op = node.get_operator()
            outputs = [
                name if i == 0 else _name(f"{name}_out_{i}", used)
                for i in range(op.nb_outputs())
            ]
            if kind == "MaxPooling2D" and (node, 1) not in used_outputs:
                outputs = outputs[:1]
            if not outputs:
                raise ValueError("operator has no outputs")
            if kind == "Producer":
                _dtype(op.get_output(0))
                weights[f"tensor_{name}"] = _as_array(op.get_output(0))
                code = f"{name} = self.producers['tensor_{name}']"
            else:
                layouts = {
                    "Conv1D": "ncw", "Conv2D": "nchw", "Conv3D": "ncdhw",
                    "AvgPooling2D": "nchw", "MaxPooling2D": "nchw", "BatchNorm2D": "nchw",
                }
                if kind in layouts:
                    tensor = op.get_input(0)
                    if tensor is not None and tensor.dformat.name not in {"default", layouts[kind], "any"}:
                        raise ValueError(f"expected {layouts[kind].upper()} data, got {tensor.dformat.name}")
                args = []
                for i, port in enumerate(node.inputs()):
                    parent, index = _port(port)
                    if node.parent_is_back_edge(i):
                        raise ValueError(f"back edge at input {i}")
                    if (node, i) in inputs:
                        args.append(inputs[node, i])
                    elif (parent, index) in values:
                        args.append(values[parent, index])
                    elif parent is None and node.is_optional_input(i):
                        args.append("None")
                    else:
                        raise ValueError(f"unresolved connection at input {i}")
                    dtype = _dtype(op.get_input(i))
                    if kind == "Mod" and dtype and dtype.startswith("float") and not op.attr.get_attr("fmod"):
                        raise ValueError("Mod with fmod=False requires integer inputs")
                    if dtype is not None and kind in {
                        "AvgPooling2D", "MaxPooling2D", "BatchNorm2D", "Sigmoid", "LogSoftmax", "Div", "Exp", "LeakyReLU", "Ln",
                        "Softmax", "Sqrt", "Tanh",
                    } and not dtype.startswith("float"):
                        raise ValueError(f"input {i} requires a floating-point dtype")
                attrs = op.attr.dict() if op.attr is not None else {}
                for index in range(op.nb_outputs()):
                    _dtype(op.get_output(index))
                code = f"{', '.join(outputs)} = {expression(kind, args, attrs, outputs)}"
            for index, value in enumerate(outputs):
                values[node, index] = value
                lines.append(f"# {_label(node, index, 'output')} -> {value}")
            lines.append(code)
        except (KeyError, RuntimeError, TypeError, ValueError) as error:
            raise ExportError(f"Aidge {kind} {node.name()!r}: {error}") from error

    try:
        results = [values[port] for port in output_ports]
    except KeyError as error:
        raise ExportError(f"Unresolved graph output {error}") from error
    return nodes, inputs, input_dtypes, weights, lines, output_ports, results


def export(graph, output_dir, *, example_inputs=None):
    """Write model.py, main.py and optional tensor files. Return the export path."""
    nodes, inputs, dtypes, weights, lines, output_ports, results = _plan(graph)
    if example_inputs is not None:
        example_inputs = [_as_array(value) for value in example_inputs]
        if len(example_inputs) != len(inputs):
            raise ExportError(f"Expected {len(inputs)} example inputs, got {len(example_inputs)}")
        for index, (tensor, dtype) in enumerate(zip(example_inputs, dtypes)):
            if dtype is not None and tensor.dtype != np.dtype(dtype):
                raise ExportError(f"Example input {index} must have dtype {dtype}")
    model = _TEMPLATES.get_template("model.jinja").render(
        inputs=inputs.values(), input_dtypes=dtypes, lines=lines,
        input_comments=[_label(*port, "input") for port in inputs],
        results=results, output_comments=[_label(*port, "output") for port in output_ports],
        weights=weights,
        kinds={node.type() for node in nodes},
    )
    main = _TEMPLATES.get_template("runner.jinja").render(
        has_examples=example_inputs is not None,
    )
    compile(model, "model.py", "exec")
    compile(main, "main.py", "exec")

    destination = Path(output_dir)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as staging_dir:
        stage = Path(staging_dir) / "artifact"
        stage.mkdir()
        (stage / "model.py").write_text(model, encoding="utf-8")
        (stage / "main.py").write_text(main, encoding="utf-8")
        if weights:
            np.savez(stage / "weights.npz", **weights)
        if example_inputs is not None:
            np.savez(stage / "example_inputs.npz", *example_inputs)

        if destination.exists():
            if not destination.is_dir():
                raise ExportError(f"Destination is not a directory: {destination}")
            reserved = ("model.py", "main.py", "weights.npz", "example_inputs.npz")
            conflicts = [name for name in reserved if os.path.lexists(destination / name)]
            if conflicts:
                raise ExportError(f"Destination already contains {', '.join(sorted(conflicts))}")
            published = []
            try:
                for file in sorted(stage.iterdir(), key=lambda path: path.name == "main.py"):
                    target = destination / file.name
                    # An exclusive hard link also protects against concurrent exports.
                    os.link(file, target)
                    published.append(target)
            except OSError:
                for file in published:
                    file.unlink()
                raise
        else:
            stage.rename(destination)
    return destination
