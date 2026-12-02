"""Translate Aidge operator attributes and ordered operands into NumPy source."""

import numpy as np

DIRECT = {
    "Acos": "np.arccos",
    "Acosh": "np.arccosh",
    "And": "np.logical_and",
    "Asin": "np.arcsin",
    "Asinh": "np.arcsinh",
    "Atan": "np.arctan",
    "Atanh": "np.arctanh",
    "Ceil": "np.ceil",
    "Cos": "np.cos",
    "Cosh": "np.cosh",
    "Equal": "np.equal",
    "Floor": "np.floor",
    "Greater": "np.greater",
    "GreaterOrEqual": "np.greater_equal",
    "Less": "np.less",
    "LessOrEqual": "np.less_equal",
    "Not": "np.logical_not",
    "Pow": "np.power",
    "Reciprocal": "np.reciprocal",
    "Sign": "np.sign",
    "Sin": "np.sin",
    "Sinh": "np.sinh",
    "Tan": "np.tan",
    "Where": "np.where",
    "Abs": "np.abs",
    "Add": "np.add",
    "Div": "np.divide",
    "Exp": "np.exp",
    "Identity": None,
    "Ln": "np.log",
    "MatMul": "np.matmul",
    "Mul": "np.multiply",
    "Neg": "np.negative",
    "Sqrt": "np.sqrt",
    "Sub": "np.subtract",
    "Tanh": "np.tanh",
}

NUMPY_DTYPES = {
    "boolean": "bool",
    "float16": "float16",
    "float32": "float32",
    "float64": "float64",
    "int8": "int8",
    "int16": "int16",
    "int32": "int32",
    "int64": "int64",
    "uint8": "uint8",
    "uint64": "uint64",
}


def _extreme(kind, args, attrs, outputs):
    # Aidge Max/Min take a variable number of elementwise operands.
    fn = "np.maximum" if kind == "Max" else "np.minimum"
    value = args[0]
    for other in args[1:]:
        value = f"{fn}({value}, {other})"
    return value


def _conv(kind, args, attrs, outputs):
    return (
        f"_conv({', '.join(args)}, stride={attrs['stride_dims']!r}, "
        f"dilation={attrs['dilation_dims']!r})"
    )


def _pool(kind, args, attrs, outputs):
    average = kind == "AvgPooling2D"
    if average and (any(attrs["ignore_pads"]) or list(attrs["dilations"]) != [1, 1]):
        raise ValueError("average pooling requires unit dilation and zero ignore_pads")
    if len(outputs) == 2 and attrs["storage_order"]:
        raise ValueError("column-major pooling indices are unsupported")
    return (
        f"_pool({args[0]}, {attrs['kernel_dims']!r}, {attrs['stride_dims']!r}, "
        f"{attrs['dilations']!r}, {attrs['ceil_mode']!r}, "
        f"average={average!r}, indices={len(outputs) == 2})"
    )


def _flatten(kind, args, attrs, outputs):
    x = args[0]
    axis = attrs["axis"]
    split = str(axis) if axis >= 0 else f"{x}.ndim + ({axis})"
    return f"{x}.reshape(math.prod({x}.shape[:{split}]), math.prod({x}.shape[{split}:]))"


def _split(kind, args, attrs, outputs):
    sizes = attrs["split"]
    if args[1] != "None" or not sizes or len(sizes) != len(outputs):
        raise ValueError("Split requires explicit section sizes in its attributes")
    return f"_split({args[0]}, {sizes!r}, axis={attrs['axis']!r})"


def _batch_norm(kind, args, attrs, outputs):
    if attrs["training_mode"]:
        raise ValueError("only inference BatchNorm is supported")
    x, scale, shift, mean, variance = args
    return f"_batch_norm({x}, {mean}, {variance}, {scale}, {shift}, eps={attrs['epsilon']!r})"


def _pad(kind, args, attrs, outputs):
    x, pads, value, axes = args
    mode = {"CONSTANT": "constant", "EDGE": "replicate", "REFLECT": "reflect"}.get(attrs["mode"].name)
    if mode is None:
        raise ValueError("Pad supports constant, edge, and reflect modes")
    if pads == "None":
        pads = repr(attrs["pads"])
    if axes == "None":
        axes = repr(attrs["axes"])
    if value == "None" and mode == "constant":
        scalar = np.asarray(attrs["constant_value"]).item()
        value = f"float({str(scalar)!r})"
    return f"_pad({x}, {pads}, {value}, {axes}, mode={mode!r})"


def _reshape(kind, args, attrs, outputs):
    x, shape = args
    if shape == "None":
        if not attrs["shape"]:
            raise ValueError("Reshape requires a shape")
        shape = repr(attrs["shape"])
    return f"_reshape({x}, {shape}, allow_zero={attrs['allow_zero']!r})"


def _gather(kind, args, attrs, outputs):
    x, indices = args
    if indices == "None":
        if not attrs["indices"]:
            raise ValueError("Gather requires indices")
        indices = f"np.array({attrs['indices']!r}, dtype=np.int64)"
        indices += f".reshape({attrs['gathered_shape']!r})"
    return f"_gather({x}, {indices}, axis={attrs['axis']!r})"


def _resize(kind, args, attrs, outputs):
    x, roi, scale, size = args
    mode = attrs["interpolation_mode"].name
    coordinate = attrs["coordinate_transformation_mode"].name
    if roi != "None" or attrs["roi"] or (scale == "None") == (size == "None"):
        raise ValueError("Resize requires exactly one scales or sizes tensor and no ROI")
    if attrs["aspect_ratio"].name != "STRETCH" or attrs["padding_mode"].name != "EDGE":
        raise ValueError("Resize requires stretch aspect ratio and edge padding")
    if attrs["antialias"] or attrs["exclude_outside"]:
        raise ValueError("Resize antialias and exclude_outside are unsupported")
    if coordinate not in {"HALF_PIXEL", "ASYMMETRIC", "ALIGN_CORNERS"}:
        raise ValueError(f"unsupported Resize coordinate mode {coordinate}")
    if mode not in {"LINEAR", "FLOOR", "CEIL", "ROUND_PREFER_FLOOR", "ROUND_PREFER_CEIL"}:
        raise ValueError(f"unsupported Resize interpolation {mode}")
    if mode == "LINEAR" and coordinate == "ASYMMETRIC":
        raise ValueError("linear Resize with asymmetric coordinates is unsupported")
    return f"_resize({x}, {scale}, {size}, {attrs['axes']!r}, {mode!r}, {coordinate!r})"


def _clip(kind, args, attrs, outputs):
    x, lower, upper = args
    if lower == "None":
        lower = repr(attrs["min"])
    else:
        lower += ".item()"
    if upper == "None":
        upper = repr(attrs["max"])
    else:
        upper += ".item()"
    return f"np.clip({x}, {lower}, {upper})"


def _axes_call(kind, args, attrs, outputs):
    x, axes = args
    if axes == "None":
        axes = repr(attrs["axes"])
    return f"_axes_call({x}, {axes}, unsqueeze={kind == 'Unsqueeze'})"


SPECIAL = {
    "FC": lambda k, a, p, o: f"_linear({', '.join(a)})",
    "ReLU": lambda k, a, p, o: f"np.maximum({a[0]}, 0)",
    "Sigmoid": lambda k, a, p, o: f"_sigmoid({a[0]})",
    "BatchNorm2D": _batch_norm,
    "Clip": _clip,
    "Conv1D": _conv,
    "Conv3D": _conv,
    "Gather": _gather,
    "LogSoftmax": lambda k, a, p, o: f"_softmax({a[0]}, axis={p['axis']!r}, log=True)",
    "Mod": lambda k, a, p, o: f"np.{'fmod' if p['fmod'] else 'remainder'}({', '.join(a)})",
    "Pad": _pad,
    "Reshape": _reshape,
    "Resize": _resize,
    "Shape": lambda k, a, p, o: (
        f"np.array({a[0]}.shape[{p['start']}:{p['end'] + 1 or ''}], "
        f"dtype=np.int64)"
    ),
    "Squeeze": _axes_call,
    "Unsqueeze": _axes_call,
    "AvgPooling2D": _pool,
    "Cast": lambda k, a, p, o: f"{a[0]}.astype(np.{NUMPY_DTYPES[p['target_type'].name]})",
    "Concat": lambda k, a, p, o: f"np.concatenate([{', '.join(a)}], axis={p['axis']!r})",
    "Conv2D": _conv,
    "Flatten": _flatten,
    "LeakyReLU": lambda k, a, p, o: f"np.where({a[0]} >= 0, {a[0]}, {a[0]} * {p['negative_slope']!r})",
    "Max": _extreme,
    "MaxPooling2D": _pool,
    "Min": _extreme,
    "Softmax": lambda k, a, p, o: f"_softmax({a[0]}, axis={p['axis']!r})",
    "Split": _split,
    "Transpose": lambda k, a, p, o: f"{a[0]}.transpose({p['output_dims_order']!r})",
}

SUPPORTED_OPERATORS = tuple(sorted({"Producer", *DIRECT, *SPECIAL}))


def expression(kind, args, attrs, outputs):
    if kind in SPECIAL:
        return SPECIAL[kind](kind, args, attrs, outputs)
    function = DIRECT[kind]
    return f"{function}({', '.join(args)})" if function else args[0]
