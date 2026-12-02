# Aidge Export NumPy Script

Generate traceable standalone Python scripts from an Aidge GraphView. The generated artifact uses NumPy and the standard library. The exporter is an offline source generator.

- Follow the Torch exporter's separation of graph traversal, operator translation, model source, and runner. Preserve graph port order and emit comments identifying each original Aidge node, operator type, and port. Leave the caller's graph unchanged.
- Prefer direct NumPy calls where Aidge semantics match. Check layout, dtype promotion, broadcasting, axis conventions, optional operands, and multi-output ordering before mapping an operator. Consult ONNX when it defines the originating operation, and verify the imported Aidge graph separately.
- Store Producer tensors in `weights.npz` and optional ordered example inputs in `example_inputs.npz`. Load archives with `allow_pickle=False`. Use a small importable `Model` class and a separate CLI.
- Validate unsupported configurations at export where graph metadata is available. Report the original node name and operator type. Keep code generation deterministic and protect existing generated files.
- Keep the README's operator mapping in sync with the registry. Check values, shapes, and dtypes against Aidge CPU. Cover branching, multi-output ports, standalone inference, and the official LeNet import.
- Describe mathematical equivalence within measured tolerances. NumPy and Aidge can differ in accumulation order, special-value behavior, and kernel performance.
