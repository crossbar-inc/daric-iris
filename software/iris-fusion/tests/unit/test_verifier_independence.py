"""The verifier must not share the engine's sample path (r3 §5.3, §13.3; audit AUD-18)."""

import ast
from pathlib import Path

import iris_core.verify as verify

FORBIDDEN = {"render_source", "consensus", "composite", "registration", "validation", "selection", "reference",
             "products", "frame_store", "quality", "candidates", "orchestrator"}
ALLOWED_INTERNAL = {"hashing", "imageio", "decoders", "map_registry", "image_inputs", "archive_paths"}
# image_inputs: declared direct decoder and source identity schema only; archive_paths: safe file locators.


def test_image_input_decoder_imports_no_fusion_helpers():
    import iris_core.image_inputs as inputs

    tree = ast.parse(Path(inputs.__file__).read_text(encoding="utf-8"))
    internal = {(n.module or "").split(".")[-1] for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and n.level > 0}
    assert internal <= {"decoders", "hashing", "archive_paths"}


def test_verifier_imports_no_engine_modules():
    tree = ast.parse(Path(verify.__file__).read_text(encoding="utf-8"))
    internal = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if node.level > 0 or mod.startswith("iris_core"):
                internal.add(mod.split(".")[-1] if mod else "")
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("iris_core"):
                    internal.add(a.name.split(".")[-1])
    assert not internal & FORBIDDEN, f"verifier imports engine modules: {internal & FORBIDDEN}"
    assert internal <= ALLOWED_INTERNAL, f"unexpected internal imports: {internal - ALLOWED_INTERNAL}"


def test_map_registry_used_by_the_verifier_imports_no_engine_modules():
    import iris_core.map_registry as reg

    tree = ast.parse(Path(reg.__file__).read_text(encoding="utf-8"))
    internal = {(n.module or "").split(".")[-1] for n in ast.walk(tree)
                if isinstance(n, ast.ImportFrom) and (n.level > 0 or (n.module or "").startswith("iris_core"))}
    assert internal <= {"imageio"}, internal
