import importlib.util
import json
import sys
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from comfy_grn import NODE_CLASS_MAPPINGS

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_import_without_video_api(monkeypatch):
    monkeypatch.setitem(sys.modules, "comfy_api.latest", None)
    spec = importlib.util.spec_from_file_location("legacy_grn", ROOT / "__init__.py")
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, package)
    spec.loader.exec_module(package)
    classes = package.NODE_CLASS_MAPPINGS
    assert set(classes) == {
        "GRNLoader", "GRNTextEncode", "GRNDefaultNegativePrompt",
        "GRNGenerate", "GRNGenerateVideo",
    }
    assert classes["GRNGenerate"].RETURN_TYPES == ("IMAGE", "INT")
    with pytest.raises(RuntimeError, match="comfy_api.latest"):
        classes["GRNGenerateVideo"]().generate_video(
            None, {"task": "T2V"}, "0.06M", "1.0", 1, 0, 3, 1, 4, 1
        )


def check_widgets(node, inputs):
    values = iter(node["widgets_values"])
    for spec in inputs.values():
        kind = spec[0]
        if isinstance(kind, list):
            assert next(values) in kind
        elif kind in ("INT", "FLOAT", "STRING", "BOOLEAN"):
            value = next(values)
            assert type(value) is {"INT": int, "FLOAT": float, "STRING": str, "BOOLEAN": bool}[kind]
            options = spec[1]
            if "min" in options:
                assert options["min"] <= value <= options["max"]
            if options.get("control_after_generate"):
                assert next(values) in {"fixed", "increment", "decrement", "randomize"}
    assert list(values) == []


@pytest.mark.parametrize("task", ["t2i", "t2v", "i2v"])
def test_workflow(task):
    path = ROOT / "example_workflows" / f"grn_{task}.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    nodes = {node["id"]: node for node in graph["nodes"]}
    links = {link[0]: link for link in graph["links"]}
    assert len(nodes) == len(graph["nodes"]) and len(links) == len(graph["links"])
    for key, src, out_idx, dst, in_idx, kind in links.values():
        output = nodes[src]["outputs"][out_idx]
        socket = nodes[dst]["inputs"][in_idx]
        assert key in output["links"] and socket["link"] == key
        assert socket["type"] == output["type"] == kind
    for node in nodes.values():
        for index, socket in enumerate(node["inputs"]):
            assert links[socket["link"]][3:5] == [node["id"], index]
        for index, output in enumerate(node["outputs"]):
            for key in output["links"] or []:
                assert links[key][1:3] == [node["id"], index]
        if not node["type"].startswith("GRN"):
            continue
        cls = NODE_CLASS_MAPPINGS[node["type"]]
        schema = cls.INPUT_TYPES()
        inputs = {**schema["required"], **schema.get("optional", {})}
        check_widgets(node, inputs)
        for socket in node["inputs"]:
            assert inputs[socket["name"]][0] == socket["type"]
        assert tuple(out["type"] for out in node["outputs"]) == cls.RETURN_TYPES
    generator = next(n for n in nodes.values() if n["type"].startswith("GRNGenerate"))
    assert generator["widgets_values"][1] == ("1:1 (square)" if task == "t2i" else "16:9 (landscape)")
    assert any(s["name"] == "first_frame" for s in generator["inputs"]) == (task == "i2v")


def test_metadata():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == "comfyui-grn"
    assert Version(project["version"])
    assert "3.10" in SpecifierSet(project["requires-python"])
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert requirements and list(map(Requirement, requirements)) == list(map(Requirement, project["dependencies"]))
    assert project["optional-dependencies"]["dev"] == ["pytest>=7.0"]
    assert data["tool"]["comfy"] == {
        "PublisherId": "RyukoMatoiFan", "DisplayName": "ComfyUI-GRN", "Icon": "",
    }
    assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]
