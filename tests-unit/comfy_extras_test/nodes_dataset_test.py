"""Tests that dataset node config declared as class attributes reaches the schema.

``ImageProcessingNode`` and ``TextProcessingNode`` let subclasses configure
themselves with plain class attributes, and their shared ``define_schema()`` is
what forwards those attributes into ``io.Schema``. Anything it forgets to
forward is silently dropped from /object_info, so this pins the forwarding
itself rather than any single field.
"""

import dataclasses

import pytest

from comfy_api.latest import io
from comfy_extras import nodes_dataset

# Structural schema members, not per-node config; a node class would never
# declare these as class attributes.
IGNORED_FIELDS = {"inputs", "outputs", "hidden", "node_id"}

SCHEMA_FIELDS = [
    f.name for f in dataclasses.fields(io.Schema) if f.name not in IGNORED_FIELDS
]


def _node_classes():
    """Every concrete node defined in nodes_dataset."""
    found = []
    for obj in vars(nodes_dataset).values():
        if not isinstance(obj, type) or not issubclass(obj, io.ComfyNode):
            continue
        if obj.__module__ != nodes_dataset.__name__:
            continue
        if getattr(obj, "node_id", "") is None:
            continue  # abstract base class, define_schema() would raise
        found.append(obj)
    return sorted(found, key=lambda c: c.__name__)


@pytest.mark.parametrize("node_cls", _node_classes(), ids=lambda c: c.__name__)
def test_class_attributes_are_forwarded_to_schema(node_cls):
    schema = node_cls.define_schema()
    for name in SCHEMA_FIELDS:
        declared = getattr(node_cls, name, None)
        if not declared:
            continue  # unset, or left at the base class default
        assert getattr(schema, name) == declared, (
            f"{node_cls.__name__}.{name} is not forwarded into io.Schema by "
            f"define_schema(), so /object_info reports "
            f"{name}={getattr(schema, name)!r} instead of {declared!r}"
        )


def test_node_classes_are_discovered():
    """Guard against the parametrization above collapsing to zero cases."""
    assert _node_classes()


@pytest.fixture
def image_text_loader(tmp_path, monkeypatch):
    for source in ("input", "output"):
        folder = tmp_path / source / "pairs"
        folder.mkdir(parents=True)
        (folder / "a.PNG").touch()
        (folder / "a.txt").write_text(source, encoding="utf-8")
        monkeypatch.setattr(nodes_dataset.folder_paths, f"{source}_directory", str(folder.parent))
    monkeypatch.setattr(nodes_dataset, "load_and_process_images", lambda files, base: files)
    return nodes_dataset.LoadImageTextDataSetFromFolderNode


def test_image_text_source_and_captions(image_text_loader, tmp_path):
    out = tmp_path / "output" / "pairs"
    (out / "b.webp").touch()
    (out / "20261225").mkdir()
    (out / "20261225" / "other.png").touch()
    repeated = tmp_path / "input" / "pairs" / "2_test"
    repeated.mkdir()
    (repeated / "sample.jpg").touch()
    assert image_text_loader.execute("pairs").result[1] == ["", "", "input"]
    assert image_text_loader.execute("pairs", "output").result == (
        [str(out / "a.PNG"), str(out / "b.webp")], ["output", ""]
    )
    options = image_text_loader.define_schema().inputs[0].options
    assert options.count("pairs") == 1
    assert "pairs/20261225" in options
    before = image_text_loader.fingerprint_inputs("pairs", "output")
    (out / "b.txt").write_text("new", encoding="utf-8")
    assert image_text_loader.fingerprint_inputs("pairs", "output") != before
    assert image_text_loader.execute("pairs", "output").result[1] == ["output", "new"]


@pytest.mark.parametrize("folder,source", [
    ("pairs", "temp"), ("../input/pairs", "output"), ("", "output"), (".", "output"), ("/", "output"),
])
def test_image_text_rejects_invalid_folders(image_text_loader, folder, source):
    with pytest.raises(ValueError):
        image_text_loader.execute(folder, source)


@pytest.mark.parametrize("name", ["linked", "pairs/b.png", "pairs/b.txt"])
def test_image_text_rejects_output_symlink_escape(image_text_loader, tmp_path, name):
    out = tmp_path / "output"
    (out / "pairs" / "b.jpg").touch()
    (out / name).symlink_to(tmp_path / "input" / ("pairs" if name == "linked" else "pairs/a.txt"))
    with pytest.raises(ValueError):
        image_text_loader.execute(name.split("/")[0], "output")
