import pytest

from tme.cli.mesh import parse_args


@pytest.mark.parametrize("name", ["segmentation.mrc", "segmentation.mrc.gz"])
def test_output_defaults_to_input_basename(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"")
    assert parse_args(["-i", str(path)]).output == "segmentation.obj"


def test_output_given(tmp_path):
    path = tmp_path / "segmentation.mrc"
    path.write_bytes(b"")
    assert parse_args(["-i", str(path), "-o", "mesh.obj"]).output == "mesh.obj"
