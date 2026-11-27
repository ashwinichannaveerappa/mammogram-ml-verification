"""Metadata parser and image readers, tested on the kinds of errors found in the real file."""
import numpy as np
import pandas as pd
import pytest
import tifffile

from mammo.data_io import (
    image_table,
    normalise_classes,
    parse_number,
    parse_view,
    read_image,
    read_lesion_mask,
    read_metadata,
)


@pytest.mark.req("REQ-003")
@pytest.mark.parametrize("raw, expected", [
    ("NORM", set()), ("CIRC", {"CIRC"}), ("  CIRC+CALC", {"CIRC", "CALC"}),
    ("MISC + CALC", {"MISC", "CALC"}), ("ARCH+CLAC", {"ARCH", "CALC"}), ("calc", {"CALC"}),
])
def test_normalise_classes(raw, expected):
    assert normalise_classes(raw) == frozenset(expected)


@pytest.mark.req("REQ-003")
@pytest.mark.parametrize("raw", ["MASS", "CIRC+XYZ", "+", ""])
def test_unknown_class_codes_are_rejected(raw):
    with pytest.raises(ValueError):
        normalise_classes(raw)


@pytest.mark.parametrize("raw, expected", [
    ("MLOLT", ("MLO", "L")), (" CCRT ", ("CC", "R")), ("CCLRT", ("CC", None)),
])
def test_parse_view(raw, expected):
    assert parse_view(raw) == expected


def test_parse_view_rejects_unknown():
    with pytest.raises(ValueError):
        parse_view("LAT")


@pytest.mark.parametrize("raw, expected", [(12, 12.0), ("3.5", 3.5), ("-", None), (" ", None), (float("nan"), None)])
def test_parse_number(raw, expected):
    assert parse_number(raw) == expected


def test_parse_number_rejects_text():
    with pytest.raises(ValueError):
        parse_number("abc")


def write_metadata(path, rows):
    header = [["1st column:", "Image reference number."] + [None] * 6, [None] * 8]
    pd.DataFrame(header + rows).to_excel(path, header=False, index=False)


def test_read_metadata_and_image_table(tmp_path):
    path = tmp_path / "Metadata.xlsx"
    write_metadata(path, [
        ["IMG001 ", "MLOLT", "G", "MISC+CALC", "M", 1567, 3644, 295],
        ["IMG001", "MLOLT", "G", "CIRC", "B", 1461, 3102, 85],
        ["IMG002", "CCRT ", "F", "NORM", None, None, None, None],
        ["IMG003", "CCLT", "-", "ARCH", "N", "-", "-", "-"],
    ])
    meta = read_metadata(path)
    assert len(meta) == 4
    table = image_table(meta).set_index("image_id")
    assert table.loc["IMG001", "n_lesions"] == 2 and table.loc["IMG001", "severity"] == "M"
    assert not table.loc["IMG002", "abnormal"] and pd.isna(table.loc["IMG002", "severity"])
    assert table.loc["IMG003", "tissue"] is None or pd.isna(table.loc["IMG003", "tissue"])


@pytest.mark.req("REQ-003")
def test_normal_row_with_severity_is_rejected(tmp_path):
    path = tmp_path / "Metadata.xlsx"
    write_metadata(path, [["IMG001", "CCLT", "G", "NORM", "B", None, None, None]])
    with pytest.raises(ValueError, match="normal row"):
        read_metadata(path)


@pytest.mark.req("REQ-005")
def test_read_image_scales_and_downsamples(tmp_path):
    arr = np.zeros((16, 16, 4), np.uint8)
    arr[..., :3] = 255
    arr[..., 3] = 255
    tifffile.imwrite(tmp_path / "IMG001.tif", arr)
    img = read_image(tmp_path / "IMG001.tif", 4)
    assert img.shape == (4, 4) and img.dtype == np.float64 and np.allclose(img, 1.0)


@pytest.mark.req("REQ-005")
def test_read_image_rejects_colour_image(tmp_path):
    arr = np.zeros((8, 8, 3), np.uint8)
    arr[..., 0] = 200
    tifffile.imwrite(tmp_path / "IMG001.tif", arr)
    with pytest.raises(ValueError, match="colour"):
        read_image(tmp_path / "IMG001.tif", 1)


@pytest.mark.req("REQ-005")
def test_read_image_rejects_16bit(tmp_path):
    tifffile.imwrite(tmp_path / "IMG001.tif", np.zeros((8, 8), np.uint16))
    with pytest.raises(ValueError, match="8-bit"):
        read_image(tmp_path / "IMG001.tif", 1)


def test_read_lesion_mask_downsample_majority(tmp_path):
    m = np.zeros((8, 8), np.uint8)
    m[:4, :4] = 255                   # one full 4x4 block
    m[4:, 4:6] = 255                  # half a block: exactly 0.5 counts as lesion
    m[:4, 4] = 255                    # a quarter block: not lesion
    tifffile.imwrite(tmp_path / "m.tif", m)
    mask = read_lesion_mask(tmp_path / "m.tif", 4)
    assert mask.tolist() == [[True, False], [False, True]]
