from candle.utility.file import (
    is_macos_metadata,
    is_valid_img_extension,
    norm_path,
)

from pathlib import Path


def test_utility_helpers():
    path = Path("foo/bar")
    assert norm_path(path) is path
    assert norm_path("foo/bar") == Path("foo/bar")

    assert is_valid_img_extension("photo.jpg") is True
    assert is_valid_img_extension("photo.jpeg") is True
    assert is_valid_img_extension("photo.png") is True
    assert is_valid_img_extension("photo.gif") is False
    assert is_valid_img_extension("photo") is False
    assert is_valid_img_extension("photo.txt") is False

    assert is_macos_metadata("._photo.jpg") is True
    assert is_macos_metadata("nested/._photo.jpg") is True
    assert is_macos_metadata("__MACOSX/photo.jpg") is True
    assert is_macos_metadata("nested/__MACOSX/photo.jpg") is True
    assert is_macos_metadata("photo.jpg") is False
