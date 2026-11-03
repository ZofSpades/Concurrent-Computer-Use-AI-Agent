"""Tests for change detection utilities."""

from PIL import Image, ImageDraw

from src.perception.change_detector import ChangeDetector


def _image(color="white", box=None):
    img = Image.new("RGB", (200, 200), color)
    if box:
        ImageDraw.Draw(img).rectangle(box[0], fill=box[1])
    return img


def test_same_image_has_zero_distance():
    img = _image(box=([50, 50, 100, 100], "blue"))
    h1 = ChangeDetector.compute_phash(img)
    h2 = ChangeDetector.compute_phash(img.copy())
    assert ChangeDetector.hash_distance(h1, h2) == 0
    assert not ChangeDetector.has_significant_change(h1, h2, threshold=5)


def test_different_image_has_significant_change():
    a = _image("white", ([10, 10, 60, 60], "black"))
    b = _image("white", ([120, 120, 190, 190], "black"))
    ha, hb = ChangeDetector.compute_phash(a), ChangeDetector.compute_phash(b)
    assert ChangeDetector.has_significant_change(ha, hb, threshold=5)


def test_extract_region_clamps_to_image():
    img = _image(box=([0, 0, 20, 20], "red"))
    region = ChangeDetector.extract_region(img, 0, 0, size=100)
    assert region.size == (50, 50)


def test_compare_regions():
    img = _image(box=([60, 60, 140, 140], "blue"))
    r1 = ChangeDetector.extract_region(img, 100, 100, size=100)
    r2 = ChangeDetector.extract_region(img.copy(), 100, 100, size=100)
    match, distance = ChangeDetector.compare_regions(r1, r2)
    assert match and distance == 0
