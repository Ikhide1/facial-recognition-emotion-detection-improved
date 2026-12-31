"""Logic tests. Run with:  python -m pytest"""
import numpy as np
import pytest

import face_engine as engine

PEOPLE = {"Ada": [[1.0, 0.0]], "Bola": [[0.0, 1.0]]}


def test_matches_closest_person():
    assert engine.identify([0.9, 0.1], PEOPLE)[0] == "Ada"


def test_distant_face_is_unknown():
    assert engine.identify([-1.0, 0.0], PEOPLE)[0] == "Unknown"


def test_empty_registry_is_unknown():
    assert engine.identify([1.0, 0.0], {}) == ("Unknown", None)


def test_bad_file_rejected():
    with pytest.raises(ValueError):
        engine.read_image(b"not an image")


def test_blank_image_has_no_face():
    assert engine.detect_and_embed(np.zeros((300, 300, 3), np.uint8)) == []
