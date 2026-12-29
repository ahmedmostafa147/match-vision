import hashlib

import pytest

from download import fetch


def test_keeps_only_the_expected_file(tmp_path):
    source, path = tmp_path / "source.pt", tmp_path / "models" / "yolo.pt"
    source.write_bytes(b"weights")
    right = hashlib.sha256(b"weights").hexdigest()
    with pytest.raises(SystemExit):
        fetch(source.as_uri(), path, "0" * 64)
    assert not path.exists()
    fetch(source.as_uri(), path, right)
    assert path.read_bytes() == b"weights"
    path.write_bytes(b"something else")
    with pytest.raises(SystemExit):
        fetch(source.as_uri(), path, right)
