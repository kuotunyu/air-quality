from pathlib import Path

import pytest
from PIL import Image
from scripts import make_social_card as card


@pytest.mark.parametrize(("fmt", "message"), [("JPEG", "not a PNG"), ("PNG", "carries no facts")])
def test_card_rejects_invalid_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fmt: str,
    message: str,
) -> None:
    path = tmp_path / "og.png"
    Image.new("RGB", (2, 2)).save(path, format=fmt)
    monkeypatch.setattr(card, "ROOT", tmp_path)
    monkeypatch.setattr(card, "OUT", path)
    assert card.check() == 1
    assert message in capsys.readouterr().out
