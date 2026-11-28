import asyncio, io
from PIL import Image
from app.core.config import Settings
from app.services import report_photos


def _png(w, h, color):
    out = io.BytesIO(); Image.new("RGB", (w, h), color).save(out, "PNG"); return out.getvalue()


def test_the_appearance_reference_is_one_cached_photo_and_never_required(tmp_path, monkeypatch):
    calls = []

    async def edit(self, prompt, refs, size=None, quality=None):
        calls.append(size)
        return _png(1024, 1024, "red")  # the "photo"

    monkeypatch.setattr(report_photos.ImageMatcher, "edit", edit)
    s = Settings(storage_dir=tmp_path)
    render = _png(300, 200, "gray")
    photo, made = asyncio.run(report_photos.appearance(render, s, None))
    assert made and Image.open(io.BytesIO(photo)).size == (300, 200) and Image.open(io.BytesIO(photo)).getpixel((5, 5))[0] > 200
    again, made = asyncio.run(report_photos.appearance(render, s, None))
    assert made and len(calls) == 1  # cached: the same revision costs one call, once
    assert asyncio.run(report_photos.appearance(None, s, None)) == (None, False)

    async def fail(self, *a, **k):
        raise report_photos.ImageMatchError("no image model")

    monkeypatch.setattr(report_photos.ImageMatcher, "edit", fail)
    other = _png(100, 80, "blue")
    photo, made = asyncio.run(report_photos.appearance(other, s, None))
    assert photo == other and not made  # the render itself: never a reason not to make the report
