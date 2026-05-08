from app.services.youtube.caption_service import caption_language_candidates


def test_caption_language_candidates_prefers_video_then_fallbacks():
    assert caption_language_candidates("zh-HK")[:4] == ["zh-HK", "zh", "yue", "zh-Hans"]
    assert caption_language_candidates(None)[:3] == ["zh", "yue", "zh-Hans"]
    assert "en" in caption_language_candidates("ja")
