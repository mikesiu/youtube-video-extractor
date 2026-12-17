from app.services.asr.repetition import (
    limit_decode_repetition,
    suppress_repetition_loop,
)


def test_suppress_repetition_loop_drops_a_phrase_that_fills_the_segment():
    phrase = "尤其是紅衫"
    text = "尤其是紅衫,尤其是紅衫," + phrase * 20
    assert suppress_repetition_loop(text) is None


def test_suppress_repetition_loop_keeps_normal_speech():
    text = "你無得再減,美金就升了,所以要看一些環境"
    assert suppress_repetition_loop(text) == text


def test_suppress_repetition_loop_keeps_words_around_a_short_loop():
    text = "開頭說明重複一次重複一次重複一次重複一次然後轉去下一個話題繼續講"
    assert (
        suppress_repetition_loop(text)
        == "開頭說明重複一次然後轉去下一個話題繼續講"
    )


def test_suppress_repetition_loop_drops_single_char_cjk_run():
    """WhisperX Cantonese hallucinations often emit long same-char runs (打打打…)."""
    text = "打" * 40
    assert suppress_repetition_loop(text) is None


def test_limit_decode_repetition_sets_generate_kwargs():
    class Model:
        def generate(self, *args, **kwargs):
            calls.append(kwargs)
            return "ok"

    class Pipeline:
        def __init__(self):
            self.model = type("Holder", (), {"model": Model()})()

    calls: list[dict] = []
    pipeline = Pipeline()
    limit_decode_repetition(pipeline, 4, 1.05)

    assert type(pipeline.model.model).generate is not Model.generate
    assert pipeline.model.model.generate() == "ok"
    assert calls == [
        {"no_repeat_ngram_size": 4, "repetition_penalty": 1.05}
    ]
