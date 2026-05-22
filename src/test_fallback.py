from src.fallback import _humanize_suggestion, generate_suggestions
from src.rewriter import UserContext


def test_humanize_suggestion_shortens_formal_language():
    assert (
        _humanize_suggestion("What is considered high blood pressure during pregnancy?")
        == "What blood pressure is too high in pregnancy?"
    )


def test_humanize_suggestion_keeps_question_format():
    assert (
        _humanize_suggestion("Blood pressure monitoring during pregnancy")
        == "How often should blood pressure be checked in pregnancy?"
    )


def test_generate_suggestions_returns_friendly_postpartum_language():
    suggestions, _, _ = generate_suggestions(
        "headache",
        user_context=UserContext(days_until_due=-7),
        use_llm=False,
    )
    assert suggestions
    assert all(s.endswith("?") for s in suggestions)
    assert any("after delivery" in s.lower() for s in suggestions)
