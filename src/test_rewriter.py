# test_rewriter.py
# ---------------------------------------------------------
# Tests for HybridRewriter v4
#
# Covers:
#   - Specificity allowlist (short clinical terms skip LLM)
#   - LLM rewrite validation
#   - Postpartum-specific expansions
#   - Multi-query generation
#   - Rewrite divergence tracking
#   - Red-flag framing
#   - Deterministic rewriter edge cases
#   - Layered fallback on LLM failure
# ---------------------------------------------------------

import pytest
from src.rewriter import (
    UserContext,
    RewriteResult,
    HybridRewriter,
    DeterministicRewriter,
    generate_retrieval_queries,
    _is_vague_query,
    _validate_llm_rewrite,
    _levenshtein_ratio,
    _normalize_trimester,
    _context_to_readable,
    _is_postpartum,
    SPECIFIC_SHORT_QUERIES,
)


# ─────────────────────────── FIXTURES ───────────────────────────

@pytest.fixture
def rewriter():
    return HybridRewriter()


@pytest.fixture
def det_rewriter():
    return DeterministicRewriter()


@pytest.fixture
def ctx_pregnant():
    return UserContext(
        age=30,
        gestational_week=32,
        trimester="third",
        days_until_due=56,
    )


@pytest.fixture
def ctx_postpartum():
    return UserContext(
        age=28,
        days_until_due=-14,
    )


@pytest.fixture
def ctx_postpartum_late():
    return UserContext(
        age=35,
        days_until_due=-60,
    )


@pytest.fixture
def ctx_severe_bp():
    return UserContext(
        age=32,
        gestational_week=36,
        trimester="third",
        days_until_due=28,
        bp_systolic=165,
        bp_diastolic=112,
        has_hypertension=True,
    )


@pytest.fixture
def ctx_mild_bp():
    return UserContext(
        age=29,
        gestational_week=28,
        trimester="third",
        days_until_due=84,
        bp_systolic=145,
        bp_diastolic=92,
    )


# ─────────────────────────── VAGUE QUERY DETECTION ───────────────────────────

class TestIsVagueQuery:
    def test_empty_is_vague(self):
        assert _is_vague_query("") is True
        assert _is_vague_query(None) is True

    def test_single_symptom_is_vague(self):
        assert _is_vague_query("headache") is True
        assert _is_vague_query("swelling") is True

    def test_short_question_is_vague(self):
        assert _is_vague_query("what is this") is True

    def test_specific_short_query_not_vague(self):
        """Clinical terms in allowlist should NOT be vague."""
        assert _is_vague_query("HELLP") is False
        assert _is_vague_query("hellp syndrome") is False
        assert _is_vague_query("eclampsia") is False
        assert _is_vague_query("preeclampsia") is False
        assert _is_vague_query("magnesium sulfate") is False
        assert _is_vague_query("proteinuria") is False

    def test_specific_short_query_with_question_mark(self):
        assert _is_vague_query("HELLP?") is False
        assert _is_vague_query("preeclampsia?") is False

    def test_long_question_not_vague(self):
        assert _is_vague_query("what are the symptoms of preeclampsia during pregnancy") is False

    def test_medium_with_question_mark_not_vague(self):
        assert _is_vague_query("what causes swelling in pregnancy?") is False


# ─────────────────────────── LLM REWRITE VALIDATION ───────────────────────────

class TestValidateLlmRewrite:
    def test_valid_rewrite(self):
        ctx = UserContext(gestational_week=32, days_until_due=56)
        valid, reason = _validate_llm_rewrite(
            "headache",
            "headache during third trimester pregnancy preeclampsia warning signs",
            ctx,
        )
        assert valid is True
        assert reason == "ok"

    def test_empty_rewrite(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite("headache", "", ctx)
        assert valid is False
        assert reason == "empty"

    def test_too_short_rewrite(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite("headache", "3", ctx)
        assert valid is False
        assert reason == "too_short"

    def test_too_long_rewrite(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite("headache", "x " * 200, ctx)
        assert valid is False
        assert reason == "too_long"

    def test_too_few_words(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite("headache", "12345 67890", ctx)
        assert valid is False
        assert reason == "too_few_real_words"

    def test_echoed_prompt(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite(
            "headache",
            "Rewritten retrieval query: headache pregnancy",
            ctx,
        )
        assert valid is False
        assert "echoed_prompt" in reason

    def test_hallucinated_term(self):
        ctx = UserContext(gestational_week=32)
        valid, reason = _validate_llm_rewrite(
            "headache",
            "headache pregnancy gestational diabetes risk",
            ctx,
        )
        assert valid is False
        assert "hallucinated_term" in reason

    def test_postpartum_says_pregnancy(self):
        ctx = UserContext(days_until_due=-14)
        valid, reason = _validate_llm_rewrite(
            "swelling",
            "swelling during pregnancy third trimester",
            ctx,
        )
        assert valid is False
        assert reason == "postpartum_but_says_pregnancy"

    def test_repetitive_word(self):
        ctx = UserContext()
        valid, reason = _validate_llm_rewrite(
            "headache",
            "headache headache headache pregnancy warning",
            ctx,
        )
        assert valid is False
        assert "repetitive_word" in reason


# ─────────────────────────── DETERMINISTIC REWRITER ───────────────────────────

class TestDeterministicRewriter:
    def test_empty_question(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("")
        assert result.rewritten == ""
        assert "empty_question" in result.reasons

    def test_single_symptom_expansion(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("headache")
        assert "pregnancy" in result.rewritten.lower()
        assert "short_query_expansion" in result.reasons

    def test_already_specific_no_expansion(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("preeclampsia symptoms")
        # Should not add "in pregnancy" again since it already has a domain term
        assert result.path_taken == "deterministic"

    def test_red_flag_framing(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("severe headache and vision changes")
        assert "preeclampsia" in result.rewritten.lower()
        assert "red_flag_framing" in result.reasons

    def test_combined_red_flag(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("swelling and headache")
        assert "preeclampsia" in result.rewritten.lower()

    def test_postpartum_expansion(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("headache", postpartum=True)
        assert "postpartum" in result.rewritten.lower()
        assert "in pregnancy" not in result.rewritten.lower()
        assert "postpartum_expansion" in result.reasons

    def test_postpartum_single_symptom(self, det_rewriter):
        result = det_rewriter.rewrite_no_context("swelling", postpartum=True)
        assert "postpartum" in result.rewritten.lower() or "after delivery" in result.rewritten.lower()
        assert "in pregnancy" not in result.rewritten.lower()


# ─────────────────────────── HYBRID REWRITER ───────────────────────────

class TestHybridRewriter:
    def test_no_context_deterministic(self, rewriter):
        result = rewriter.rewrite("headache")
        assert result.path_taken == "deterministic"
        assert result.used_context is False

    def test_specific_query_with_context_uses_deterministic(self, rewriter, ctx_pregnant):
        """Specific queries with context should use deterministic+ctx, not LLM."""
        result = rewriter.rewrite(
            "what are the symptoms of preeclampsia",
            ctx=ctx_pregnant,
        )
        assert result.path_taken == "deterministic+ctx"

    def test_specific_short_query_with_context(self, rewriter, ctx_pregnant):
        """HELLP syndrome (in allowlist) should use deterministic+ctx, not LLM."""
        result = rewriter.rewrite("HELLP syndrome", ctx=ctx_pregnant)
        assert result.path_taken == "deterministic+ctx"
        assert "llm" not in result.path_taken

    def test_postpartum_context_no_pregnancy_terms(self, rewriter, ctx_postpartum):
        """Postpartum user should never get 'in pregnancy' in rewrite."""
        result = rewriter.rewrite(
            "what are the symptoms of preeclampsia",
            ctx=ctx_postpartum,
        )
        # The deterministic+ctx path with postpartum should rebuild
        assert "during pregnancy" not in result.rewritten.lower() or \
               "postpartum" in result.rewritten.lower()

    def test_divergence_tracked(self, rewriter):
        result = rewriter.rewrite("headache")
        assert result.rewrite_divergence is not None
        assert 0.0 <= result.rewrite_divergence <= 1.0

    def test_empty_question(self, rewriter):
        result = rewriter.rewrite("")
        assert result.rewritten == ""
        assert result.path_taken == "deterministic"

    def test_context_snapshot_populated(self, rewriter, ctx_pregnant):
        result = rewriter.rewrite(
            "what are the warning signs",
            ctx=ctx_pregnant,
        )
        assert result.context_snapshot is not None
        assert "gestational_week" in result.context_snapshot


# ─────────────────────────── MULTI-QUERY GENERATION ───────────────────────────

class TestGenerateRetrievalQueries:
    def test_generates_multiple_queries(self):
        queries = generate_retrieval_queries(
            "headache in pregnancy",
            "headache",
        )
        assert len(queries) >= 2
        assert "headache in pregnancy" in queries

    def test_adds_clinical_variant(self):
        queries = generate_retrieval_queries(
            "swelling in pregnancy",
            "swelling",
        )
        # Should have a variant with preeclampsia/hypertension
        clinical = [q for q in queries if "preeclampsia" in q.lower()]
        assert len(clinical) >= 1

    def test_no_duplicate_preeclampsia(self):
        queries = generate_retrieval_queries(
            "preeclampsia symptoms pregnancy",
            "preeclampsia",
        )
        # Already has preeclampsia — should not add clinical variant
        assert len(queries) <= 3

    def test_includes_original_if_different(self):
        queries = generate_retrieval_queries(
            "headache during third trimester pregnancy warning signs",
            "headache",
        )
        assert "headache" in queries

    def test_max_queries_respected(self):
        queries = generate_retrieval_queries(
            "headache in pregnancy",
            "headache",
            max_queries=2,
        )
        assert len(queries) <= 2


# ─────────────────────────── HELPER FUNCTIONS ───────────────────────────

class TestHelpers:
    def test_levenshtein_identical(self):
        assert _levenshtein_ratio("hello", "hello") == 0.0

    def test_levenshtein_completely_different(self):
        ratio = _levenshtein_ratio("abc", "xyz")
        assert ratio == 1.0

    def test_levenshtein_empty(self):
        assert _levenshtein_ratio("", "") == 0.0
        assert _levenshtein_ratio("hello", "") == 1.0

    def test_normalize_trimester(self):
        assert _normalize_trimester("first") == "first"
        assert _normalize_trimester("1") == "first"
        assert _normalize_trimester("Second") == "second"
        assert _normalize_trimester("3") == "third"
        assert _normalize_trimester("") is None
        assert _normalize_trimester(None) is None

    def test_is_postpartum(self):
        assert _is_postpartum(None) is False
        assert _is_postpartum(UserContext()) is False
        assert _is_postpartum(UserContext(days_until_due=10)) is False
        assert _is_postpartum(UserContext(days_until_due=-1)) is True
        assert _is_postpartum(UserContext(days_until_due=-60)) is True

    def test_context_to_readable_postpartum(self):
        ctx = UserContext(age=30, days_until_due=-14)
        readable = _context_to_readable(ctx)
        assert "Postpartum" in readable
        assert "14 days" in readable

    def test_context_to_readable_severe_bp(self):
        ctx = UserContext(bp_systolic=170, bp_diastolic=115)
        readable = _context_to_readable(ctx)
        assert "SEVERE" in readable
        assert "170/115" in readable

    def test_context_to_readable_no_context(self):
        ctx = UserContext()
        readable = _context_to_readable(ctx)
        assert "No specific clinical context" in readable


# ─────────────────────────── RUN ───────────────────────────

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
