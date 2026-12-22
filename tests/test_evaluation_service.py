"""Tests for the baseline evaluation LiteLLM service."""
import json
from unittest.mock import Mock, patch

import pytest

from app.config import Settings
from app.services.evaluation_service import EvaluationService


def build_settings() -> Mock:
    settings = Mock(spec=Settings)
    settings.litellm_evaluation_model = "azure/gpt-4o"
    settings.litellm_evaluation_base_model = None
    settings.litellm_evaluation_api_base = None
    settings.litellm_evaluation_api_key = None
    settings.litellm_evaluation_temperature = 0.3
    settings.litellm_evaluation_max_tokens = 1000
    settings.litellm_evaluation_reasoning_effort = None
    settings.litellm_num_retries = 3
    return settings


def mock_response(content: str) -> Mock:
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    response.usage = Mock()
    return response


@pytest.mark.parametrize("context", [None, "", "Reference information\n---\nwork:\n  title: Little Carl\n"])
@patch("app.services.evaluation_service.completion")
def test_compare_results_returns_structured_assessment(mock_completion, context):
    mock_completion.return_value = mock_response(
        json.dumps(
            {
                "summary": "The generated description matches the baseline.",
                "regressions": [],
                "notable_differences": [],
                "verdict": "MATCHES_BASELINE",
            }
        )
    )
    service = EvaluationService(build_settings())

    result = service.compare_results(
        {"full_description": "Baseline", "alt_text": "Baseline", "transcript": "", "safety_assessment": {}},
        {"full_description": "Generated", "alt_text": "Generated", "transcript": "", "safety_assessment": {}},
        context=context,
    )

    assert result["verdict"] == "MATCHES_BASELINE"
    call_args = mock_completion.call_args.kwargs
    assert call_args["model"] == "azure/gpt-4o"
    assert "response_format" in call_args
    assert "BASELINE_RESULT:" in call_args["messages"][1]["content"]
    assert "GENERATED_RESULT:" in call_args["messages"][1]["content"]
    message = call_args["messages"][1]["content"]
    if context:
        assert message.endswith(f"\n\nREFERENCE_CONTEXT:\n{context}")
    else:
        assert "\n\nREFERENCE_CONTEXT:\n" not in message


@patch("app.services.evaluation_service.completion")
def test_generate_overall_assessment_returns_model_text(mock_completion):
    mock_completion.return_value = mock_response("The results are broadly equivalent.")
    service = EvaluationService(build_settings())

    result = service.generate_overall_assessment(
        [{"filename": "image.jpg", "verdict": "MATCHES_BASELINE"}]
    )

    assert result == "The results are broadly equivalent."
    call_args = mock_completion.call_args.kwargs
    assert "response_format" not in call_args
    assert '"filename": "image.jpg"' in call_args["messages"][1]["content"]


def test_completion_params_passes_configured_api_base():
    settings = build_settings()
    settings.litellm_evaluation_api_base = "https://litellm.example"

    params = EvaluationService(settings)._completion_params([])

    assert params["api_base"] == "https://litellm.example"


def test_completion_params_passes_configured_api_key():
    settings = build_settings()
    settings.litellm_evaluation_api_key = "custom-key"

    params = EvaluationService(settings)._completion_params([])

    assert params["api_key"] == "custom-key"


def test_comparison_prompt_excludes_derived_statistics_and_unchanged_content():
    prompt = EvaluationService(build_settings()).comparison_prompt

    assert "transcript_statistics" in prompt
    assert "never list facts that are the same" in prompt
    assert "full_description: a detailed account" in prompt
    assert "Do not repeat an issue already" in prompt
    assert "ignore non-semantic formatting differences" in prompt


def test_comparison_prompt_distinguishes_context_support_from_visual_verification():
    prompt = EvaluationService(build_settings()).comparison_prompt

    assert "Context-supported statements must not be labeled unsupported" in prompt
    assert "do not automatically prefer it over the baseline" in prompt
    assert "neutral evidence conflict in notable_differences" in prompt
    assert "A caption mentioning children does not establish" in prompt
    assert "Do not treat metadata text as proof of a verbatim image transcription" in prompt
    assert "do not rewrite uncertainty as a definitive assertion" in prompt


def test_overall_prompt_preserves_evidence_conflicts():
    prompt = EvaluationService(build_settings()).overall_prompt

    assert "unresolved baseline/metadata conflicts" in prompt
    assert "context-supported additions as hallucinations" in prompt


def test_comparison_schema_excludes_improvements_and_mixed_verdict():
    schema = EvaluationService._comparison_response_format()["json_schema"]["schema"]

    assert "improvements" not in schema["properties"]
    assert "improvements" not in schema["required"]
    assert "MIXED" not in schema["properties"]["verdict"]["enum"]


def test_validate_comparison_rejects_legacy_mixed_verdict():
    with pytest.raises(ValueError, match="Invalid verdict"):
        EvaluationService._validate_comparison({
            "summary": "Mixed result",
            "regressions": ["Changed primary action"],
            "notable_differences": [],
            "verdict": "MIXED",
        })


def test_comparison_prompt_describes_notable_changes_without_ranking_gains():
    service = EvaluationService(build_settings())

    assert "improvements" not in service.comparison_prompt
    assert "MIXED" not in service.comparison_prompt
    assert "without judging them as better or worse" in service.comparison_prompt
    assert "do not\n  offset a regression against a perceived benefit" in service.comparison_prompt
    assert "without treating them as improvements" in service.overall_prompt
