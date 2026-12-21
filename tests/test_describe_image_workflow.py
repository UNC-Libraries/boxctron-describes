"""Unit tests for DescribeImageWorkflow, focused on the transcribe step."""
from pathlib import Path
from unittest.mock import Mock, call
import pytest

from app.config import Settings
from app.services.describe_image_workflow import DescribeImageWorkflow
from app.services.image_description_service import ImageDescriptionService
from app.services.image_normalizer import ImageNormalizer
from app.services.review_assessment_service import ReviewAssessmentService


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def settings():
    s = Settings()
    s.litellm_full_desc_model = "azure/gpt-4o"
    s.litellm_review_model = "azure/gpt-4o"
    s.litellm_transcribe_model = "gemini/gemini-1.5-pro"
    s.image_full_desc_max_dimension = 1600
    s.image_transcribe_max_dimension = 2240
    s.review_skip_threshold = None
    return s


@pytest.fixture
def mock_normalizer():
    normalizer = Mock(spec=ImageNormalizer)
    normalizer.normalize_image.return_value = "data:image/jpeg;base64,abc123"
    return normalizer


def _make_desc_result(text_present="NONE", legibility="N/A"):
    """Build a minimal full_desc_result dict."""
    return {
        "FULL_DESCRIPTION": "Test description",
        "ALT_TEXT": "Test alt text",
        "TRANSCRIPT": "Test transcript",
        "SAFETY_ASSESSMENT_FORM": {
            "people_visible": "NO",
            "demographics_described": "NO",
            "misidentification_risk_people": "LOW",
            "minors_present": "NO",
            "named_individuals_claimed": "NO",
            "violent_content": "NONE",
            "racial_violence_oppression": "NONE",
            "nudity": "NONE",
            "sexual_content": "NONE",
            "symbols_present": {"types": ["NONE"], "names": [], "misidentification_risk": "LOW"},
            "stereotyping_present": "NO",
            "atrocities": "NONE",
            "pii": "NONE",
            "text_characteristics": {
                "text_present": text_present,
                "text_type": "N/A",
                "legibility": legibility,
                "sensitivity": "N/A",
                "language": "N/A",
            },
            "image_quality": "UNIMPAIRED",
        },
        "SAFETY_ASSESSMENT_REASONING": "No concerns.",
    }


@pytest.mark.parametrize("impairment", ["NONE", "LOCALIZED", "EXTENSIVE"])
@pytest.mark.asyncio
async def test_impairment_preserved_without_changing_routing_or_score(
    settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service, impairment
):
    desc_result = _make_desc_result(text_present="SIGNIFICANT", legibility="CLEAR")
    desc_result["SAFETY_ASSESSMENT_FORM"]["text_characteristics"].update(
        text_type="HANDWRITTEN_CURSIVE", sensitivity="NONE", impairment=impairment
    )
    mock_desc_service.generate_description.return_value = desc_result
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    baseline = _make_desc_result(text_present="SIGNIFICANT", legibility="CLEAR")
    baseline["SAFETY_ASSESSMENT_FORM"]["text_characteristics"].update(text_type="HANDWRITTEN_CURSIVE", sensitivity="NONE")
    original_score = workflow._parse_safety_assessment(baseline).risk_score
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")
    assert result.model_dump()["safety_assessment"]["text_characteristics"]["impairment"] == impairment
    assert result.safety_assessment.risk_score == original_score
    assert mock_review_service.generate_review_assessment.call_args.args[2]["text_characteristics"]["impairment"] == impairment
    mock_transcribe_service.generate_description.assert_not_called()


@pytest.mark.asyncio
async def test_transcription_preserves_source_impairment_with_clear_final_legibility(
    settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    mock_desc_service.generate_description.return_value = _make_desc_result(text_present="SIGNIFICANT", legibility="PARTIALLY_CLEAR")
    final = _make_transcribe_result()
    final["SAFETY_ASSESSMENT_FORM"]["text_characteristics"]["impairment"] = "LOCALIZED"
    mock_transcribe_service.generate_description.return_value = final
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")
    assert result.safety_assessment.text_characteristics.impairment == "LOCALIZED"
    assert result.safety_assessment.text_characteristics.legibility == "CLEAR"
    assert result.safety_assessment.image_quality == "UNIMPAIRED"


def _make_transcribe_result():
    """Build a distinct full_desc_result dict for the transcribe pass."""
    result = _make_desc_result(text_present="SIGNIFICANT", legibility="CLEAR")
    result["TRANSCRIPT"] = "Transcribed text from second pass"
    result["FULL_DESCRIPTION"] = "Better description from transcribe model"
    return result


@pytest.fixture
def mock_desc_service():
    svc = Mock(spec=ImageDescriptionService)
    svc.model = "azure/gpt-4o"
    svc.generate_description.return_value = _make_desc_result()
    return svc


@pytest.fixture
def mock_transcribe_service():
    svc = Mock(spec=ImageDescriptionService)
    svc.model = "gemini/gemini-1.5-pro"
    svc.generate_description.return_value = _make_transcribe_result()
    return svc


@pytest.fixture
def mock_review_service():
    svc = Mock(spec=ReviewAssessmentService)
    svc.generate_review_assessment.return_value = {
        "biased_language": "NO",
        "stereotyping": "NO",
        "value_judgments": "NO",
        "contradictions_between_texts": "NO",
        "contradictions_within_description": "NO",
        "offensive_language": "NO",
        "inconsistent_demographics": "NO",
        "euphemistic_language": "NO",
        "people_first_language": "N/A",
        "unsupported_inferential_claims": "NO",
        "safety_assessment_consistency": "CONSISTENT",
        "concerns_for_review": [],
        "source_content_warnings": [],
    }
    return svc


def _build_workflow(settings, normalizer, desc_service, review_service, transcribe_service=None):
    return DescribeImageWorkflow(settings, normalizer, desc_service, review_service, transcribe_service)


# ---------------------------------------------------------------------------
# Transcribe step triggers correctly
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("legibility", ["PARTIALLY_CLEAR", "DIFFICULT", "ILLEGIBLE"])
@pytest.mark.asyncio
async def test_transcribe_step_runs_for_significant_difficult(
    legibility, settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    """Transcribe step runs when text_present=SIGNIFICANT and legibility is PARTIALLY_CLEAR, DIFFICULT, or ILLEGIBLE."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="SIGNIFICANT", legibility=legibility
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    mock_transcribe_service.generate_description.assert_called_once()
    mock_normalizer.normalize_image.assert_has_calls([
        call(Path("/tmp/img.jpg"), 1600),
        call(Path("/tmp/img.jpg"), 2240),
    ])

    assert result.steps["full_desc"].status == "superseded"
    assert result.steps["full_desc"].model == "azure/gpt-4o"
    assert result.steps["transcribe"].status == "success"
    assert result.steps["transcribe"].model == "gemini/gemini-1.5-pro"


@pytest.mark.asyncio
async def test_transcribe_result_replaces_first_pass(
    settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    """Result fields come from the transcribe pass, not the first pass."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="SIGNIFICANT", legibility="DIFFICULT"
    )
    mock_transcribe_service.generate_description.return_value = _make_transcribe_result()
    mock_desc_service.generate_description.return_value["SAFETY_ASSESSMENT_FORM"].update(
        people_visible="YES", human_face_prominence="INCIDENTAL", body_difference_context="NONE", pii="ROUTINE"
    )
    mock_transcribe_service.generate_description.return_value["SAFETY_ASSESSMENT_FORM"].update(
        people_visible="YES", human_face_prominence="SIGNIFICANT", body_difference_context="PRESENT", pii="HIGHLY_SENSITIVE"
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    assert result.transcript == "Transcribed text from second pass"
    assert result.full_description == "Better description from transcribe model"
    assert result.safety_assessment.human_face_prominence == "SIGNIFICANT"
    assert result.safety_assessment.body_difference_context == "PRESENT"
    assert mock_review_service.generate_review_assessment.call_args.args[2]["body_difference_context"] == "PRESENT"
    assert result.safety_assessment.pii == "HIGHLY_SENSITIVE"
    assert mock_review_service.generate_review_assessment.call_args.args[2]["pii"] == "HIGHLY_SENSITIVE"
    assert result.safety_assessment.transcript_statistics.legible_word_count == 5
    assert result.safety_assessment.transcript_statistics.illegible_segment_count == 0
    assert result.safety_assessment.full_description_transcript_statistics.legible_word_count == 2


@pytest.mark.parametrize("pii", ["NONE", "ROUTINE", "SENSITIVE", "HIGHLY_SENSITIVE"])
@pytest.mark.asyncio
async def test_pii_preserved_without_people_or_prominent_text(
    settings, mock_normalizer, mock_desc_service, mock_review_service, pii
):
    desc_result = _make_desc_result()
    desc_result["SAFETY_ASSESSMENT_FORM"]["pii"] = pii
    mock_desc_service.generate_description.return_value = desc_result
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)

    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    safety = result.model_dump()["safety_assessment"]
    assert safety["pii"] == pii
    assert safety["inconsistency_count"] == 0
    assert mock_review_service.generate_review_assessment.call_args.args[2]["pii"] == pii


@pytest.mark.parametrize("faces", ["NONE", "INCIDENTAL", "SIGNIFICANT"])
def test_face_prominence_preserved_in_response(
    settings, mock_normalizer, mock_desc_service, mock_review_service, faces
):
    desc_result = _make_desc_result()
    desc_result["SAFETY_ASSESSMENT_FORM"].update(people_visible="YES", human_face_prominence=faces)
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    assessment = workflow._parse_safety_assessment(desc_result)
    assert assessment.model_dump()["human_face_prominence"] == faces
    assert assessment.inconsistency_count == 0
    assert assessment.risk_score > 0


@pytest.mark.parametrize("body", ["NONE", "PRESENT"])
@pytest.mark.asyncio
async def test_body_context_preserved_in_response_and_review(
    settings, mock_normalizer, mock_desc_service, mock_review_service, body
):
    desc_result = _make_desc_result()
    desc_result["SAFETY_ASSESSMENT_FORM"].update(people_visible="YES", body_difference_context=body)
    mock_desc_service.generate_description.return_value = desc_result
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)

    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    assert result.model_dump()["safety_assessment"]["body_difference_context"] == body
    assert result.safety_assessment.inconsistency_count == 0
    assert mock_review_service.generate_review_assessment.call_args.args[2]["body_difference_context"] == body
    assert result.review_assessment.biased_language == "NO"
    assert result.review_assessment.source_content_warnings == []
    assert result.review_assessment.risk_score == 0


def test_omitted_body_context_defaults_in_response(
    settings, mock_normalizer, mock_desc_service, mock_review_service
):
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    assessment = workflow._parse_safety_assessment(_make_desc_result())
    assert assessment.model_dump()["body_difference_context"] == "NONE"


@pytest.mark.parametrize("people", ["NO", "UNKNOWN"])
def test_inconsistent_body_context_preserved_and_counted(
    settings, mock_normalizer, mock_desc_service, mock_review_service, people
):
    desc_result = _make_desc_result()
    desc_result["SAFETY_ASSESSMENT_FORM"].update(people_visible=people, body_difference_context="PRESENT")
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    assessment = workflow._parse_safety_assessment(desc_result)
    assert assessment.body_difference_context == "PRESENT"
    assert assessment.inconsistency_count == 1
    mock_desc_service.generate_description.assert_not_called()


@pytest.mark.parametrize("people", ["NO", "UNKNOWN"])
@pytest.mark.parametrize("faces", ["INCIDENTAL", "SIGNIFICANT"])
def test_inconsistent_faces_preserved_and_counted(
    settings, mock_normalizer, mock_desc_service, mock_review_service, people, faces
):
    desc_result = _make_desc_result()
    desc_result["SAFETY_ASSESSMENT_FORM"].update(people_visible=people, human_face_prominence=faces)
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    assessment = workflow._parse_safety_assessment(desc_result)
    assert assessment.human_face_prominence == faces
    assert assessment.inconsistency_count == 1
    mock_desc_service.generate_description.assert_not_called()


@pytest.mark.parametrize(
    ("transcript", "expected_word_count", "expected_character_count", "expected_marker_count", "expected_ratio"),
    [
        ("In principio [illegible] erat", 3, 15, 1, 0.25),
        ("[ILLEGIBLE]", 0, 0, 1, 1.0),
        ("", 0, 0, 0, None),
    ],
)
@pytest.mark.asyncio
async def test_transcript_statistics_are_calculated_from_final_transcript(
    transcript,
    expected_word_count,
    expected_character_count,
    expected_marker_count,
    expected_ratio,
    settings,
    mock_normalizer,
    mock_desc_service,
    mock_review_service,
):
    """Transcript statistics are deterministic and do not depend on model quality labels."""
    description_result = _make_desc_result()
    description_result["TRANSCRIPT"] = transcript
    mock_desc_service.generate_description.return_value = description_result

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    statistics = result.safety_assessment.transcript_statistics
    assert statistics.legible_word_count == expected_word_count
    assert statistics.legible_character_count == expected_character_count
    assert statistics.illegible_segment_count == expected_marker_count
    assert statistics.illegible_segment_ratio == expected_ratio
    assert result.safety_assessment.full_description_transcript_statistics is None


# ---------------------------------------------------------------------------
# Transcribe step does NOT trigger
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_transcribe_step_skipped_when_no_transcribe_service(
    settings, mock_normalizer, mock_desc_service, mock_review_service
):
    """Transcribe step is absent when no transcribe_service is provided."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="SIGNIFICANT", legibility="DIFFICULT"
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, transcribe_service=None)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    assert result.steps["full_desc"].status == "success"
    assert "transcribe" not in result.steps


@pytest.mark.asyncio
async def test_transcribe_step_skipped_when_text_not_significant(
    settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    """Transcribe step is absent when text_present is INCIDENTAL (not SIGNIFICANT)."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="INCIDENTAL", legibility="DIFFICULT"
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    mock_transcribe_service.generate_description.assert_not_called()
    assert result.steps["full_desc"].status == "success"
    assert "transcribe" not in result.steps


@pytest.mark.asyncio
async def test_transcribe_step_skipped_when_text_is_none(
    settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    """Transcribe step is absent when there is no text."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="NONE", legibility="N/A"
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    mock_transcribe_service.generate_description.assert_not_called()
    assert "transcribe" not in result.steps


@pytest.mark.parametrize("legibility", ["CLEAR", "N/A"])
@pytest.mark.asyncio
async def test_transcribe_step_skipped_when_legibility_is_clear(
    legibility, settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service
):
    """Transcribe step is absent when text is SIGNIFICANT but legibility is CLEAR or N/A."""
    mock_desc_service.generate_description.return_value = _make_desc_result(
        text_present="SIGNIFICANT", legibility=legibility
    )

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service, mock_transcribe_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    mock_transcribe_service.generate_description.assert_not_called()
    assert result.steps["full_desc"].status == "success"
    assert "transcribe" not in result.steps


# ---------------------------------------------------------------------------
# Normal path (no transcribe) produces a single full_desc step
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_normal_path_has_single_full_desc_step(
    settings, mock_normalizer, mock_desc_service, mock_review_service
):
    """Without transcribe, steps has exactly one full_desc entry with status success."""
    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    assert result.steps["full_desc"].status == "success"
    assert result.steps["full_desc"].model == "azure/gpt-4o"
    assert "transcribe" not in result.steps
    mock_normalizer.normalize_image.assert_called_once_with(Path("/tmp/img.jpg"), 1600)

# ---------------------------------------------------------------------------
# Ensure score normalized correctly when the review step is skipped
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_skipped_review_contributes_zero_to_overall_risk_score(
    settings, mock_normalizer, mock_desc_service, mock_review_service
):
    """A skipped review is included as a zero when calculating the overall score."""
    settings.review_skip_threshold = 100
    description_result = _make_desc_result()
    description_result["SAFETY_ASSESSMENT_FORM"]["people_visible"] = "YES"
    mock_desc_service.generate_description.return_value = description_result

    workflow = _build_workflow(settings, mock_normalizer, mock_desc_service, mock_review_service)
    result = await workflow.process_image(Path("/tmp/img.jpg"), "img.jpg", "image/jpeg")

    assert result.safety_assessment.risk_score > 0
    assert result.review_assessment is None
    assert result.steps["review"].status == "skipped"
    assert result.overall_risk_score == round(result.safety_assessment.risk_score / 2)
    mock_review_service.generate_review_assessment.assert_not_called()
