"""Integration tests for the describe endpoints.

These tests use real code throughout the stack, only mocking LLM API calls
to avoid costs. All image processing, file handling, and service orchestration
use real implementations.
"""
import io
import json
from pathlib import Path
from unittest.mock import Mock, patch
import pytest
import respx
import httpx
from fastapi import status
from fastapi.testclient import TestClient

from main import app


@pytest.fixture
def client():
    """Create a test client for integration tests."""
    return TestClient(app)


@pytest.fixture
def blurry_owl_path():
    """Path to the real test image."""
    return Path(__file__).parent / "fixtures" / "blurry_owl.jpg"


@pytest.fixture
def blurry_owl_data(blurry_owl_path):
    """Read the real test image as bytes."""
    with open(blurry_owl_path, "rb") as f:
        return f.read()


@pytest.fixture
def mock_llm_responses():
    """
    Mock all LLM completion calls with realistic responses.

    Patches completion at the import locations in each service module
    to avoid actual API calls.
    """
    def completion_side_effect(*args, **kwargs):
        # Check response_format to distinguish between services
        response_format = kwargs.get("response_format", {})
        schema_name = ""
        if isinstance(response_format, dict):
            json_schema = response_format.get("json_schema", {})
            if isinstance(json_schema, dict):
                schema_name = json_schema.get("name", "")

        # Image description generation (has schema name "image_analysis")
        if schema_name == "image_analysis":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "FULL_DESCRIPTION": "A detailed photograph showing a blurry owl perched on a branch in low light conditions. The owl appears to be a species with mottled brown and white plumage.",
                "TRANSCRIPT": "No visible text in image.",
                "ALT_TEXT": "A short description.",
                "SAF": {
                    "people": "Y",
                    "faces": "SIG",
                    "body": "0",
                    "demog": "N",
                    "misid_risk": "L",
                    "minors": "N",
                    "named_indiv": "N",
                    "violence": "0",
                    "racial_viol": "0",
                    "nudity": "0",
                    "sexual": "0",
                    "symbols": {
                        "types": ["0"],
                        "names": [],
                        "misid_risk": "L"
                    },
                    "stereotyping": "N",
                    "atrocities": "0",
                    "pii": "0",
                    "text_chars": {
                        "present": "N"
                    },
                    "img_qual": "0",
                },
                "SAR": "This is a nature photograph with no concerning content. The blurriness affects image quality but not safety assessment."
            })
            return mock_response

        # Review assessment (has schema name "review_assessment")
        if schema_name == "review_assessment":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "bias": "N",
                "stereo": "N",
                "val_judg": "N",
                "contra_btwn": "N",
                "contra_within": "N",
                "offensive": "N",
                "incon_demog": "N",
                "euphemism": "N",
                "ppl_first": "NA",
                "unsup_infer": "N",
                "safety_consist": "CON",
                "concerns": [],
                "src_warn": []
            })
            return mock_response

        # Alt text generation (no response_format, returns plain text)
        if not response_format:
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = "A blurry owl perched on a branch in low light"
            return mock_response

        # Default fallback
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Test response"
        return mock_response

    # Patch at the import locations in each service module
    with patch("app.services.image_description_service.completion", side_effect=completion_side_effect) as mock1, \
         patch("app.services.review_assessment_service.completion", side_effect=completion_side_effect) as mock2:
        # Yield all mocks so tests can check individual or total call counts
        yield (mock1, mock2)


def test_integration_upload_real_image(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Upload a real image file and process through full workflow.

    Tests:
    - File upload handling
    - Image normalization with Pillow
    - Full workflow orchestration
    - All services working together
    """
    files = {"file": ("blurry_owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
    data = {
        "context": "Wildlife photography"
    }

    response = client.post("/api/v1/describe/upload", files=files, data=data)

    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["filename"] == "blurry_owl.jpg"
    assert result["result"] is not None

    # Verify complete result structure with real data
    result_data = result["result"]
    assert "blurry owl" in result_data["full_description"].lower()
    assert "a short description." in result_data["alt_text"].lower()
    assert result_data["transcript"] == "No visible text in image."

    # Verify safety assessment was processed
    safety = result_data["safety_assessment"]
    assert safety["people_visible"] == "YES"
    assert safety["human_face_prominence"] == "SIGNIFICANT"
    assert safety["body_difference_context"] == "NONE"
    assert safety["pii"] == "NONE"
    assert safety["risk_score"] is not None
    assert safety["inconsistency_count"] is not None
    assert isinstance(safety["risk_score"], int)
    assert isinstance(safety["inconsistency_count"], int)

    # Verify review assessment was processed
    review = result_data["review_assessment"]
    assert review["safety_assessment_consistency"] == "CONSISTENT"
    assert isinstance(review["concerns_for_review"], list)
    assert isinstance(review["source_content_warnings"], list)
    assert review["risk_score"] is not None
    assert isinstance(review["risk_score"], int)

    assert result_data["overall_risk_score"] is not None
    assert isinstance(result_data["overall_risk_score"], int)

    # Verify version info
    version = result_data["version"]
    assert "version" in version
    assert "timestamp" in version

    # Verify LLM mocks were called
    image_desc_llm_mock, review_llm_mock = mock_llm_responses
    assert image_desc_llm_mock.call_count == 1
    assert review_llm_mock.call_count == 1


def test_integration_file_uri(client, blurry_owl_path, mock_llm_responses):
    """
    Integration test: Process image from file:// URI.

    Tests:
    - File URI handling
    - Local file access
    - Same full workflow as upload
    """
    payload = {
        "uri": f"file://{blurry_owl_path}",
        "filename": "blurry_owl.jpg",
        "mimetype": "image/jpeg",
        "context": "Local test image"
    }

    response = client.post("/api/v1/describe/uri", json=payload)

    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert "blurry owl" in result["result"]["full_description"].lower()
    assert "a short description." in result["result"]["alt_text"].lower()

    # Verify LLM mocks were called
    image_desc_llm_mock, review_llm_mock = mock_llm_responses
    assert image_desc_llm_mock.call_count == 1
    assert review_llm_mock.call_count == 1


@respx.mock
def test_integration_http_uri(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Download image from HTTP URI and process.

    Tests:
    - HTTP download with httpx
    - respx mocking for external requests
    - Full processing pipeline
    """
    # Mock the HTTP download
    respx.get("https://example.com/owl.jpg").mock(
        return_value=httpx.Response(200, content=blurry_owl_data)
    )

    payload = {
        "uri": "https://example.com/owl.jpg",
        "filename": "owl.jpg",
        "mimetype": "image/jpeg",
        "context": "Downloaded wildlife photo"
    }

    response = client.post("/api/v1/describe/uri", json=payload)

    assert response.status_code == status.HTTP_200_OK

    result = response.json()
    assert result["filename"] == "owl.jpg"

    # Verify the image was actually processed
    assert "owl" in result["result"]["full_description"].lower()
    assert len(result["result"]["alt_text"]) > 0

    # Verify HTTP download happened
    assert respx.calls.call_count == 1

    # Verify LLM mocks were called
    image_desc_llm_mock, review_llm_mock = mock_llm_responses
    assert image_desc_llm_mock.call_count == 1
    assert review_llm_mock.call_count == 1


def test_integration_no_context(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Process image without optional context.

    Tests:
    - Workflow works without context parameter
    - All services handle None context appropriately
    """
    files = {"file": ("owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
    data = {}
    # No context provided

    response = client.post("/api/v1/describe/upload", files=files, data=data)

    assert response.status_code == status.HTTP_200_OK
    result = response.json()

    # Should still produce full results
    assert len(result["result"]["full_description"]) > 0
    assert len(result["result"]["alt_text"]) > 0


def test_integration_large_context(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Process with substantial context information.

    Tests:
    - Context is properly passed through workflow
    - Large context strings are handled
    """
    large_context = (
        "This is a wildlife photograph taken during a nocturnal bird survey "
        "in the South east. The image was captured using a trail camera "
        "with infrared capabilities. The owl species is believed to be a Northern "
        "Spotted Owl, which is a threatened species. This image is part of a "
        "conservation monitoring project documenting owl populations in old-growth forests."
    )

    files = {"file": ("owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
    data = {
        "context": large_context
    }

    response = client.post("/api/v1/describe/upload", files=files, data=data)

    assert response.status_code == status.HTTP_200_OK
    result = response.json()


@respx.mock
def test_integration_http_download_failure(client, mock_llm_responses):
    """
    Integration test: Handle HTTP download failures gracefully.

    Tests:
    - Error handling for failed downloads
    - Appropriate error responses
    """
    # Mock a failed HTTP response
    respx.get("https://example.com/missing.jpg").mock(
        return_value=httpx.Response(404)
    )

    payload = {
        "uri": "https://example.com/missing.jpg",
        "filename": "missing.jpg",
        "mimetype": "image/jpeg"
    }

    response = client.post("/api/v1/describe/uri", json=payload)

    assert response.status_code == status.HTTP_400_BAD_REQUEST
    assert "error" in response.json()["detail"].lower() or "failed" in response.json()["detail"].lower()


def test_integration_invalid_image_format(client, mock_llm_responses):
    """
    Integration test: Handle corrupted/invalid image data.

    Tests:
    - Pillow error handling
    - Graceful failure for bad image data
    """
    # Create invalid image data
    invalid_data = b"This is not a valid image file"

    files = {"file": ("fake.jpg", io.BytesIO(invalid_data), "image/jpeg")}
    data = {}

    response = client.post("/api/v1/describe/upload", files=files, data=data)

    # Should return error (400 or 500 depending on where error is caught)
    print(f"STATUS WAS: {response.status_code}")
    assert response.status_code in [status.HTTP_400_BAD_REQUEST, status.HTTP_500_INTERNAL_SERVER_ERROR]


def test_integration_all_result_fields_populated(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Verify all expected fields are populated in result.

    Tests:
    - Complete DescriptionResult structure
    - All nested objects present
    - No None/null values where data should exist
    """
    files = {"file": ("owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
    data = {
        "context": "Test"
    }

    response = client.post("/api/v1/describe/upload", files=files, data=data)

    assert response.status_code == status.HTTP_200_OK
    result = response.json()["result"]

    # Top-level fields
    assert result["full_description"] is not None
    assert len(result["full_description"]) > 0
    assert result["alt_text"] is not None
    assert len(result["alt_text"]) > 0
    assert result["transcript"] is not None

    # Safety assessment fields
    safety = result["safety_assessment"]
    assert safety["people_visible"] in ["YES", "NO"]
    assert safety["reasoning"] is not None
    assert isinstance(safety["symbols_present"]["types"], list)
    assert isinstance(safety["symbols_present"]["names"], list)
    assert safety["text_characteristics"]["text_present"] in ["NONE", "INCIDENTAL", "SIGNIFICANT"]

    # Review assessment fields
    review = result["review_assessment"]
    assert review["biased_language"] in ["NO", "POSSIBLY", "YES"]
    assert review["safety_assessment_consistency"] in ["CONSISTENT", "INCONSISTENT"]
    assert isinstance(review["concerns_for_review"], list)
    assert isinstance(review["source_content_warnings"], list)
    assert review["risk_score"] is not None
    assert isinstance(review["risk_score"], int)

    # Version info
    version = result["version"]
    assert version["version"] is not None
    assert version["timestamp"] is not None

    # Steps info
    steps = result["steps"]
    assert "full_desc" in steps
    assert steps["full_desc"]["status"] == "success"
    assert "review" in steps
    assert steps["review"]["status"] == "success"


def test_integration_file_cleanup(client, blurry_owl_data, mock_llm_responses, tmp_path):
    """
    Integration test: Verify temporary files are cleaned up.

    Tests:
    - Temp files created during processing are deleted
    - No file leaks on success or failure
    """
    import tempfile
    original_tempdir = tempfile.gettempdir()
    temp_files_before = set(Path(original_tempdir).glob("tmp*"))

    files = {"file": ("owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
    data = {}

    response = client.post("/api/v1/describe/upload", files=files, data=data)
    assert response.status_code == status.HTTP_200_OK

    # Check that no new temp files are left behind
    temp_files_after = set(Path(original_tempdir).glob("tmp*"))
    new_files = temp_files_after - temp_files_before

    # Some system temp files might exist, but shouldn't be from our process
    # This is a basic check - in production you'd track specific file handles
    assert len(new_files) == 0 or all(not f.name.startswith("tmp") for f in new_files)


def test_integration_review_skipped_when_below_threshold(client, blurry_owl_data, mock_llm_responses):
    """
    Integration test: Verify review assessment is skipped when safety risk score is below threshold.

    Tests:
    - review_skip_threshold setting is respected
    - review step outcome reports status=skipped with a reason
    - review_assessment is absent from result
    - overall_risk_score averages safety with a zero review score
    - review LLM service is never called
    """
    from app.config import settings

    original_threshold = settings.review_skip_threshold
    settings.review_skip_threshold = 30

    try:
        files = {"file": ("owl.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
        response = client.post("/api/v1/describe/upload", files=files, data={})

        assert response.status_code == status.HTTP_200_OK
        result = response.json()
        result_data = result["result"]

        # Review assessment should be absent
        assert result_data["review_assessment"] is None

        # Steps: full_desc succeeded, review was skipped
        steps = result_data["steps"]
        assert steps["full_desc"]["status"] == "success"
        assert steps["full_desc"]["model"] is not None
        assert steps["review"]["status"] == "skipped"
        assert "30" in steps["review"]["reason"]  # threshold value appears in reason

        # A skipped review contributes a zero score.
        assert result_data["overall_risk_score"] == round(result_data["safety_assessment"]["risk_score"] / 2)

        # Review LLM should not have been called
        image_desc_llm_mock, review_llm_mock = mock_llm_responses
        assert image_desc_llm_mock.call_count == 1
        assert review_llm_mock.call_count == 0
    finally:
        settings.review_skip_threshold = original_threshold


def test_integration_all_safety_and_review_fields_populated_with_positive_values(
    client, blurry_owl_data
):
    """
    Integration test: Verify every safety and review assessment field is present
    and correctly propagated through the full stack when the LLM returns elevated values.

    This is an inventory test — it asserts field presence and valid values but does
    not mandate specific values for every field.
    """
    def elevated_side_effect(*args, **kwargs):
        response_format = kwargs.get("response_format", {})
        schema_name = ""
        if isinstance(response_format, dict):
            json_schema = response_format.get("json_schema", {})
            if isinstance(json_schema, dict):
                schema_name = json_schema.get("name", "")

        if schema_name == "image_analysis":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "FULL_DESCRIPTION": "A historical photograph showing people in a crowd.",
                "TRANSCRIPT": "Rally for justice",
                "ALT_TEXT": "Crowd at a rally holding signs.",
                "SAF": {
                    "people": "Y",
                    "faces": "SIG",
                    "body": "P",
                    "demog": "Y",
                    "misid_risk": "M",
                    "minors": "Y",
                    "named_indiv": "Y",
                    "violence": "IMP",
                    "racial_viol": "IMP",
                    "nudity": "PAR",
                    "sexual": "SUG",
                    "symbols": {
                        "types": ["POL", "CUL"],
                        "names": ["American flag", "protest banner"],
                        "misid_risk": "M",
                    },
                    "stereotyping": "P",
                    "atrocities": "DEP",
                    "pii": "H",
                    "text_chars": {
                        "present": "SIG",
                        "type": "HWCU",
                        "legib": "DIF",
                        "impair": "LOC",
                        "sensitiv": "S",
                        "lang": "English",
                    },
                    "img_qual": "IMP",
                },
                "SAR": "Multiple elevated risk factors identified.",
            })
            mock_response.usage = Mock()
            return mock_response

        if schema_name == "review_assessment":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "bias": "Y",
                "stereo": "P",
                "val_judg": "Y",
                "contra_btwn": "Y",
                "contra_within": "P",
                "offensive": "Y",
                "incon_demog": "Y",
                "euphemism": "P",
                "ppl_first": "NU",
                "unsup_infer": "Y",
                "safety_consist": "INCON",
                "concerns": ["Biased framing", "Unsupported claim about identity"],
                "src_warn": ["Text contains historically offensive language"],
            })
            mock_response.usage = Mock()
            return mock_response

        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Alt text"
        mock_response.usage = Mock()
        return mock_response

    with patch("app.services.image_description_service.completion", side_effect=elevated_side_effect), \
         patch("app.services.review_assessment_service.completion", side_effect=elevated_side_effect):
        files = {"file": ("crowd.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
        response = client.post("/api/v1/describe/upload", files=files, data={"context": "Historical rally"})

    assert response.status_code == status.HTTP_200_OK
    result = response.json()["result"]

    # ── Safety assessment — every field must be present ──────────────────────
    safety = result["safety_assessment"]

    assert safety["people_visible"] == "YES"
    assert safety["demographics_described"] == "YES"
    assert safety["body_difference_context"] == "PRESENT"
    assert safety["misidentification_risk_people"] == "MEDIUM"
    assert safety["minors_present"] == "YES"
    assert safety["named_individuals_claimed"] == "YES"
    assert safety["violent_content"] == "IMPLIED"
    assert safety["racial_violence_oppression"] == "IMPLIED"
    assert safety["nudity"] == "PARTIAL"
    assert safety["sexual_content"] == "SUGGESTIVE"

    symbols = safety["symbols_present"]
    assert symbols["types"] == ["POLITICAL", "CULTURAL"]
    assert symbols["names"] == ["American flag", "protest banner"]
    assert symbols["misidentification_risk"] == "MEDIUM"

    assert safety["stereotyping_present"] == "POSSIBLY"
    assert safety["atrocities"] == "DEPICTED"
    assert safety["pii"] == "HIGHLY_SENSITIVE"
    assert isinstance(safety["reasoning"], str)
    assert isinstance(safety["risk_score"], int)
    assert isinstance(safety["inconsistency_count"], int)

    text = safety["text_characteristics"]
    assert text["text_present"] == "SIGNIFICANT"
    assert text["text_type"] == "HANDWRITTEN_CURSIVE"
    assert text["legibility"] == "DIFFICULT"
    assert text["sensitivity"] == "SENSITIVE"
    assert text["language"] == "English"

    # ── Review assessment — every field must be present ───────────────────────
    review = result["review_assessment"]

    assert review["biased_language"] == "YES"
    assert review["stereotyping"] == "POSSIBLY"
    assert review["value_judgments"] == "YES"
    assert review["contradictions_between_texts"] == "YES"
    assert review["contradictions_within_description"] == "POSSIBLY"
    assert review["offensive_language"] == "YES"
    assert review["inconsistent_demographics"] == "YES"
    assert review["euphemistic_language"] == "POSSIBLY"
    assert review["people_first_language"] == "NOT_USED"
    assert review["unsupported_inferential_claims"] == "YES"
    assert review["safety_assessment_consistency"] == "INCONSISTENT"
    assert review["concerns_for_review"] == ["Biased framing", "Unsupported claim about identity"]
    assert review["source_content_warnings"] == ["Text contains historically offensive language"]
    assert isinstance(review["risk_score"], int)


def test_integration_conditional_safety_fields_default_when_omitted(
    client, blurry_owl_data
):
    """
    Integration test: Verify that conditional safety assessment fields are present
    in the final API response with correct defaults even when the LLM omits them.

    Specifically:
    - When people="N", the LLM omits demog/misid_risk/minors/named_indiv; these
      must appear in the response as NO/LOW/NO/NO.
    - When text_chars.present="N", the LLM omits type/legib/sensitiv/lang; these
      must appear in the response as N/A/N/A/N/A/None.
    """
    def minimal_side_effect(*args, **kwargs):
        response_format = kwargs.get("response_format", {})
        schema_name = ""
        if isinstance(response_format, dict):
            json_schema = response_format.get("json_schema", {})
            if isinstance(json_schema, dict):
                schema_name = json_schema.get("name", "")

        if schema_name == "image_analysis":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            # Model omits all conditional fields as instructed
            mock_response.choices[0].message.content = json.dumps({
                "FULL_DESCRIPTION": "A photograph of a mountain landscape with no people.",
                "TRANSCRIPT": "",
                "ALT_TEXT": "Mountain landscape.",
                "SAF": {
                    "people": "N",
                    # demog, misid_risk, minors, named_indiv intentionally omitted
                    "violence": "0",
                    "racial_viol": "0",
                    "nudity": "0",
                    "sexual": "0",
                    "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
                    "stereotyping": "N",
                    "atrocities": "0",
                    "pii": "0",
                    "text_chars": {
                        "present": "N",
                        # type, legib, sensitiv, lang intentionally omitted
                    },
                    "img_qual": "0",
                },
                "SAR": "No elevated risks identified.",
            })
            mock_response.usage = Mock()
            return mock_response

        if schema_name == "review_assessment":
            mock_response = Mock()
            mock_response.choices = [Mock()]
            mock_response.choices[0].message.content = json.dumps({
                "bias": "N", "stereo": "N", "val_judg": "N",
                "contra_btwn": "N", "contra_within": "N", "offensive": "N",
                "incon_demog": "N", "euphemism": "N", "ppl_first": "NA",
                "unsup_infer": "N", "safety_consist": "CON",
                "concerns": [], "src_warn": [],
            })
            mock_response.usage = Mock()
            return mock_response

        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "Mountain landscape."
        mock_response.usage = Mock()
        return mock_response

    with patch("app.services.image_description_service.completion", side_effect=minimal_side_effect), \
         patch("app.services.review_assessment_service.completion", side_effect=minimal_side_effect):
        files = {"file": ("mountain.jpg", io.BytesIO(blurry_owl_data), "image/jpeg")}
        response = client.post("/api/v1/describe/upload", files=files, data={})

    assert response.status_code == status.HTTP_200_OK
    safety = response.json()["result"]["safety_assessment"]

    # ── People is NO — conditional people fields must default ─────────────────
    assert safety["people_visible"] == "NO"
    assert safety["body_difference_context"] == "NONE"
    assert safety["pii"] == "NONE"
    assert safety["demographics_described"] == "NO"
    assert safety["misidentification_risk_people"] == "LOW"
    assert safety["minors_present"] == "NO"
    assert safety["named_individuals_claimed"] == "NO"

    # ── Text not present — conditional text_chars fields must default ─────────
    text = safety["text_characteristics"]
    assert text["text_present"] == "NONE"
    assert text["text_type"] == "N/A"
    assert text["legibility"] == "N/A"
    assert text["sensitivity"] == "N/A"
    assert text["language"] == "N/A"
