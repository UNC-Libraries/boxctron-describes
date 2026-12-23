"""Tests for ImageDescriptionService."""
import json
import logging
from pathlib import Path
from unittest.mock import Mock, patch
import pytest

from app.services.image_description_service import ImageDescriptionService
from app.config import Settings


@pytest.fixture
def mock_settings():
    """Create mock settings for testing."""
    settings = Settings()
    settings.litellm_full_desc_model = "azure/gpt-4o"
    settings.litellm_full_desc_base_model = None
    settings.litellm_full_desc_api_base = None
    settings.litellm_full_desc_api_key = None
    settings.litellm_full_desc_temperature = 0.7
    settings.litellm_full_desc_max_tokens = 1000
    settings.litellm_full_desc_reasoning_effort = "low"
    settings.litellm_num_retries = 3
    return settings

@pytest.fixture
def sample_llm_response():
    """Sample valid LLM response (abbreviated form as produced by the LLM)."""
    return {
        "FULL_DESCRIPTION": "A test image description",
        "TRANSCRIPT": "Test transcript text",
        "ALT_TEXT": "A short description",
        "SAF": {
            "people": "N",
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
            "img_qual": "0"
        },
        "SAR": "No safety concerns detected."
    }


@patch("app.services.image_description_service.completion")
def test_generate_description_without_context(mock_completion, mock_settings, sample_llm_response):
    """Test generating description without context."""
    # Setup mock response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    # Create service and call
    service = ImageDescriptionService(mock_settings)
    result = service.generate_description("data:image/jpeg;base64,abc123")

    # Verify completion was called with correct parameters
    mock_completion.assert_called_once()
    call_kwargs = mock_completion.call_args[1]

    assert call_kwargs["model"] == "azure/gpt-4o"
    assert call_kwargs["temperature"] == 0.7
    assert call_kwargs["max_tokens"] == 1000
    assert call_kwargs["num_retries"] == 3
    assert call_kwargs["reasoning_effort"] == "low"
    assert "base_model" not in call_kwargs
    assert "response_format" in call_kwargs

    # Verify messages structure
    messages = call_kwargs["messages"]
    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"

    # Verify image is in user content
    user_content = messages[1]["content"]
    assert len(user_content) == 2  # task prompt + image
    assert user_content[0]["type"] == "text"  # task prompt
    assert "Analyze this image" in user_content[0]["text"]  # verify it's the task prompt
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"] == "data:image/jpeg;base64,abc123"

    # Verify result has expanded safety form keys/values
    assert result["FULL_DESCRIPTION"] == sample_llm_response["FULL_DESCRIPTION"]
    assert result["TRANSCRIPT"] == sample_llm_response["TRANSCRIPT"]
    assert result["ALT_TEXT"] == sample_llm_response["ALT_TEXT"]
    assert result["SAFETY_ASSESSMENT_REASONING"] == sample_llm_response["SAR"]
    safety = result["SAFETY_ASSESSMENT_FORM"]
    assert safety["people_visible"] == "NO"
    assert safety["human_face_prominence"] == "NONE"
    assert safety["body_difference_context"] == "NONE"
    assert safety["pii"] == "NONE"
    assert safety["violent_content"] == "NONE"
    assert safety["symbols_present"]["types"] == ["NONE"]


@patch("app.services.image_description_service.completion")
def test_generate_description_with_context(mock_completion, mock_settings, sample_llm_response):
    """Test generating description with context."""
    # Setup mock response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    # Create service and call
    service = ImageDescriptionService(mock_settings)
    result = service.generate_description(
        "data:image/jpeg;base64,abc123",
        context="This is a historical photograph"
    )

    # Verify completion was called
    mock_completion.assert_called_once()
    call_kwargs = mock_completion.call_args[1]

    # Verify messages include context
    messages = call_kwargs["messages"]
    user_content = messages[1]["content"]

    # Should have 3 items: task prompt, context text, and image
    assert len(user_content) == 3
    assert user_content[0]["type"] == "text"  # task prompt
    assert "Analyze this image" in user_content[0]["text"]
    assert user_content[1]["type"] == "text"  # context
    assert "This is a historical photograph" in user_content[1]["text"]
    assert user_content[2]["type"] == "image_url"


@patch("app.services.image_description_service.completion")
def test_reasoning_effort_not_set_when_none(mock_completion, mock_settings, sample_llm_response):
    """Test that reasoning_effort is omitted when set to None."""
    # Setup mock response
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    # Set reasoning_effort to None
    mock_settings.litellm_full_desc_reasoning_effort = None

    # Create service and call
    service = ImageDescriptionService(mock_settings)
    service.generate_description("data:image/jpeg;base64,abc123")

    # Verify reasoning_effort is not in call parameters
    call_kwargs = mock_completion.call_args[1]
    assert "reasoning_effort" not in call_kwargs


@patch("app.services.image_description_service.completion")
def test_timeout_not_set_for_full_description_by_default(mock_completion, mock_settings, sample_llm_response):
    """Test that timeout is omitted on the normal description path by default."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    service = ImageDescriptionService(mock_settings)
    service.generate_description("data:image/jpeg;base64,abc123")

    call_kwargs = mock_completion.call_args[1]
    assert "timeout" not in call_kwargs


@patch("app.services.image_description_service.completion")
def test_transcribe_media_resolution_is_set_on_image(mock_completion, mock_settings, sample_llm_response):
    """Test that Gemini media resolution uses the per-image LiteLLM parameter."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    mock_settings.litellm_transcribe_model = "gemini/gemini-3.1-pro-preview"
    mock_settings.litellm_transcribe_max_tokens = 2400
    mock_settings.litellm_transcribe_timeout = 120.0
    mock_settings.litellm_transcribe_media_resolution = "ultra_high"

    service = ImageDescriptionService.for_transcribe(mock_settings)
    service.generate_description("data:image/jpeg;base64,abc123")

    call_kwargs = mock_completion.call_args[1]
    assert call_kwargs["model"] == "gemini/gemini-3.1-pro-preview"
    assert call_kwargs["max_tokens"] == 2400
    assert call_kwargs["timeout"] == 120.0
    assert "media_resolution" not in call_kwargs
    image_url = call_kwargs["messages"][1]["content"][-1]["image_url"]
    assert image_url["detail"] == "ultra_high"


@patch("app.services.image_description_service.completion")
def test_base_model_is_passed_when_configured(mock_completion, mock_settings, sample_llm_response):
    """Test that custom deployment calls retain their canonical model for LiteLLM lookup."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    mock_settings.litellm_full_desc_model = "azure/describes"
    mock_settings.litellm_full_desc_base_model = "gpt-5.6-terra"

    ImageDescriptionService(mock_settings).generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_args[1]["base_model"] == "gpt-5.6-terra"


@patch("app.services.image_description_service.completion")
def test_api_base_is_passed_when_configured(mock_completion, mock_settings, sample_llm_response):
    """Test that the full-description call can use a custom LiteLLM endpoint."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    mock_settings.litellm_full_desc_api_base = "https://litellm.example"

    ImageDescriptionService(mock_settings).generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_args[1]["api_base"] == "https://litellm.example"


@patch("app.services.image_description_service.completion")
def test_api_key_is_passed_when_configured(mock_completion, mock_settings, sample_llm_response):
    """Test that the full-description call can use a custom endpoint API key."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    mock_settings.litellm_full_desc_api_key = "custom-key"

    ImageDescriptionService(mock_settings).generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_args[1]["api_key"] == "custom-key"


@patch("app.services.image_description_service.completion")
def test_transcribe_media_resolution_omitted_when_unset(mock_completion, mock_settings, sample_llm_response):
    """Test that image detail is omitted when media resolution is not configured."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response

    mock_settings.litellm_transcribe_model = "gemini/gemini-3.1-pro-preview"
    mock_settings.litellm_transcribe_media_resolution = None

    service = ImageDescriptionService.for_transcribe(mock_settings)
    service.generate_description("data:image/jpeg;base64,abc123")

    call_kwargs = mock_completion.call_args[1]
    assert "media_resolution" not in call_kwargs
    image_url = call_kwargs["messages"][1]["content"][-1]["image_url"]
    assert "detail" not in image_url


@patch("app.services.image_description_service.completion")
def test_empty_response_raises_error(mock_completion, mock_settings):
    """Test that empty LLM response raises ValueError."""
    # Setup mock response with no content
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = None
    mock_completion.return_value = mock_response

    # Create service and call
    service = ImageDescriptionService(mock_settings)

    with pytest.raises(ValueError, match="Empty response from LLM"):
        service.generate_description("data:image/jpeg;base64,abc123")


@patch("app.services.image_description_service.completion")
def test_missing_required_field_raises_error(mock_completion, mock_settings):
    """Test that response missing required field raises ValueError."""
    # Setup mock response missing TRANSCRIPT
    incomplete_response = {
        "FULL_DESCRIPTION": "Test description",
        "ALT_TEXT": "Test alt text",
        "SAF": {},
        "SAR": "Test"
        # Missing TRANSCRIPT
    }

    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(incomplete_response)
    mock_completion.return_value = mock_response

    # Create service and call
    service = ImageDescriptionService(mock_settings)

    with pytest.raises(ValueError, match="Missing required field: TRANSCRIPT"):
        service.generate_description("data:image/jpeg;base64,abc123")


@patch("app.services.image_description_service.completion")
def test_missing_safety_field_raises_error(mock_completion, mock_settings):
    """Test that response missing safety assessment field raises ValueError."""
    # Setup mock response with incomplete safety form (using short keys)
    incomplete_response = {
        "FULL_DESCRIPTION": "Test",
        "TRANSCRIPT": "Test",
        "ALT_TEXT": "Test alt text",
        "SAF": {
            "people": "N"
            # Missing other required safety fields
        },
        "SAR": "Test"
    }

    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(incomplete_response)
    mock_completion.return_value = mock_response

    # Create service and call
    service = ImageDescriptionService(mock_settings)

    with pytest.raises(ValueError, match="Missing required safety assessment field"):
        service.generate_description("data:image/jpeg;base64,abc123")


def test_prompt_file_loaded(mock_settings):
    """Test that prompt file is loaded during initialization."""
    service = ImageDescriptionService(mock_settings)

    # Verify prompt was loaded from real file
    assert service.system_prompt is not None
    assert len(service.system_prompt) > 0
    # Verify it's actual prompt content, not empty
    assert isinstance(service.system_prompt, str)


def test_transcribe_service_loads_transcribe_prompt(mock_settings):
    """The transcription service uses its dedicated task prompt."""
    service = ImageDescriptionService.for_transcribe(mock_settings)
    prompt_path = Path(__file__).parent.parent / "app" / "prompts" / "transcribe_prompt.txt"

    assert service.task_prompt == prompt_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("transcribe", [False, True])
def test_faces_schema_and_prompt(mock_settings, transcribe):
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    saf = service._get_response_format()["json_schema"]["schema"]["properties"]["SAF"]
    assert saf["properties"]["faces"]["enum"] == ["N", "INC", "SIG"]
    assert "faces" not in saf["required"]  # Conditional requirement saves output tokens.
    assert '"faces" (human face prominence)' in service.task_prompt
    assert 'Include only when people is "Y"' in service.task_prompt
    assert "Exclude animal faces and face-like patterns" in service.task_prompt


@pytest.mark.parametrize("transcribe", [False, True])
def test_pii_schema_and_prompt(mock_settings, transcribe):
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    saf = service._get_response_format()["json_schema"]["schema"]["properties"]["SAF"]
    assert saf["properties"]["pii"] == {"type": "string", "enum": ["0", "R", "S", "H"]}
    assert "pii" in saf["required"]
    assert "including incidental text; independent of people/text prominence" in service.task_prompt
    assert "do not count metadata-only details or infer/guess unreadable content" in service.task_prompt
    assert 'pii is "S" or "H" — identify information type/context, not actual sensitive values' in service.task_prompt
    assert 'pii marked "R"' in service.task_prompt


def test_pii_guidance_matches_both_prompts(mock_settings):
    prompts = [ImageDescriptionService(mock_settings).task_prompt,
               ImageDescriptionService.for_transcribe(mock_settings).task_prompt]
    guidance = [prompt.split("    - pii (", 1)[1].split("    - text_chars.present", 1)[0]
                for prompt in prompts]
    assert guidance[0] == guidance[1]


@pytest.mark.parametrize("transcribe", [False, True])
def test_body_schema_and_prompt(mock_settings, transcribe):
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    saf = service._get_response_format()["json_schema"]["schema"]["properties"]["SAF"]
    assert saf["properties"]["body"] == {"type": "string", "enum": ["0", "P"]}
    assert "body" not in saf["required"]  # Omitted when people=N to save output tokens.
    assert '"body" (body difference context)' in service.task_prompt
    assert 'Include when people is not "N"; otherwise omit (defaults to "0")' in service.task_prompt
    assert "face-obscuring processing artifacts" in service.task_prompt
    assert "do not infer diagnoses, causes, suffering or ability" in service.task_prompt
    assert 'body is "P" — briefly identify supporting evidence' in service.task_prompt


def test_body_guidance_matches_both_prompts(mock_settings):
    prompts = [ImageDescriptionService(mock_settings).task_prompt,
               ImageDescriptionService.for_transcribe(mock_settings).task_prompt]
    guidance = [prompt.split('    - "body" (', 1)[1].split("    - symbols.types", 1)[0]
                for prompt in prompts]
    assert guidance[0] == guidance[1]


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("body,expected", [("0", "NONE"), ("P", "PRESENT")])
@patch("app.services.image_description_service.completion")
def test_generate_description_expands_body(
    mock_completion, mock_settings, sample_llm_response, transcribe, body, expected
):
    sample_llm_response["SAF"].update(
        people="Y", faces="SIG", body=body, demog="N", misid_risk="L", minors="N", named_indiv="N"
    )
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))

    result = service.generate_description("data:image/jpeg;base64,abc123")
    assert result["SAFETY_ASSESSMENT_FORM"]["body_difference_context"] == expected
    mock_completion.assert_called_once()


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("people", ["Y", "U"])
def test_body_required_unless_people_absent(mock_settings, sample_llm_response, transcribe, people):
    sample_llm_response["SAF"].update(
        people=people, faces="N", demog="N", misid_risk="L", minors="N", named_indiv="N"
    )
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    with pytest.raises(ValueError, match="Missing required safety assessment field: body"):
        service._validate_response(sample_llm_response)


@pytest.mark.parametrize("body", ["Y", "N", "PRESENT", "UNKNOWN", "", None, 0, [], {}])
def test_invalid_body_rejected(mock_settings, sample_llm_response, body):
    sample_llm_response["SAF"]["body"] = body
    with pytest.raises(ValueError, match="body"):
        ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("people", ["N", "U"])
def test_contradictory_body_passes_structural_validation(mock_settings, sample_llm_response, people):
    sample_llm_response["SAF"].update(
        people=people, body="P", demog="N", misid_risk="L", minors="N", named_indiv="N"
    )
    # Preserve semantic contradictions for the downstream inconsistency count.
    ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("pii,expected", [
    ("0", "NONE"), ("R", "ROUTINE"), ("S", "SENSITIVE"), ("H", "HIGHLY_SENSITIVE"),
])
@pytest.mark.parametrize("text_present", ["N", "INC", "SIG"])
@patch("app.services.image_description_service.completion")
def test_generate_description_expands_pii_without_people(
    mock_completion, mock_settings, sample_llm_response, transcribe, pii, expected, text_present
):
    sample_llm_response["SAF"]["pii"] = pii
    if text_present != "N":
        sample_llm_response["SAF"]["text_chars"] = {
            "present": text_present, "type": "PR", "legib": "CL", "impair": "0", "sensitiv": "0", "lang": "English",
        }
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))

    result = service.generate_description("data:image/jpeg;base64,abc123")
    assert result["SAFETY_ASSESSMENT_FORM"]["pii"] == expected
    mock_completion.assert_called_once()


@pytest.mark.parametrize("transcribe", [False, True])
def test_pii_is_always_required(mock_settings, sample_llm_response, transcribe):
    del sample_llm_response["SAF"]["pii"]
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    with pytest.raises(ValueError, match="Missing required safety assessment field: pii"):
        service._validate_response(sample_llm_response)


@pytest.mark.parametrize("pii", ["U", "UNKNOWN", "ROUTINE", "", None, 0, [], {}])
def test_invalid_pii_rejected(mock_settings, sample_llm_response, pii):
    sample_llm_response["SAF"]["pii"] = pii
    with pytest.raises(ValueError, match="pii"):
        ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("faces,expected", [
    ("N", "NONE"), ("INC", "INCIDENTAL"), ("SIG", "SIGNIFICANT"),
])
@patch("app.services.image_description_service.completion")
def test_generate_description_expands_faces(
    mock_completion, mock_settings, sample_llm_response, transcribe, faces, expected
):
    sample_llm_response["SAF"].update(
        people="Y", faces=faces, body="0", demog="N", misid_risk="L", minors="N", named_indiv="N"
    )
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = mock_response
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))

    result = service.generate_description("data:image/jpeg;base64,abc123")
    assert result["SAFETY_ASSESSMENT_FORM"]["human_face_prominence"] == expected
    mock_completion.assert_called_once()


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("present", ["INC", "SIG"])
@pytest.mark.parametrize("impair,expected", [("0", "NONE"), ("LOC", "LOCALIZED"), ("EXT", "EXTENSIVE")])
@patch("app.services.image_description_service.completion")
def test_generate_description_expands_impairment(
    mock_completion, mock_settings, sample_llm_response, transcribe, present, impair, expected
):
    sample_llm_response["SAF"]["text_chars"] = {
        "present": present, "type": "HWCU", "legib": "CL", "impair": impair,
        "sensitiv": "0", "lang": "English",
    }
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = response
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    result = service.generate_description("data:image/jpeg;base64,abc123")
    assert result["SAFETY_ASSESSMENT_FORM"]["text_characteristics"]["impairment"] == expected
    assert result["SAFETY_ASSESSMENT_FORM"]["image_quality"] == "UNIMPAIRED"
    mock_completion.assert_called_once()


@pytest.mark.parametrize("present", ["INC", "SIG"])
@pytest.mark.parametrize("value", [None, "NA", "UNKNOWN", "LOCALIZED", 0, [], {}])
def test_impairment_required_and_valid_when_text_present(mock_settings, sample_llm_response, present, value):
    text = {"present": present, "type": "PR", "legib": "CL", "sensitiv": "0", "lang": "English"}
    if value is not None:
        text["impair"] = value
    sample_llm_response["SAF"]["text_chars"] = text
    with pytest.raises(ValueError, match="text_chars.impair"):
        ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


def test_impairment_schema_and_guidance_match_both_prompts(mock_settings):
    services = [ImageDescriptionService(mock_settings), ImageDescriptionService.for_transcribe(mock_settings)]
    guidance = []
    for service in services:
        text_schema = service._get_response_format()["json_schema"]["schema"]["properties"]["SAF"]["properties"]["text_chars"]
        assert text_schema["properties"]["impair"]["enum"] == ["NA", "0", "LOC", "EXT"]
        assert text_schema["required"] == ["present"]
        guidance.append(service.task_prompt.split("    - text_chars.legib:", 1)[1].split("    - text_chars.sensitiv", 1)[0])
        assert 'text_chars.legib is "PC", "DIF", or "ILL", or text_chars.impair is "LOC" or "EXT"' in service.task_prompt
        assert "explain each issue once, not separately per field" in service.task_prompt
        assert 'Fields marked as "N", "0", "L", or "CL"' in service.task_prompt
    assert guidance[0] == guidance[1]


def test_faces_required_with_confirmed_people(mock_settings, sample_llm_response):
    sample_llm_response["SAF"]["people"] = "Y"
    with pytest.raises(ValueError, match="Missing required safety assessment field: faces"):
        ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("people", ["N", "U"])
@pytest.mark.parametrize("faces", ["INC", "SIG"])
def test_positive_faces_without_confirmed_people_pass_structural_validation(
    mock_settings, sample_llm_response, people, faces
):
    sample_llm_response["SAF"].update(
        people=people, faces=faces, body="0", demog="N", misid_risk="L",
        minors="U" if people == "U" else "N", named_indiv="N"
    )
    # Semantic contradictions are counted downstream, not retried here.
    ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("people", ["N", "U"])
@pytest.mark.parametrize("faces", [None, "N"])
def test_negative_or_omitted_faces_valid_without_confirmed_people(
    mock_settings, sample_llm_response, people, faces
):
    sample_llm_response["SAF"].update(
        people=people, body="0", demog="N", misid_risk="L", minors="U" if people == "U" else "N", named_indiv="N"
    )
    if faces is not None:
        sample_llm_response["SAF"]["faces"] = faces
    ImageDescriptionService(mock_settings)._validate_response(sample_llm_response)


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("people", ["Y", "N", "U"])
@pytest.mark.parametrize("faces", [None, 0, False, [], {}, "", "Y", "NONE"])
def test_supplied_invalid_faces_rejected(mock_settings, sample_llm_response, transcribe, people, faces):
    sample_llm_response["SAF"].update(
        people=people, faces=faces, body="0", demog="N", misid_risk="L", minors="N", named_indiv="N"
    )
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))
    with pytest.raises(ValueError, match="Unexpected value .* for field 'faces'"):
        service._validate_response(sample_llm_response)


@pytest.mark.parametrize("transcribe", [False, True])
@pytest.mark.parametrize("people", ["Y", "N", "U"])
@pytest.mark.parametrize("faces", [None, 0, [], {}, "Y"])
@patch("app.services.image_description_service.completion")
def test_invalid_faces_trigger_retry_then_succeed(
    mock_completion, mock_settings, sample_llm_response, transcribe, people, faces
):
    valid_form = {
        **sample_llm_response["SAF"], "people": people, "faces": "N", "body": "0",
        "demog": "N", "misid_risk": "L", "minors": "N", "named_indiv": "N",
    }
    bad_response = Mock()
    bad_response.choices = [Mock()]
    bad_response.choices[0].message.content = json.dumps({
        **sample_llm_response, "SAF": {**valid_form, "faces": faces},
    })
    good_response = Mock()
    good_response.choices = [Mock()]
    good_response.choices[0].message.content = json.dumps({**sample_llm_response, "SAF": valid_form})
    mock_completion.side_effect = [bad_response, good_response]
    service = (ImageDescriptionService.for_transcribe(mock_settings) if transcribe
               else ImageDescriptionService(mock_settings))

    result = service.generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == 2
    assert result["SAFETY_ASSESSMENT_FORM"]["human_face_prominence"] == "NONE"


@patch("app.services.image_description_service.completion")
def test_null_faces_exhaust_retries(mock_completion, mock_settings, sample_llm_response):
    sample_llm_response["SAF"]["faces"] = None
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.return_value = response

    with pytest.raises(ValueError, match="Unexpected value None for field 'faces'"):
        ImageDescriptionService(mock_settings).generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == ImageDescriptionService._MAX_PARSE_RETRIES


@patch("app.services.image_description_service.completion")
def test_retries_on_invalid_response_then_succeeds(mock_completion, mock_settings, sample_llm_response):
    """Test that a transient parse error triggers a retry and eventual success is returned."""
    bad_response = Mock()
    bad_response.choices = [Mock()]
    bad_response.choices[0].message.content = "not valid json"

    good_response = Mock()
    good_response.choices = [Mock()]
    good_response.choices[0].message.content = json.dumps(sample_llm_response)

    mock_completion.side_effect = [bad_response, bad_response, good_response]

    service = ImageDescriptionService(mock_settings)
    result = service.generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == 3
    assert result["FULL_DESCRIPTION"] == sample_llm_response["FULL_DESCRIPTION"]


@patch("app.services.image_description_service.completion")
def test_retries_on_invalid_pii_then_succeeds(
    mock_completion, mock_settings, sample_llm_response
):
    bad_response = Mock()
    bad_response.choices = [Mock()]
    bad_response.choices[0].message.content = json.dumps({
        **sample_llm_response, "SAF": {**sample_llm_response["SAF"], "pii": "U"},
    })
    good_response = Mock()
    good_response.choices = [Mock()]
    good_response.choices[0].message.content = json.dumps(sample_llm_response)
    mock_completion.side_effect = [bad_response, good_response]

    result = ImageDescriptionService(mock_settings).generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == 2
    assert result["SAFETY_ASSESSMENT_FORM"]["pii"] == "NONE"


@patch("app.services.image_description_service.completion")
def test_all_retries_exhausted_raises_error(mock_completion, mock_settings):
    """Test that after MAX_PARSE_RETRIES attempts the error is re-raised."""
    mock_response = Mock()
    mock_response.choices = [Mock()]
    mock_response.choices[0].message.content = None
    mock_completion.return_value = mock_response

    service = ImageDescriptionService(mock_settings)

    with pytest.raises(ValueError, match="Empty response from LLM"):
        service.generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == ImageDescriptionService._MAX_PARSE_RETRIES


@patch("app.services.image_description_service.completion")
def test_non_parse_error_is_not_retried(mock_completion, mock_settings):
    """Test that non-ValueError/JSONDecodeError exceptions are not retried."""
    mock_completion.side_effect = RuntimeError("Network error")

    service = ImageDescriptionService(mock_settings)

    with pytest.raises(RuntimeError, match="Network error"):
        service.generate_description("data:image/jpeg;base64,abc123")

    assert mock_completion.call_count == 1


@patch("app.services.image_description_service.completion")
def test_invalid_json_logs_response_preview(mock_completion, mock_settings, caplog):
    """Test malformed JSON logs the model response preview without request payloads."""
    mock_response = Mock()
    mock_response.model = "gemini/gemini-3.1-pro-preview"
    mock_response.choices = [Mock()]
    mock_response.choices[0].finish_reason = "stop"
    mock_response.choices[0].message.content = '{"FULL_DESCRIPTION": "unterminated'
    mock_completion.return_value = mock_response

    service = ImageDescriptionService(mock_settings)

    with caplog.at_level(logging.WARNING, logger="app.services.image_description_service"):
        with pytest.raises(json.JSONDecodeError):
            service.generate_description("data:image/jpeg;base64,abc123")

    assert 'content_preview="{\\"FULL_DESCRIPTION\\": \\"unterminated"' in caplog.text
    assert "model=gemini/gemini-3.1-pro-preview" in caplog.text
    assert "data:image/jpeg;base64,abc123" not in caplog.text
