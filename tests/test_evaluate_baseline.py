from pathlib import Path

import json
import argparse
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
import yaml

import evaluate_baseline
from evaluate_baseline import (
    CONTEXT_PROMPT,
    build_api_url,
    get_comparable_result,
    get_image_paths,
    load_completed_comparison,
    load_baseline_result,
    load_context,
    positive_integer,
)


def test_load_context_includes_preamble_and_yaml(tmp_path: Path):
    context_path = tmp_path / "image.jpg.json"
    context = {
        "item": {"title": "postcard. В.Т.", "subjects": ["Churches", "Soldiers"]},
        "work": {"title": "Postcard"},
        "collection_title": "Collection",
        "folder_titles": ["Folder"],
    }
    context_path.write_text(json.dumps(context), encoding="utf-8")

    result = load_context(context_path)

    expected_preamble = (
        "Use the reference information below to identify specific named subjects, locations, "
        "or creators where you can do so with reasonable confidence. Where context is ambiguous "
        "or the item may not be closely related to its parent collection, hedge appropriately."
    )
    assert CONTEXT_PROMPT == expected_preamble
    assert result.startswith(expected_preamble + "\n---\n")
    assert yaml.safe_load(result[len(expected_preamble) + 1:]) == context
    assert "postcard. В.Т." in result


def test_load_context_skips_missing_and_empty_files(tmp_path: Path):
    context_path = tmp_path / "context_json" / "image.jpg.json"
    assert load_context(context_path) is None

    context_path.parent.mkdir()
    context_path.write_text("{}", encoding="utf-8")
    assert load_context(context_path) is None


@pytest.mark.parametrize("content, message", [("invalid", "invalid JSON"), ("[]", "an object")])
def test_load_context_rejects_invalid_files(tmp_path: Path, content: str, message: str):
    context_path = tmp_path / "image.jpg.json"
    context_path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_context(context_path)


def test_build_api_url_uses_configured_host_and_port():
    assert build_api_url("localhost", "8000") == "http://localhost:8000/api/v1/describe/upload"
    assert build_api_url("https://describes.example", "443") == (
        "https://describes.example:443/api/v1/describe/upload"
    )


def test_get_image_paths_skips_hidden_files_and_directories(tmp_path: Path):
    visible_image = tmp_path / "visible.jpg"
    visible_image.touch()
    (tmp_path / ".hidden.png").touch()
    (tmp_path / "nested").mkdir()

    assert get_image_paths(tmp_path) == [visible_image]


def test_get_image_paths_applies_limit_in_filename_order(tmp_path: Path):
    first_image = tmp_path / "a.jpg"
    first_image.touch()
    (tmp_path / "b.jpg").touch()

    assert get_image_paths(tmp_path, limit=1) == [first_image]


def test_positive_integer_rejects_zero_and_negative_values():
    assert positive_integer("1") == 1
    with pytest.raises(argparse.ArgumentTypeError, match="greater than zero"):
        positive_integer("0")


def test_load_baseline_result_extracts_comparison_fields(tmp_path: Path):
    baseline_path = tmp_path / "image.jpg.json"
    baseline_path.write_text(
        json.dumps(
            {
                "result": {
                    "full_description": "Description",
                    "alt_text": "Alt text",
                    "transcript": "Transcript",
                    "safety_assessment": {"people_visible": "NO"},
                    "review_assessment": {"biased_language": "NO"},
                }
            }
        ),
        encoding="utf-8",
    )

    assert load_baseline_result(baseline_path) == {
        "full_description": "Description",
        "alt_text": "Alt text",
        "transcript": "Transcript",
        "safety_assessment": {"people_visible": "NO"},
    }


def test_get_comparable_result_rejects_missing_fields():
    with pytest.raises(ValueError, match="missing fields: transcript"):
        get_comparable_result(
            {
                "result": {
                    "full_description": "Description",
                    "alt_text": "Alt text",
                    "safety_assessment": {},
                }
            }
        )


def test_load_completed_comparison_rejects_error_and_incomplete_artifacts(tmp_path: Path):
    comparison_path = tmp_path / "image.jpg.json"
    comparison_path.write_text('{"status": "error"}', encoding="utf-8")
    assert load_completed_comparison(comparison_path) is None

    comparison_path.write_text('{"status": "success", "filename": "image.jpg"}', encoding="utf-8")
    assert load_completed_comparison(comparison_path) is None

    comparison_path.write_text(
        json.dumps(
            {
                "filename": "image.jpg",
                "status": "success",
                "summary": "No material difference.",
                "regressions": [],
                "notable_differences": [],
                "verdict": "MATCHES_BASELINE",
            }
        ),
        encoding="utf-8",
    )
    assert load_completed_comparison(comparison_path) is not None


def test_resume_retries_empty_error_response(tmp_path: Path, monkeypatch):
    fixtures = tmp_path / "fixtures"
    images = fixtures / "images"
    baselines = fixtures / "baseline_json"
    images.mkdir(parents=True)
    baselines.mkdir()
    (images / "image.jpg").write_bytes(b"image")
    response = {"result": {
        "full_description": "Description",
        "alt_text": "Alt text",
        "transcript": "",
        "safety_assessment": {},
    }}
    (baselines / "image.jpg.json").write_text(json.dumps(response), encoding="utf-8")
    output = tmp_path / "output"
    comparisons = output / "comparisons"
    comparisons.mkdir(parents=True)
    (output / "image.jpg.json").write_text("{}", encoding="utf-8")
    (comparisons / "image.jpg.json").write_text(json.dumps({
        "filename": "image.jpg", "status": "error", "error": "API returned HTTP 503",
    }), encoding="utf-8")

    monkeypatch.setattr(evaluate_baseline, "parse_args", lambda: SimpleNamespace(
        fixtures_project=fixtures, resume=output, suffix=None, limit=None,
    ))
    monkeypatch.setattr(evaluate_baseline, "dotenv_values", lambda _: {
        "HOST": "localhost", "PORT": "8000", "API_KEYS": "test-key",
    })
    monkeypatch.setattr(evaluate_baseline, "Settings", MagicMock())
    monkeypatch.setattr(evaluate_baseline, "configure_litellm", lambda _: None)
    evaluator = MagicMock()
    evaluator.compare_results.return_value = {
        "summary": "Matches", "regressions": [], "notable_differences": [],
        "verdict": "MATCHES_BASELINE",
    }
    evaluator.generate_overall_assessment.return_value = "Matches"
    monkeypatch.setattr(evaluate_baseline, "EvaluationService", lambda _: evaluator)
    uploads = []

    def handle_request(request):
        uploads.append(request)
        return httpx.Response(200, json=response)

    client = httpx.Client(transport=httpx.MockTransport(handle_request))
    monkeypatch.setattr(evaluate_baseline.httpx, "Client", lambda **_: client)
    assert evaluate_baseline.main() == 0

    assert len(uploads) == 1
    assert uploads[0].method == "POST"
    assert json.loads((output / "image.jpg.json").read_text()) == response
    assert json.loads((comparisons / "image.jpg.json").read_text())["status"] == "success"
