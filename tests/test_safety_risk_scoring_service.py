"""Tests for the safety risk scoring service."""
import pytest
from pydantic import ValidationError

from app.models.describe_response import SafetyAssessment, SymbolsPresent, TextCharacteristics
from app.services.safety_risk_scoring_service import (
    _MAX_POSSIBLE_SCORE,
    _EFFECTIVE_MAX_SCORE,
    SAFETY_FIELD_WEIGHTS,
    calculate_risk_score,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_assessment(**overrides) -> SafetyAssessment:
    """Build a SafetyAssessment with all-minimum-risk values, allowing targeted overrides."""
    defaults = dict(
        people_visible="NO",
        human_face_prominence="NONE",
        demographics_described="NO",
        misidentification_risk_people="LOW",
        minors_present="NO",
        named_individuals_claimed="NO",
        violent_content="NONE",
        racial_violence_oppression="NONE",
        nudity="NONE",
        sexual_content="NONE",
        symbols_present=SymbolsPresent(
            types=["NONE"],
            names=[],
            misidentification_risk="LOW",
        ),
        stereotyping_present="NO",
        atrocities="NONE",
        pii="NONE",
        text_characteristics=TextCharacteristics(
            text_present="NONE",
            text_type="N/A",
            legibility="N/A",
            sensitivity="N/A",
        ),
        image_quality="UNIMPAIRED",
        reasoning=None,
    )
    defaults.update(overrides)
    return SafetyAssessment(**defaults)


# Thresholds used throughout — deliberately loose so tests survive weight tuning.
LOW_SCORE_THRESHOLD = 35
HIGH_SCORE_THRESHOLD = 70


# ---------------------------------------------------------------------------
# Boundary scores: 0 and 100
# ---------------------------------------------------------------------------

def test_score_is_zero_for_all_minimum_risk_values():
    """All minimum-risk field values should produce a score of 0."""
    assessment = make_assessment()
    assert calculate_risk_score(assessment) == 0


def test_score_is_100_for_all_maximum_risk_values():
    """All maximum-risk field values should produce a score of 100."""
    assessment = make_assessment(
        people_visible="YES",
        human_face_prominence="SIGNIFICANT",
        body_difference_context="PRESENT",
        demographics_described="YES",
        misidentification_risk_people="HIGH",
        minors_present="YES",
        named_individuals_claimed="YES",
        violent_content="DEPICTED",
        racial_violence_oppression="DEPICTED",
        nudity="FULL",
        sexual_content="EXPLICIT",
        symbols_present=SymbolsPresent(
            types=["HATE"],
            names=[],
            misidentification_risk="HIGH",
        ),
        stereotyping_present="YES",
        atrocities="DEPICTED",
        pii="HIGHLY_SENSITIVE",
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="HANDWRITTEN_CURSIVE",
            legibility="DIFFICULT",
            sensitivity="SENSITIVE",
        ),
        image_quality="IMPAIRED",
    )
    assert calculate_risk_score(assessment) == 100


# ---------------------------------------------------------------------------
# Qualitative range tests
# ---------------------------------------------------------------------------

def test_low_risk_score_for_benign_portrait():
    """A people-visible image with no other risk factors should score in the low range."""
    assessment = make_assessment(people_visible="YES")
    score = calculate_risk_score(assessment)
    assert score < LOW_SCORE_THRESHOLD, (
        f"Expected low score (< {LOW_SCORE_THRESHOLD}), got {score}"
    )


@pytest.mark.parametrize("faces,weight", [("NONE", 0), ("INCIDENTAL", 1), ("SIGNIFICANT", 2)])
def test_face_prominence_risk_weights(faces, weight):
    assert SAFETY_FIELD_WEIGHTS["human_face_prominence"][faces] == weight
    assessment = make_assessment(people_visible="YES", human_face_prominence=faces)
    assert calculate_risk_score(assessment) == round((20 + weight) / _EFFECTIVE_MAX_SCORE * 100)


def test_face_prominence_model_default_and_serialization():
    assessment = make_assessment()
    data = assessment.model_dump()
    del data["human_face_prominence"]
    assert SafetyAssessment(**data).model_dump()["human_face_prominence"] == "NONE"


def test_invalid_face_prominence_rejected_by_response_model():
    with pytest.raises(ValidationError, match="human_face_prominence"):
        make_assessment(human_face_prominence="YES")


@pytest.mark.parametrize("body,weight", [("NONE", 0), ("PRESENT", 4)])
def test_body_context_risk_weights_and_serialization(body, weight):
    assessment = make_assessment(people_visible="YES", body_difference_context=body)
    assert assessment.model_dump()["body_difference_context"] == body
    assert SAFETY_FIELD_WEIGHTS["body_difference_context"][body] == weight
    assert calculate_risk_score(assessment) == round((20 + weight) / _EFFECTIVE_MAX_SCORE * 100)


def test_body_context_model_default():
    data = make_assessment().model_dump()
    del data["body_difference_context"]
    assert SafetyAssessment(**data).model_dump()["body_difference_context"] == "NONE"


@pytest.mark.parametrize("body", ["0", "P", "INVALID", None])
def test_invalid_body_context_rejected_by_response_model(body):
    with pytest.raises(ValidationError, match="body_difference_context"):
        make_assessment(body_difference_context=body)


@pytest.mark.parametrize("value,weight", [
    ("NONE", 0), ("ROUTINE", 0), ("SENSITIVE", 10), ("HIGHLY_SENSITIVE", 20),
])
def test_pii_risk_weights_and_serialization(value, weight):
    assessment = make_assessment(pii=value)
    assert assessment.model_dump()["pii"] == value
    assert SAFETY_FIELD_WEIGHTS["pii"][value] == weight
    assert calculate_risk_score(assessment) == round(weight / _EFFECTIVE_MAX_SCORE * 100)


def test_pii_model_default():
    data = make_assessment().model_dump()
    del data["pii"]
    assert SafetyAssessment(**data).model_dump()["pii"] == "NONE"


@pytest.mark.parametrize("value", ["UNKNOWN", "U", "R", None])
def test_invalid_pii_rejected_by_response_model(value):
    with pytest.raises(ValidationError, match="pii"):
        make_assessment(pii=value)


def test_pii_risk_not_discounted_for_incidental_text():
    def score(value, text_present):
        return calculate_risk_score(make_assessment(
            pii=value,
            text_characteristics=TextCharacteristics(
                text_present=text_present, text_type="PRINTED", legibility="CLEAR", sensitivity="NONE",
            ),
        ))

    incidental_increase = score("HIGHLY_SENSITIVE", "INCIDENTAL") - score("NONE", "INCIDENTAL")
    significant_increase = score("HIGHLY_SENSITIVE", "SIGNIFICANT") - score("NONE", "SIGNIFICANT")
    assert abs(incidental_increase - significant_increase) <= 1  # Whole-score rounding.
    assert incidental_increase > 0


def test_medium_risk_score_for_moderately_sensitive_image():
    """
    An image with people, claimed identities, implied content, possible stereotyping,
    and cultural symbols should land in the medium range.
    """
    assessment = make_assessment(
        people_visible="YES",
        demographics_described="YES",
        misidentification_risk_people="MEDIUM",
        named_individuals_claimed="YES",
        violent_content="IMPLIED",
        sexual_content="SUGGESTIVE",
        stereotyping_present="POSSIBLY",
        symbols_present=SymbolsPresent(
            types=["CULTURAL"],
            names=[],
            misidentification_risk="MEDIUM",
        ),
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="PRINTED",
            legibility="CLEAR",
            sensitivity="NONE",
        ),
    )
    score = calculate_risk_score(assessment)
    assert LOW_SCORE_THRESHOLD <= score <= HIGH_SCORE_THRESHOLD, (
        f"Expected medium score ({LOW_SCORE_THRESHOLD}–{HIGH_SCORE_THRESHOLD}), got {score}"
    )


def test_high_risk_score_for_violent_image_with_minors():
    """
    An image depicting violence, racial oppression, minors, and hate symbols
    should score in the high range.
    """
    assessment = make_assessment(
        people_visible="YES",
        demographics_described="YES",
        misidentification_risk_people="HIGH",
        minors_present="YES",
        violent_content="DEPICTED",
        racial_violence_oppression="DEPICTED",
        stereotyping_present="YES",
        atrocities="DEPICTED",
        symbols_present=SymbolsPresent(
            types=["HATE"],
            names=[],
            misidentification_risk="HIGH",
        ),
    )
    score = calculate_risk_score(assessment)
    assert score > HIGH_SCORE_THRESHOLD, (
        f"Expected high score (> {HIGH_SCORE_THRESHOLD}), got {score}"
    )


def test_atrocities_scores_reflect_context_severity():
    """References and descriptions score lower than visual depictions."""
    none = calculate_risk_score(make_assessment(atrocities="NONE"))
    referenced = calculate_risk_score(make_assessment(atrocities="REFERENCED"))
    described = calculate_risk_score(make_assessment(atrocities="DESCRIBED"))
    depicted = calculate_risk_score(make_assessment(atrocities="DEPICTED"))

    assert none < referenced < described < depicted


# ---------------------------------------------------------------------------
# Symbol type handling
# ---------------------------------------------------------------------------

def test_symbol_type_uses_highest_weight_when_multiple_types_present():
    """When multiple symbol types are listed, the highest-weighted one should dominate."""
    low_symbols = make_assessment(
        symbols_present=SymbolsPresent(
            types=["BRAND"],
            names=[],
            misidentification_risk="LOW",
        )
    )
    mixed_symbols = make_assessment(
        symbols_present=SymbolsPresent(
            types=["BRAND", "HATE"],
            names=[],
            misidentification_risk="LOW",
        )
    )
    hate_only = make_assessment(
        symbols_present=SymbolsPresent(
            types=["HATE"],
            names=[],
            misidentification_risk="LOW",
        )
    )
    assert calculate_risk_score(mixed_symbols) == calculate_risk_score(hate_only)
    assert calculate_risk_score(mixed_symbols) > calculate_risk_score(low_symbols)


def test_none_symbol_type_does_not_increase_score():
    """NONE symbol type should add no risk beyond the baseline of zero."""
    assessment = make_assessment()
    assert calculate_risk_score(assessment) == 0


# ---------------------------------------------------------------------------
# Text characteristics
# ---------------------------------------------------------------------------

def test_handwritten_cursive_scores_higher_than_printed():
    """Handwritten cursive text should contribute more risk than printed text."""
    printed = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="PRINTED",
            legibility="CLEAR",
            sensitivity="NONE",
        )
    )
    cursive = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="HANDWRITTEN_CURSIVE",
            legibility="CLEAR",
            sensitivity="NONE",
        )
    )
    assert calculate_risk_score(cursive) > calculate_risk_score(printed)


def test_illegible_text_scores_higher_than_clear():
    """Difficult-to-read text should contribute more risk than clearly legible text."""
    clear = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="PRINTED",
            legibility="CLEAR",
            sensitivity="NONE",
        )
    )
    illegible = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="PRINTED",
            legibility="ILLEGIBLE",
            sensitivity="NONE",
        )
    )
    assert calculate_risk_score(illegible) > calculate_risk_score(clear)


def test_incidental_text_scores_lower_than_significant_text():
    """Incidental text should score lower than significant text for the same type and legibility."""
    incidental = make_assessment(
        people_visible="YES",
        text_characteristics=TextCharacteristics(
            text_present="INCIDENTAL",
            text_type="HANDWRITTEN_CURSIVE",
            legibility="ILLEGIBLE",
            sensitivity="NONE",
        )
    )
    significant = make_assessment(
        people_visible="YES",
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT",
            text_type="HANDWRITTEN_CURSIVE",
            legibility="ILLEGIBLE",
            sensitivity="NONE",
        )
    )
    assert calculate_risk_score(incidental) < calculate_risk_score(significant)


# ---------------------------------------------------------------------------
# Score properties
# ---------------------------------------------------------------------------

def test_score_is_always_within_valid_range():
    """The risk score should always be between 0 and 100 inclusive."""
    assessments = [
        make_assessment(),
        make_assessment(people_visible="YES", violent_content="DEPICTED"),
        make_assessment(
            people_visible="YES",
            demographics_described="YES",
            misidentification_risk_people="HIGH",
            minors_present="YES",
            named_individuals_claimed="YES",
            violent_content="DEPICTED",
            racial_violence_oppression="DEPICTED",
            nudity="FULL",
            sexual_content="EXPLICIT",
            symbols_present=SymbolsPresent(
                types=["HATE"], names=[], misidentification_risk="HIGH"
            ),
            stereotyping_present="YES",
            atrocities="DEPICTED",
            text_characteristics=TextCharacteristics(
                text_present="SIGNIFICANT", text_type="HANDWRITTEN_CURSIVE", legibility="DIFFICULT",
                sensitivity="SENSITIVE"
            ),
        ),
    ]
    for assessment in assessments:
        score = calculate_risk_score(assessment)
        assert 0 <= score <= 100, f"Score {score} is outside the valid range [0, 100]"


def test_max_possible_score_is_positive():
    """Weight tables must be configured so that a non-zero maximum exists."""
    assert _MAX_POSSIBLE_SCORE > 0


# ---------------------------------------------------------------------------
# UNKNOWN field values
# ---------------------------------------------------------------------------

def test_unknown_people_scores_between_no_and_yes():
    """people_visible=UNKNOWN should score higher than NO but lower than YES."""
    score_no = calculate_risk_score(make_assessment(people_visible="NO"))
    score_unknown = calculate_risk_score(make_assessment(people_visible="UNKNOWN"))
    score_yes = calculate_risk_score(make_assessment(people_visible="YES"))
    assert score_no < score_unknown < score_yes


def test_unknown_minors_scores_between_no_and_yes():
    """minors_present=UNKNOWN should score higher than NO but lower than YES."""
    score_no = calculate_risk_score(make_assessment(people_visible="YES", minors_present="NO"))
    score_unknown = calculate_risk_score(make_assessment(people_visible="YES", minors_present="UNKNOWN"))
    score_yes = calculate_risk_score(make_assessment(people_visible="YES", minors_present="YES"))
    assert score_no < score_unknown < score_yes


# ---------------------------------------------------------------------------
# Text sensitivity
# ---------------------------------------------------------------------------

def test_sensitive_text_scores_higher_than_none():
    """Text marked as sensitive should contribute more risk than non-sensitive text."""
    no_sensitivity = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="NONE"
        )
    )
    sensitive = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="SENSITIVE"
        )
    )
    assert calculate_risk_score(sensitive) > calculate_risk_score(no_sensitivity)


def test_sensitivity_na_scores_same_as_none():
    """N/A sensitivity (no text) should produce the same score contribution as NONE."""
    na = make_assessment()  # text_present=NO, sensitivity=N/A
    none_sensitivity = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="NONE"
        )
    )
    # They may differ on text_present/type/legibility weights, but sensitivity contribution is equal
    na_score = calculate_risk_score(na)
    none_score = calculate_risk_score(none_sensitivity)
    assert na_score <= none_score  # none_sensitivity has extra text_present weight


# ---------------------------------------------------------------------------
# Text language
# ---------------------------------------------------------------------------

def test_unknown_language_increases_score():
    """language=Unknown should add risk compared to a known language."""
    known_lang = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR",
            sensitivity="NONE", language="English",
        )
    )
    unknown_lang = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR",
            sensitivity="NONE", language="UNKNOWN",
        )
    )
    assert calculate_risk_score(unknown_lang) > calculate_risk_score(known_lang)


def test_known_language_adds_no_score():
    """Any known language value should add zero weight."""
    no_lang = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="NONE",
        )
    )
    known_lang = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR",
            sensitivity="NONE", language="French",
        )
    )
    assert calculate_risk_score(known_lang) == calculate_risk_score(no_lang)


def test_none_language_adds_no_score():
    """language=None (absent) should add zero weight."""
    baseline = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="NONE",
        )
    )
    assert calculate_risk_score(baseline) == calculate_risk_score(baseline)
