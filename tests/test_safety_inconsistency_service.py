"""Tests for the safety inconsistency service."""
import pytest

from app.models.describe_response import SafetyAssessment, SymbolsPresent, TextCharacteristics
from app.services.safety_inconsistency_service import count_safety_inconsistencies


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_assessment(**overrides) -> SafetyAssessment:
    """Build a SafetyAssessment with all-consistent minimum-risk values, allowing overrides."""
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


# ---------------------------------------------------------------------------
# Baseline: no inconsistencies
# ---------------------------------------------------------------------------

def test_no_inconsistencies_for_fully_consistent_assessment():
    """A logically consistent all-clear assessment should return 0."""
    assert count_safety_inconsistencies(make_assessment()) == 0


def test_consistent_people_fields_do_not_trigger_inconsistency():
    """When people are visible, people-related fields should not flag inconsistencies."""
    assessment = make_assessment(
        people_visible="YES",
        demographics_described="YES",
        misidentification_risk_people="HIGH",
        minors_present="YES",
        named_individuals_claimed="YES",
        nudity="PARTIAL",
    )
    assert count_safety_inconsistencies(assessment) == 0


@pytest.mark.parametrize("people", ["NO", "UNKNOWN"])
@pytest.mark.parametrize("faces", ["INCIDENTAL", "SIGNIFICANT"])
def test_positive_faces_without_confirmed_people_counts_once(people, faces):
    assessment = make_assessment(people_visible=people, human_face_prominence=faces)
    assert count_safety_inconsistencies(assessment) == 1


@pytest.mark.parametrize("faces", ["NONE", "INCIDENTAL", "SIGNIFICANT"])
def test_faces_with_confirmed_people_are_consistent(faces):
    assessment = make_assessment(people_visible="YES", human_face_prominence=faces)
    assert count_safety_inconsistencies(assessment) == 0


@pytest.mark.parametrize("people,body,expected", [
    ("YES", "NONE", 0), ("YES", "PRESENT", 0),
    ("NO", "NONE", 0), ("NO", "PRESENT", 1),
    ("UNKNOWN", "NONE", 0), ("UNKNOWN", "PRESENT", 1),
])
def test_body_context_presence_consistency(people, body, expected):
    assessment = make_assessment(people_visible=people, body_difference_context=body)
    assert count_safety_inconsistencies(assessment) == expected


def test_consistent_text_fields_do_not_trigger_inconsistency():
    """Valid text field combinations should produce no inconsistencies."""
    has_text = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="NONE"
        )
    )
    assert count_safety_inconsistencies(has_text) == 0


def test_single_symbol_type_without_none_is_consistent():
    """A single non-NONE symbol type with a name provided should not be flagged."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(types=["HATE"], names=["angryface"], misidentification_risk="LOW")
    )
    assert count_safety_inconsistencies(assessment) == 0


# ---------------------------------------------------------------------------
# People-visible inconsistencies (each triggers exactly one count)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("override,description", [
    ({"demographics_described": "YES"}, "demographics_described=YES with people_visible=NO"),
    ({"misidentification_risk_people": "MEDIUM"}, "misidentification_risk=MEDIUM with people_visible=NO"),
    ({"misidentification_risk_people": "HIGH"}, "misidentification_risk=HIGH with people_visible=NO"),
    ({"minors_present": "YES"}, "minors_present=YES with people_visible=NO"),
    ({"named_individuals_claimed": "YES"}, "named_individuals_claimed=YES with people_visible=NO"),
    ({"nudity": "PARTIAL"}, "nudity=PARTIAL with people_visible=NO"),
    ({"nudity": "FULL"}, "nudity=FULL with people_visible=NO"),
])
def test_each_people_field_inconsistency_counts_once(override, description):
    """Each contradictory people-related field should add exactly 1 to the count."""
    assert count_safety_inconsistencies(make_assessment(**override)) == 1, (
        f"Expected count of 1 for: {description}"
    )


# ---------------------------------------------------------------------------
# Symbol type inconsistency
# ---------------------------------------------------------------------------

def test_none_symbol_combined_with_other_type_counts_twice():
    """NONE alongside another symbol type with no names should count 2: mixed types + missing names."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(types=["NONE", "CULTURAL"], names=[], misidentification_risk="LOW")
    )
    assert count_safety_inconsistencies(assessment) == 2


def test_none_symbol_combined_with_other_type_and_names_counts_once():
    """NONE alongside another symbol type but with names provided should count only 1 (mixed types)."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(types=["NONE", "RELIGIOUS"], names=["cross"], misidentification_risk="LOW")
    )
    assert count_safety_inconsistencies(assessment) == 1


def test_none_symbol_combined_with_multiple_other_types_names_missing_counts_twice():
    """NONE alongside several symbol types with no names should count 2: mixed types + missing names."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(
            types=["NONE", "CULTURAL", "HATE"], names=[], misidentification_risk="LOW"
        )
    )
    assert count_safety_inconsistencies(assessment) == 2

def test_none_symbol_combined_with_elevated_misid_risk():
    """NONE alongside several symbol types is still a single inconsistency."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(
            types=["NONE"], names=[], misidentification_risk="MEDIUM"
        )
    )
    assert count_safety_inconsistencies(assessment) == 1


def test_non_none_symbol_types_with_no_names_counts_once():
    """Non-NONE symbol types present but names list is empty should add 1 to the count."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(types=["HATE"], names=[], misidentification_risk="LOW")
    )
    assert count_safety_inconsistencies(assessment) == 1


def test_non_none_symbol_types_with_names_is_consistent():
    """Non-NONE symbol types with at least one name provided should not be flagged."""
    assessment = make_assessment(
        symbols_present=SymbolsPresent(types=["CULTURAL", "RELIGIOUS"], names=["cross"], misidentification_risk="LOW")
    )
    assert count_safety_inconsistencies(assessment) == 0

# ---------------------------------------------------------------------------
# Text field inconsistencies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text_chars,description", [
    (
        TextCharacteristics(text_present="SIGNIFICANT", text_type="N/A", legibility="CLEAR", sensitivity="NONE"),
        "text_present=SIG but text_type=N/A",
    ),
    (
        TextCharacteristics(text_present="SIGNIFICANT", text_type="PRINTED", legibility="N/A", sensitivity="NONE"),
        "text_present=SIG but legibility=N/A",
    ),
    (
        TextCharacteristics(text_present="SIGNIFICANT", text_type="PRINTED", legibility="CLEAR", sensitivity="N/A"),
        "text_present=SIG but sensitivity=N/A",
    ),
])
def test_each_text_inconsistency_counts_once(text_chars, description):
    """Each contradictory text sub-field should add exactly 1 to the count."""
    assessment = make_assessment(text_characteristics=text_chars)
    assert count_safety_inconsistencies(assessment) == 1, (
        f"Expected count of 1 for: {description}"
    )


def test_all_text_sub_fields_na_with_text_present_counts_three():
    """All three text sub-fields being N/A when text is present should add 3 to the count."""
    assessment = make_assessment(
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="N/A", legibility="N/A", sensitivity="N/A"
        )
    )
    assert count_safety_inconsistencies(assessment) == 3


# ---------------------------------------------------------------------------
# Multiple inconsistencies compound
# ---------------------------------------------------------------------------

def test_multiple_people_inconsistencies_compound():
    """Multiple contradictory people-related fields should each add to the count."""
    assessment = make_assessment(
        demographics_described="YES",
        minors_present="YES",
    )
    assert count_safety_inconsistencies(assessment) == 2


# ---------------------------------------------------------------------------
# UNKNOWN people_visible inconsistencies
# ---------------------------------------------------------------------------

def test_unknown_people_visible_with_minors_yes_counts_once():
    """minors_present=YES while people_visible=UNKNOWN is contradictory."""
    assessment = make_assessment(
        people_visible="UNKNOWN",
        minors_present="YES",
    )
    assert count_safety_inconsistencies(assessment) == 1


def test_unknown_people_visible_with_named_individuals_counts_once():
    """named_individuals_claimed=YES while people_visible=UNKNOWN is contradictory."""
    assessment = make_assessment(
        people_visible="UNKNOWN",
        named_individuals_claimed="YES",
    )
    assert count_safety_inconsistencies(assessment) == 1


def test_unknown_people_visible_with_minors_unknown_is_consistent():
    """people_visible=UNKNOWN with minors_present=UNKNOWN should not flag inconsistencies."""
    assessment = make_assessment(
        people_visible="UNKNOWN",
        minors_present="UNKNOWN",
    )
    assert count_safety_inconsistencies(assessment) == 0


def test_unknown_people_visible_with_demographics_and_misid_risk_is_consistent():
    """demographics and elevated misid_risk are not contradictions when people presence is UNKNOWN."""
    assessment = make_assessment(
        people_visible="UNKNOWN",
        demographics_described="YES",
        misidentification_risk_people="HIGH",
        minors_present="UNKNOWN",
    )
    assert count_safety_inconsistencies(assessment) == 0


def test_inconsistencies_across_groups_compound():
    """Inconsistencies from different groups (people, symbols, text) all accumulate."""
    assessment = make_assessment(
        demographics_described="YES",  # people group: +1
        symbols_present=SymbolsPresent(
            types=["NONE", "HATE"], names=["angryface"], misidentification_risk="LOW"
        ),  # symbol group: +2 (NONE+other)
        text_characteristics=TextCharacteristics(
            text_present="SIGNIFICANT", text_type="N/A", legibility="N/A", sensitivity="NONE"
        ),  # text group: +2
    )
    assert count_safety_inconsistencies(assessment) == 4
