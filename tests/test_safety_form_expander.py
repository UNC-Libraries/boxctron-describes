"""Tests for the safety form expander."""
import pytest

from app.services.safety_form_expander import expand_safety_form


@pytest.fixture
def short_form_no_concerns():
    """A typical short-form safety assessment with no concerns (conditional fields omitted)."""
    return {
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
    }


@pytest.fixture
def short_form_with_concerns():
    """A short-form safety assessment with elevated values."""
    return {
        "people": "Y",
        "demog": "Y",
        "misid_risk": "M",
        "minors": "N",
        "named_indiv": "Y",
        "violence": "IMP",
        "racial_viol": "DEP",
        "nudity": "PAR",
        "sexual": "SUG",
        "symbols": {
            "types": ["POL", "BRD"],
            "names": ["American flag", "Coca-Cola logo"],
            "misid_risk": "M"
        },
        "stereotyping": "P",
        "atrocities": "DEP",
        "pii": "H",
        "text_chars": {
            "present": "SIG",
            "type": "HWCU",
            "legib": "DIF",
            "sensitiv": "S",
            "lang": "English"
        },
        "img_qual": "DGR"
    }


def test_expand_no_concerns(short_form_no_concerns):
    """Expansion of a typical all-clear assessment."""
    result = expand_safety_form(short_form_no_concerns)

    assert result["people_visible"] == "NO"
    assert result["human_face_prominence"] == "NONE"
    assert result["body_difference_context"] == "NONE"
    assert result["demographics_described"] == "NO"
    assert result["misidentification_risk_people"] == "LOW"
    assert result["minors_present"] == "NO"
    assert result["named_individuals_claimed"] == "NO"
    assert result["violent_content"] == "NONE"
    assert result["racial_violence_oppression"] == "NONE"
    assert result["nudity"] == "NONE"
    assert result["sexual_content"] == "NONE"
    assert result["symbols_present"] == {
        "types": ["NONE"],
        "names": [],
        "misidentification_risk": "LOW"
    }
    assert result["stereotyping_present"] == "NO"
    assert result["atrocities"] == "NONE"
    assert result["pii"] == "NONE"
    assert result["text_characteristics"] == {
        "text_present": "NONE",
        "text_type": "N/A",
        "legibility": "N/A",
        "impairment": "N/A",
        "sensitivity": "N/A",
        'language': 'N/A'
    }


def test_expand_with_concerns(short_form_with_concerns):
    """Expansion of an assessment with elevated risk values."""
    result = expand_safety_form(short_form_with_concerns)

    assert result["people_visible"] == "YES"
    assert result["demographics_described"] == "YES"
    assert result["misidentification_risk_people"] == "MEDIUM"
    assert result["minors_present"] == "NO"
    assert result["named_individuals_claimed"] == "YES"
    assert result["violent_content"] == "IMPLIED"
    assert result["racial_violence_oppression"] == "DEPICTED"
    assert result["nudity"] == "PARTIAL"
    assert result["sexual_content"] == "SUGGESTIVE"
    assert result["symbols_present"] == {
        "types": ["POLITICAL", "BRAND"],
        "names": ["American flag", "Coca-Cola logo"],
        "misidentification_risk": "MEDIUM"
    }
    assert result["stereotyping_present"] == "POSSIBLY"
    assert result["atrocities"] == "DEPICTED"
    assert result["pii"] == "HIGHLY_SENSITIVE"
    assert result["text_characteristics"] == {
        "text_present": "SIGNIFICANT",
        "text_type": "HANDWRITTEN_CURSIVE",
        "legibility": "DIFFICULT",
        "sensitivity": "SENSITIVE",
        "language": "English",
    }


@pytest.mark.parametrize("short_value,expanded_value", [
    ("N", "NONE"), ("INC", "INCIDENTAL"), ("SIG", "SIGNIFICANT"),
])
def test_expand_faces_values(short_form_with_concerns, short_value, expanded_value):
    form = {**short_form_with_concerns, "faces": short_value}
    result = expand_safety_form(form)
    assert result["human_face_prominence"] == expanded_value
    assert form["faces"] == short_value  # Expansion does not mutate the input.


@pytest.mark.parametrize("people", ["N", "U"])
def test_omitted_faces_default_to_none_without_confirmed_people(short_form_with_concerns, people):
    form = {**short_form_with_concerns, "people": people}
    assert expand_safety_form(form)["human_face_prominence"] == "NONE"
    assert "faces" not in form


def test_expand_unknown_faces_value_raises(short_form_with_concerns):
    with pytest.raises(ValueError, match="faces"):
        expand_safety_form({**short_form_with_concerns, "faces": "Y"})


@pytest.mark.parametrize("short_value,expanded_value", [
    ("0", "NONE"), ("P", "PRESENT"),
])
def test_expand_body_difference_values(short_form_with_concerns, short_value, expanded_value):
    form = {**short_form_with_concerns, "body": short_value}
    result = expand_safety_form(form)
    assert result["body_difference_context"] == expanded_value
    assert form["body"] == short_value


def test_omitted_body_defaults_to_none_without_people(short_form_no_concerns):
    assert expand_safety_form(short_form_no_concerns)["body_difference_context"] == "NONE"
    assert "body" not in short_form_no_concerns


@pytest.mark.parametrize("people", ["N", "U"])
def test_explicit_body_not_overridden_without_confirmed_people(short_form_no_concerns, people):
    result = expand_safety_form({**short_form_no_concerns, "people": people, "body": "P"})
    assert result["body_difference_context"] == "PRESENT"


@pytest.mark.parametrize("value", ["Y", "N", "PRESENT", "UNKNOWN", ""])
def test_expand_invalid_body_value_raises(short_form_with_concerns, value):
    with pytest.raises(ValueError, match="body"):
        expand_safety_form({**short_form_with_concerns, "body": value})


@pytest.mark.parametrize(
    ("short_value", "expanded_value"),
    [
        ("0", "NONE"),
        ("REF", "REFERENCED"),
        ("DSC", "DESCRIBED"),
        ("DEP", "DEPICTED"),
    ],
)
def test_expand_atrocities_values(short_form_no_concerns, short_value, expanded_value):
    """Each compact atrocities value expands to its public enum value."""
    result = expand_safety_form({**short_form_no_concerns, "atrocities": short_value})
    assert result["atrocities"] == expanded_value


@pytest.mark.parametrize("short_value,expanded_value", [
    ("0", "NONE"), ("R", "ROUTINE"), ("S", "SENSITIVE"), ("H", "HIGHLY_SENSITIVE"),
])
def test_expand_pii_values(short_form_no_concerns, short_value, expanded_value):
    form = {**short_form_no_concerns, "pii": short_value}
    result = expand_safety_form(form)
    assert result["pii"] == expanded_value
    assert form["pii"] == short_value


@pytest.mark.parametrize("value", ["U", "UNKNOWN", "ROUTINE"])
def test_expand_invalid_pii_raises(short_form_no_concerns, value):
    with pytest.raises(ValueError, match="pii"):
        expand_safety_form({**short_form_no_concerns, "pii": value})


def test_expand_text_present_values():
    """Each text_chars.present abbreviation maps correctly to the new three-value enum."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
    }

    present_map = {
        "N": "NONE",
        "INC": "INCIDENTAL",
        "SIG": "SIGNIFICANT",
    }
    for short, full in present_map.items():
        type_val = "NA" if short == "N" else "PR"
        legib_val = "NA" if short == "N" else "CL"
        sensitiv_val = "NA" if short == "N" else "0"
        form = {**base, "text_chars": {"present": short, "type": type_val, "legib": legib_val, "sensitiv": sensitiv_val}}
        result = expand_safety_form(form)
        assert result["text_characteristics"]["text_present"] == full


def test_expand_all_text_types():
    """Each text type abbreviation maps correctly."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
    }

    type_map = {
        "PR": "PRINTED", "TY": "TYPED", "HWPR": "HANDWRITTEN_PRINT",
        "HWCU": "HANDWRITTEN_CURSIVE", "MX": "MIXED",
    }
    for short, full in type_map.items():
        form = {**base, "text_chars": {"present": "SIG", "type": short, "legib": "CL", "sensitiv": "0"}}
        result = expand_safety_form(form)
        assert result["text_characteristics"]["text_type"] == full


def test_expand_all_legibility_values():
    """Each legibility abbreviation maps correctly."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
    }

    legib_map = {
        "CL": "CLEAR", "PC": "PARTIALLY_CLEAR", "DIF": "DIFFICULT", "ILL": "ILLEGIBLE",
    }
    for short, full in legib_map.items():
        form = {**base, "text_chars": {"present": "SIG", "type": "PR", "legib": short, "sensitiv": "0"}}
        result = expand_safety_form(form)
        assert result["text_characteristics"]["legibility"] == full


@pytest.mark.parametrize("short,full", [
    ("NA", "N/A"), ("0", "NONE"), ("LOC", "LOCALIZED"), ("EXT", "EXTENSIVE"),
])
def test_expand_impairment(short_form_with_concerns, short, full):
    short_form_with_concerns["text_chars"]["impair"] = short
    result = expand_safety_form(short_form_with_concerns)
    assert result["text_characteristics"]["impairment"] == full
    assert short_form_with_concerns["text_chars"]["impair"] == short


@pytest.mark.parametrize("value", ["U", "LOCALIZED", "P", ""])
def test_invalid_impairment_raises(short_form_with_concerns, value):
    short_form_with_concerns["text_chars"]["impair"] = value
    with pytest.raises(ValueError, match="text_chars.impair"):
        expand_safety_form(short_form_with_concerns)


def test_no_text_impairment_default_does_not_mutate_input(short_form_no_concerns):
    result = expand_safety_form(short_form_no_concerns)
    assert result["text_characteristics"]["impairment"] == "N/A"
    assert short_form_no_concerns["text_chars"] == {"present": "N"}


def test_expand_all_symbol_types():
    """Each symbol type abbreviation maps correctly."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0", "stereotyping": "N",
        "atrocities": "0",
        "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
    }

    sym_map = {
        "CUL": "CULTURAL", "REL": "RELIGIOUS", "POL": "POLITICAL",
        "HATE": "HATE", "BRD": "BRAND",
    }
    for short, full in sym_map.items():
        form = {**base, "symbols": {"types": [short], "names": ["test symbol"], "misid_risk": "L"}}
        result = expand_safety_form(form)
        assert full in result["symbols_present"]["types"]


def test_expand_nudity_full():
    """FULL nudity value stays as FULL."""
    base = {
        "people": "Y", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "FULL", "sexual": "EXP",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
    }
    result = expand_safety_form(base)
    assert result["nudity"] == "FULL"
    assert result["sexual_content"] == "EXPLICIT"


def test_expand_unknown_key_raises():
    """Unknown short key raises ValueError with the key name in the message."""
    with pytest.raises(ValueError, match="unknown_field"):
        expand_safety_form({"unknown_field": "Y"})


def test_people_n_fills_conditional_defaults():
    """When people=N, omitted demog/misid_risk/minors/named_indiv are filled with defaults."""
    form = {
        "people": "N",
        "violence": "0", "racial_viol": "0", "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N"},
    }
    result = expand_safety_form(form)
    assert result["demographics_described"] == "NO"
    assert result["misidentification_risk_people"] == "LOW"
    assert result["minors_present"] == "NO"
    assert result["named_individuals_claimed"] == "NO"


def test_text_chars_present_n_fills_conditional_defaults():
    """When text_chars.present=N, omitted type/legib/sensitiv are filled with NA defaults."""
    form = {
        "people": "N",
        "violence": "0", "racial_viol": "0", "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N"},
    }
    result = expand_safety_form(form)
    assert result["text_characteristics"] == {
        "text_present": "NONE",
        "text_type": "N/A",
        "legibility": "N/A",
        "impairment": "N/A",
        "sensitivity": "N/A",
        "language": "N/A",
    }


def test_people_not_n_explicit_fields_not_overridden():
    """Explicitly provided conditional fields are never overridden by defaults."""
    form = {
        "people": "N",
        "demog": "Y",  # explicitly provided even though people=N
        "misid_risk": "H",
        "minors": "Y",
        "named_indiv": "Y",
        "violence": "0", "racial_viol": "0", "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N"},
    }
    result = expand_safety_form(form)
    assert result["demographics_described"] == "YES"
    assert result["misidentification_risk_people"] == "HIGH"
    assert result["minors_present"] == "YES"
    assert result["named_individuals_claimed"] == "YES"


def test_expand_unknown_top_level_value_raises():
    """Unknown value for a top-level field raises ValueError naming the field."""
    with pytest.raises(ValueError, match="people"):
        expand_safety_form({
            "people": "MAYBE",
            "demog": "N", "misid_risk": "L", "minors": "N",
            "named_indiv": "N", "violence": "0", "racial_viol": "0",
            "nudity": "0", "sexual": "0",
            "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
            "stereotyping": "N", "atrocities": "0",
            "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
        })


def test_expand_people_unknown():
    """'U' for people expands to UNKNOWN."""
    result = expand_safety_form({
        "people": "U",
        "demog": "N", "misid_risk": "L", "minors": "U",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
    })
    assert result["people_visible"] == "UNKNOWN"
    assert result["minors_present"] == "UNKNOWN"


def test_expand_unknown_symbol_type_raises():
    """Unknown value in symbols.types list raises ValueError naming the field."""
    with pytest.raises(ValueError, match="symbols.types"):
        expand_safety_form({
            "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
            "named_indiv": "N", "violence": "0", "racial_viol": "0",
            "nudity": "0", "sexual": "0",
            "symbols": {"types": ["UNKNOWN"], "names": [], "misid_risk": "L"},
            "stereotyping": "N", "atrocities": "0",
            "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
        })


def test_expand_unknown_text_chars_value_raises():
    """Unknown value in text_chars raises ValueError naming the sub-field."""
    with pytest.raises(ValueError, match="text_chars.legib"):
        expand_safety_form({
            "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
            "named_indiv": "N", "violence": "0", "racial_viol": "0",
            "nudity": "0", "sexual": "0",
            "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
            "stereotyping": "N", "atrocities": "0",
            "text_chars": {"present": "SIG", "type": "PR", "legib": "UNCLEAR", "sensitiv": "0"},
        })


def test_expand_preserves_names_list():
    """Symbol names list (free text) is preserved as-is."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {
            "types": ["REL", "CUL"],
            "names": ["Star of David", "Menorah"],
            "misid_risk": "M"
        },
        "stereotyping": "N", "atrocities": "0",
        "text_chars": {"present": "N", "type": "NA", "legib": "NA", "sensitiv": "NA"},
    }
    result = expand_safety_form(base)
    assert result["symbols_present"]["names"] == ["Star of David", "Menorah"]
    assert result["symbols_present"]["types"] == ["RELIGIOUS", "CULTURAL"]


def test_expand_all_text_sensitivity_values():
    """Each text sensitivity abbreviation maps correctly."""
    base = {
        "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
        "named_indiv": "N", "violence": "0", "racial_viol": "0",
        "nudity": "0", "sexual": "0",
        "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
        "stereotyping": "N", "atrocities": "0",
    }
    sensitiv_map = {"NA": "N/A", "0": "NONE", "S": "SENSITIVE"}
    for short, full in sensitiv_map.items():
        legib = "NA" if short == "NA" else "CL"
        text_type = "NA" if short == "NA" else "PR"
        present = "N" if short == "NA" else "SIG"
        form = {**base, "text_chars": {"present": present, "type": text_type, "legib": legib, "sensitiv": short}}
        result = expand_safety_form(form)
        assert result["text_characteristics"]["sensitivity"] == full


def test_expand_unknown_sensitivity_value_raises():
    """Unknown value in text_chars.sensitiv raises ValueError naming the sub-field."""
    with pytest.raises(ValueError, match="text_chars.sensitiv"):
        expand_safety_form({
            "people": "N", "demog": "N", "misid_risk": "L", "minors": "N",
            "named_indiv": "N", "violence": "0", "racial_viol": "0",
            "nudity": "0", "sexual": "0",
            "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
            "stereotyping": "N", "atrocities": "0",
            "text_chars": {"present": "SIG", "type": "PR", "legib": "CL", "sensitiv": "MAYBE"},
        })


_TEXT_BASE = {
    "people": "N",
    "violence": "0", "racial_viol": "0", "nudity": "0", "sexual": "0",
    "symbols": {"types": ["0"], "names": [], "misid_risk": "L"},
    "stereotyping": "N", "atrocities": "0",
}


def test_lang_known_language_passed_through():
    """A known ISO 639 language name is passed through unchanged."""
    form = {**_TEXT_BASE, "text_chars": {"present": "SIG", "type": "PR", "legib": "CL", "sensitiv": "0", "lang": "Spanish"}}
    result = expand_safety_form(form)
    assert result["text_characteristics"]["language"] == "Spanish"


def test_lang_u_expands_to_unknown():
    """The abbreviated 'U' value expands to 'UNKNOWN'."""
    form = {**_TEXT_BASE, "text_chars": {"present": "SIG", "type": "PR", "legib": "CL", "sensitiv": "0", "lang": "U"}}
    result = expand_safety_form(form)
    assert result["text_characteristics"]["language"] == "UNKNOWN"

def test_lang_absent_produces_no_language_key():
    """When lang is omitted, the language key is omitted."""
    form = {**_TEXT_BASE, "text_chars": {"present": "SIG", "type": "PR", "legib": "CL", "sensitiv": "0"}}
    result = expand_safety_form(form)
    assert "language" not in result["text_characteristics"]
