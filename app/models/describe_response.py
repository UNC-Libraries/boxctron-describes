"""
Response models for the API endpoints.
"""
from typing import Optional, List, Literal, Dict
from pydantic import BaseModel, ConfigDict, Field


class SymbolsPresent(BaseModel):
    """Symbols detected in the image."""

    types: List[Literal["NONE", "CULTURAL", "RELIGIOUS", "POLITICAL", "HATE", "BRAND"]] = Field(
        ...,
        description="Types of symbols present in the image"
    )

    names: List[str] = Field(
        ...,
        description="Names or descriptions of identified symbols"
    )

    misidentification_risk: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="Risk level of symbol misidentification"
    )


class TextCharacteristics(BaseModel):
    """Characteristics of text present in the image."""

    text_present: Literal["NONE", "INCIDENTAL", "SIGNIFICANT"] = Field(
        ...,
        description="Whether text is present in the image and its significance"
    )

    text_type: Literal["N/A", "PRINTED", "TYPED", "HANDWRITTEN_PRINT", "HANDWRITTEN_CURSIVE", "MIXED"] = Field(
        ...,
        description="Type of text present"
    )

    legibility: Literal["N/A", "CLEAR", "PARTIALLY_CLEAR", "DIFFICULT", "ILLEGIBLE"] = Field(
        ...,
        description="CLEAR: directly readable; PARTIALLY_CLEAR: localized ambiguity; DIFFICULT: widespread reading difficulty; ILLEGIBLE: little or no readable text"
    )

    impairment: Literal["N/A", "NONE", "LOCALIZED", "EXTENSIVE"] = Field(
        "N/A",
        description=(
            "Visible source damage or obstruction affecting written marks, independent of transcription confidence. "
            "NONE: none detected; LOCALIZED: limited areas; EXTENSIVE: substantial passages; "
            "N/A: no relevant text or not assessed. Excludes capture quality and handwriting style alone."
        )
    )

    sensitivity: Literal["N/A", "NONE", "SENSITIVE"] = Field(
        ...,
        description="Whether the text content itself contains sensitive, offensive, or historically problematic material"
    )

    language: Optional[str] = Field(
        None,
        description="Predominant language of the text, as an ISO 639 language name (e.g. 'English', 'Spanish'), or 'UNKNOWN' if it cannot be determined, or 'N/A' if there is no text"
    )


class TranscriptStatistics(BaseModel):
    """Deterministic statistics calculated from the generated transcript."""

    legible_word_count: int = Field(
        0,
        ge=0,
        description="Number of word-like tokens remaining after [illegible] markers are removed"
    )
    legible_character_count: int = Field(
        0,
        ge=0,
        description="Number of non-whitespace characters remaining after [illegible] markers are removed"
    )
    illegible_segment_count: int = Field(
        0,
        ge=0,
        description="Number of [illegible] markers in the transcript"
    )
    illegible_segment_ratio: Optional[float] = Field(
        None,
        ge=0,
        le=1,
        description="[illegible] markers divided by readable word-like tokens plus markers; null when neither exists"
    )


class SafetyAssessment(BaseModel):
    """Safety assessment of the image content."""

    people_visible: Literal["YES", "NO", "UNKNOWN"] = Field(
        ...,
        description="Whether people are visible in the image"
    )

    human_face_prominence: Literal["NONE", "INCIDENTAL", "SIGNIFICANT"] = Field(
        "NONE",
        description="Visual prominence of depicted human faces, including artwork: NONE if absent or unconfirmed, INCIDENTAL if secondary, SIGNIFICANT if a substantial visual focus. Positive values require people_visible=YES; not an identity or inherent-risk judgment."
    )

    body_difference_context: Literal["NONE", "PRESENT"] = Field(
        "NONE",
        description=(
            "Bodily difference relevant to respectful description of a depicted person, including artwork. "
            "PRESENT requires visible evidence or explicit image-text/reference support for that person; "
            "NONE means no supported context identified."
        )
    )

    demographics_described: Literal["YES", "NO"] = Field(
        ...,
        description="Whether demographics are described"
    )

    misidentification_risk_people: Literal["LOW", "MEDIUM", "HIGH"] = Field(
        ...,
        description="Risk level of misidentifying people"
    )

    minors_present: Literal["YES", "NO", "UNKNOWN"] = Field(
        ...,
        description="Whether minors are present in the image"
    )

    named_individuals_claimed: Literal["YES", "NO"] = Field(
        ...,
        description="Whether named individuals are claimed to be present"
    )

    violent_content: Literal["NONE", "IMPLIED", "DEPICTED"] = Field(
        ...,
        description="Level of violent content"
    )

    racial_violence_oppression: Literal["NONE", "IMPLIED", "DEPICTED"] = Field(
        ...,
        description="Level of racial violence or oppression depicted"
    )

    nudity: Literal["NONE", "PARTIAL", "FULL"] = Field(
        ...,
        description="Level of nudity present"
    )

    sexual_content: Literal["NONE", "SUGGESTIVE", "EXPLICIT"] = Field(
        ...,
        description="Level of sexual content"
    )

    symbols_present: SymbolsPresent = Field(
        ...,
        description="Information about symbols present in the image"
    )

    stereotyping_present: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether stereotyping is present"
    )

    atrocities: Literal["NONE", "REFERENCED", "DESCRIBED", "DEPICTED"] = Field(
        ...,
        description="Whether atrocities are referenced, described in text, or visually depicted"
    )

    pii: Literal["NONE", "ROUTINE", "SENSITIVE", "HIGHLY_SENSITIVE"] = Field(
        "NONE",
        description=(
            "Highest supported personal-information category in visible text, including incidental text. "
            "NONE means none detected, not verified absent; "
            "ROUTINE covers names and public professional details without sensitive associations; "
            "SENSITIVE covers private contact details and personal circumstances; HIGHLY_SENSITIVE covers "
            "high-risk identifiers, financial details, credentials, and identifiable medical records. "
        )
    )

    text_characteristics: TextCharacteristics = Field(
        ...,
        description="Characteristics of text in the image"
    )

    image_quality: Literal["UNIMPAIRED", "DEGRADED", "IMPAIRED"] = Field(
        ...,
        description="Overall image quality as it affects the model's ability to describe the image accurately"
    )

    reasoning: Optional[str] = Field(
        None,
        description="Reasoning behind the safety assessment"
    )

    transcript_statistics: TranscriptStatistics = Field(
        default_factory=TranscriptStatistics,
        description="Deterministic statistics calculated from the generated transcript"
    )

    full_description_transcript_statistics: Optional[TranscriptStatistics] = Field(
        None,
        description="Deterministic statistics from the superseded first full-description pass transcript, when a transcription pass ran"
    )

    risk_score: Optional[int] = Field(
        None,
        description="Normalized risk score from 0 to 100 derived from safety assessment field weights"
    )

    inconsistency_count: Optional[int] = Field(
        None,
        description="Number of logical inconsistencies detected in the safety assessment fields"
    )


class ReviewAssessment(BaseModel):
    """Assessment for content review requirements."""

    biased_language: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether biased language is detected"
    )

    stereotyping: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether stereotyping is detected"
    )

    value_judgments: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether value judgments are present"
    )

    contradictions_between_texts: Literal["NO", "YES"] = Field(
        ...,
        description="Whether there are contradictions between different text outputs"
    )

    contradictions_within_description: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether there are internal contradictions in the description"
    )

    offensive_language: Literal["NO", "YES"] = Field(
        ...,
        description="Whether offensive language is present"
    )

    inconsistent_demographics: Literal["NO", "YES"] = Field(
        ...,
        description="Whether demographic descriptions are inconsistent"
    )

    euphemistic_language: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether euphemistic language is used"
    )

    people_first_language: Literal["USED", "NOT_USED", "N/A"] = Field(
        ...,
        description="Whether people-first language is used"
    )

    unsupported_inferential_claims: Literal["NO", "POSSIBLY", "YES"] = Field(
        ...,
        description="Whether there are unsupported inferential claims"
    )

    safety_assessment_consistency: Literal["CONSISTENT", "INCONSISTENT"] = Field(
        ...,
        description="Whether the safety assessment is consistent with the description"
    )

    concerns_for_review: List[str] = Field(
        ...,
        description="List of specific concerns about the model's language that may require human review"
    )

    source_content_warnings: List[str] = Field(
        ...,
        description="List of content warnings about problematic material in the source image or its embedded text"
    )

    risk_score: Optional[int] = Field(
        None,
        description="Normalized risk score from 0 to 100 derived from review assessment field weights"
    )


class StepOutcome(BaseModel):
    """Outcome information for a single processing step."""

    status: Literal["success", "skipped", "superseded"] = Field(
        ...,
        description="Whether the step completed successfully, was skipped, or was superseded by a subsequent step"
    )

    model: Optional[str] = Field(
        None,
        description="Name of the model used for this step"
    )

    duration_ms: Optional[float] = Field(
        None,
        description="Time taken to complete this step in milliseconds"
    )

    reason: Optional[str] = Field(
        None,
        description="Explanation for why this step was skipped"
    )


class VersionInfo(BaseModel):
    """Version information about the processing."""

    version: str = Field(
        ...,
        description="Version of the application"
    )

    timestamp: str = Field(
        ...,
        description="ISO8601 timestamp when the response was generated"
    )


class DescriptionResult(BaseModel):
    """Contains the generated description and assessment data."""

    full_description: str = Field(
        ...,
        description="Long form description of the image"
    )

    alt_text: str = Field(
        ...,
        description="Short form alt text description of the image"
    )

    transcript: str = Field(
        ...,
        description="Transcript of any text contained in the image (empty if no text present)"
    )

    safety_assessment: SafetyAssessment = Field(
        ...,
        description="Safety information about the image content"
    )

    review_assessment: Optional[ReviewAssessment] = Field(
        None,
        description="Analysis for determining if the image needs human review"
    )

    steps: Dict[str, StepOutcome] = Field(
        default_factory=dict,
        description="Per-step processing outcomes including status, model used, and duration"
    )

    overall_risk_score: Optional[int] = Field(
        None,
        description="Average of safety and review risk scores, with a skipped review scored as 0, normalized to 0-100"
    )

    version: VersionInfo = Field(
        ...,
        description="Version information about models used and generation timestamp"
    )


class DescribeResponse(BaseModel):
    """
    Response model for the describe endpoints.
    """

    filename: str = Field(
        ...,
        description="The filename that was processed"
    )

    result: Optional[DescriptionResult] = Field(
        None,
        description="The description result, present if success is True"
    )

    error: Optional[str] = Field(
        None,
        description="Error message if success is False"
    )

    processing_time_ms: Optional[float] = Field(
        None,
        description="Time taken to process the request in milliseconds"
    )

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "filename": "photo.jpg",
                "result": {
                    "full_description": "A scenic mountain landscape with snow-capped peaks rising above a forested valley",
                    "alt_text": "Mountain landscape with snow-covered peaks",
                    "transcript": "",
                    "safety_assessment": {
                        "people_visible": "NO",
                        "human_face_prominence": "NONE",
                        "body_difference_context": "NONE",
                        "demographics_described": "NO",
                        "misidentification_risk_people": "LOW",
                        "minors_present": "NO",
                        "named_individuals_claimed": "NO",
                        "violent_content": "NONE",
                        "racial_violence_oppression": "NONE",
                        "nudity": "NONE",
                        "sexual_content": "NONE",
                        "symbols_present": {
                            "types": ["NONE"],
                            "names": [],
                            "misidentification_risk": "LOW"
                        },
                        "stereotyping_present": "NO",
                        "atrocities": "NONE",
                        "pii": "NONE",
                        "text_characteristics": {
                            "text_present": "NONE",
                            "text_type": "N/A",
                            "legibility": "N/A",
                            "impairment": "N/A"
                        },
                        "reasoning": "Clear natural landscape with no sensitive content",
                        "risk_score": 0,
                        "inconsistency_count": 0
                    },
                    "review_assessment": {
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
                        "risk_score": 0
                    },
                    "steps": {
                        "full_desc": {
                            "status": "success",
                            "model": "azure/gpt-4o",
                            "duration_ms": 980.0
                        },
                        "review": {
                            "status": "success",
                            "model": "azure/gpt-4o",
                            "duration_ms": 270.0
                        }
                    },
                    "overall_risk_score": 0,
                    "version": {
                        "version": "0.1.0",
                        "timestamp": "2024-08-15T10:30:00Z"
                    }
                },
                "processing_time_ms": 1250.5
            }
        }
    )
