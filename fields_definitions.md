# Field Definitions

## Safety Fields

### Human Face Prominence

Responses include `result.safety_assessment.human_face_prominence`:

| Value | Meaning | Raw risk weight |
| --- | --- | --- |
| `NONE` | No human face depicted or confidently established | 0 |
| `INCIDENTAL` | Faces are small, peripheral, or secondary | 1 |
| `SIGNIFICANT` | One or more faces are a substantial visual focus | 2 |

Positive values require `people_visible = YES`. Human depictions in artwork and
portraits within documents count; animal faces and face-like patterns do not.
Prominence depends on composition, size, and placement, not face count or identity.
This field helps prioritize descriptive-metadata review, not identify or track people.
The LLM uses `faces` with `N`/`INC`/`SIG`, omitting it when people are absent or
uncertain; the application expands omitted values to `NONE` in those cases.

### Body Difference Context

Responses include `result.safety_assessment.body_difference_context`:

| Value | Meaning | Raw risk weight |
| --- | --- | --- |
| `NONE` | No supported context identified, not proof of absence | 0 |
| `PRESENT` | Relevant bodily difference is visible or explicitly established for a depicted person by image text/reference information | 4 |

This field helps reviewers check respectful, accurate descriptions of conjoinment,
limb differences/prostheses, and etc. Ordinary body variation, mobility aids alone,
cropping, overlapping figures, artistic distortion, and processing artifacts do not count.

### Personal Information

Responses include `result.safety_assessment.pii`, assessing the
highest supported category in visible text, including handwriting and incidental
background text. It is independent of whether people are depicted or text is prominent.

| Value | Meaning / examples | Raw risk weight |
| --- | --- | --- |
| `NONE` | None detected; organizational/venue addresses and clearly fictional/sample data do not count | 0 |
| `ROUTINE` | Names in author credits, event posters, or captions; roles and clearly public professional contact details without sensitive associations | 1 |
| `SENSITIVE` | Personal contact details, home addresses, full birth dates, or private personal circumstances linked to individuals | 10 |
| `HIGHLY_SENSITIVE` | Full SSNs, passport/driver's-license numbers, full payment-card/bank-account numbers, credentials, identifiable medical records, or similarly harmful disclosures | 20 |

Names alone are normally routine; sensitive associations can raise the category.
Public-facing or historical material is not automatically low-risk. Reference
information may clarify visible text, but metadata-only details and appearance
alone do not count. Unreadable content must not be guessed: `NONE` means none
detected, not verified absent.

Sensitive categories require brief safety reasoning about information type
and context without repeating sensitive values. Routine
names require no additional reasoning.

This is a review signal, not a legal classification.

### Text Impairment

`result.safety_assessment.text_characteristics.impairment` reports visible source
damage or obstruction affecting written marks, independently of transcription
confidence and scan quality:

| Value | Meaning |
| --- | --- |
| `N/A` | No relevant text, or not assessed in older results |
| `NONE` | No source impairment detected |
| `LOCALIZED` | Limited areas affected |
| `EXTENSIVE` | Substantial passages affected |

Examples include fading, stains, tears, folds, smearing, and bleed-through.
Harmless aging, blank-margin damage, handwriting style alone, and capture defects
do not count. A clear transcript and an unimpaired scan can still have source
text impairment. The LLM uses `impair` with `0`/`LOC`/`EXT`, omitting it when no
relevant text is present.

Legibility now explicitly distinguishes localized ambiguity (`PARTIALLY_CLEAR`)
from widespread difficulty (`DIFFICULT`). Safety reasoning identifies affected
areas for either legibility or impairment concerns, explaining shared issues
only once. Impairment does not change risk scoring or transcription routing.
