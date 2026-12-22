# Data Dictionary

The supplied CSV contains 45,164 rows and the following ten fields. Only the review text and rating are used in the model.

| Column | Description | Modeling usage |
|---|---|---|
| Id | Review record identifier | Not used |
| ProductId | Product identifier | Not used; possible future grouped splitting |
| UserId | Reviewer identifier | Not used; possible future grouped splitting |
| ProfileName | Reviewer display name | Not used |
| HelpfulnessNumerator | Helpfulness positive-vote count | Not used |
| HelpfulnessDenominator | Helpfulness total-vote count | Not used |
| Score | Numeric rating from 1 to 5 | Source of target labels |
| Time | Review timestamp field | Not used |
| Summary | Review title or summary | Not used |
| Text | Full review body | Sole input feature |

## Derived fields

- `text`: normalized review text with HTML markup removed, entities decoded, and casing and whitespace standardized.
- `label`: 0 (negative) or 1 (positive) for binary sentiment; 1–5 for exact-rating prediction.

Raw review records, reviewer identifiers, and names are not redistributed. Dataset provenance and public redistribution rights have not been independently verified.
