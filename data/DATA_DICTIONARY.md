# Data dictionary: `record_index_S0_11669.csv`

One row per patent publication record retained after intake preprocessing (11,669 rows), sorted by `analysis_order`. UTF-8, comma-separated, header in the first row. Text fields of the source export (titles, abstracts, link and classification fields) are not included; see the README section *Data source and terms*.

| Column | Definition |
|---|---|
| `analysis_order` | Position in the analysis list (1–11,669). The scripts sort documents by this value. |
| `record_uid` | Unique identifier of the record in the source ledger (`source_row_<n>`). |
| `source_row` | Row identifier of the record in the merged source ledger; links the record across the analysis files. It is not a spreadsheet row number. |
| `patent_number` | Publication number as exported (text; leading zeros preserved). |
| `patent_nation` | Jurisdiction (publishing office) code as exported. |
| `date` | Publication date used in the analysis (YYYY-MM-DD). |
| `year` | Publication year used in the analysis. |
| `patent_date` | Publication date string as exported (DD.MM.YYYY). |
| `source_batch` | Export batch label in the merged source ledger: `BASELINE` (4,768 rows) or `UPDATE` (6,901 rows). |
| `source_file` | Name of the export file the record came from. |
| `source_file_row` | Row number of the record in that export file. |
| `in_S1_PERIOD` | `True` for the 11,407 documents of the base corpus. |
| `in_S2_DUAL_TEXT` | `True` for the 1,602 documents of subset S2 (rule-based; not a human relevance judgment). |
| `in_S3_TITLE` | `True` for the 874 documents of subset S3 (rule-based; not a human relevance judgment). |

Checks: `record_uid`, `analysis_order`, and `patent_number` are unique; every S3 document is in S2, and every S2 document is in the base corpus.

Jurisdictions with the most records: CN 7,424; US 1,076; KR 932; WO 820; IN 470; JP 366; EP 289. Base-corpus publication dates run from 2014-01-01 to 2026-05-29.
