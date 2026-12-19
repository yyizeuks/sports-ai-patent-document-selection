# Data and code for: Stable across Seeds, yet Sensitive to Choices: Verifying Document Selection in Sports Artificial Intelligence Patents

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25418098.svg)](https://doi.org/10.5281/zenodo.25418098)

**Authors:** Youngbin Kim<sup>1</sup>, Doug Hyun Han<sup>2</sup>, and Jea Woog Lee<sup>3</sup>
(corresponding author: yyizeuks@cau.ac.kr, ORCID [0000-0001-8112-407X](https://orcid.org/0000-0001-8112-407X))

<sup>1</sup> Graduate School of Advanced Imaging Science, Multimedia and Film, Chung-Ang University, Seoul, Republic of Korea<br>
<sup>2</sup> Department of Psychiatry, Chung-Ang University Hospital, Seoul, Republic of Korea<br>
<sup>3</sup> College of Sport Sciences, Chung-Ang University, Anseong, Republic of Korea

This repository accompanies the manuscript *Stable across Seeds, yet Sensitive to Choices: Verifying Document Selection in Sports Artificial Intelligence Patents* (submitted). It provides the record index of the analyzed patent publications, the Python scripts for the base-corpus and subset analyses, and the saved result files.

## Contents

| Path | Content |
|---|---|
| `data/record_index_S0_11669.csv` | The 11,669 patent publication records retained after intake preprocessing: identifiers, publication dates, source-ledger links, and membership flags for the base corpus and the S2 and S3 subsets |
| `data/DATA_DICTIONARY.md` | Column definitions and counts |
| `code/` | Analysis scripts (Python 3.11) and `requirements.txt` |
| `results/` | Saved outputs of the scripts (JSON) and the environment record of the base-corpus fits |

## Corpus summary

| Set | Documents | Definition | Flag in the index |
|---|---:|---|---|
| Intake set (S0) | 11,669 | 11,937 exported records minus 268 removed at intake: 6 with malformed date strings, 256 whose title and body duplicate an earlier record, 3 with fewer than 10 tokens, and 3 with fewer than three dictionary terms | all rows |
| Base corpus | 11,407 | publication dates from 2014-01-01 to 2026-05-31 and the documented working-field corrections; 7,199 vocabulary terms | `in_S1_PERIOD` |
| S2 | 1,602 | sports signal and AI signal in the supplied title and body | `in_S2_DUAL_TEXT` |
| S3 | 874 | S2 rule plus the sports signal in the title | `in_S3_TITLE` |

S2 and S3 are rule-based lexical subsets of the base corpus, not human relevance judgments. The records come from the WIPO PATENTSCOPE Database (see [Data source and terms](#data-source-and-terms)).

## Scripts

Run the scripts from the repository root in the order below. Intermediate files are written to `work/`; new outputs can be compared with the archived files in `results/`.

| Step | Script | Output | Computation |
|---|---|---|---|
| 1 | `prepare_s0.py` | `S0.pkl` | 11,669-document table from a workbook or CSV with the index columns plus `patent_title` and `patent_content` |
| 2 | `stage_v15_prep.py` | `inputs.pkl`, `eda_summary.json` | Base corpus and dictionary: lowercase alphabetic tokens, WordNet lemmatization, general and patent stopwords, gensim phrases (min_count 20, threshold 15), dictionary filtering (no_below 5, no_above 0.5) |
| 3 | `recompute_base.py` | `base_k8.json` | Base-corpus NMF (K = 8, nndsvda, seeds 0–4): seed-pair ARI, Cv and NPMI, topics with hard-W counts and mass shares, 2018–2025 growth under three conventions, shortlists, capacity agreement |
| 4 | `make_tfidf.py` | `X_tfidf.npz` | Base-corpus TF-IDF matrix (11,407 × 7,199) used in steps 5–7 |
| 5 | `ksweep_base_nmf.py` | `ksweep_base_nmf.json` | NMF topic-count sweep (K = 5–10, 12, 14, 16, 20; seeds 0–4) |
| 6 | `base5_k8.py` | `base5_k8.json` | LDA, NMF, KMeans-TFIDF, Doc2Vec-KMeans, and BERTopic-Doc2Vec on the base corpus (K = 8, seeds 0–4) |
| 7 | `recompute_subsets.py`, `restrict_refit_seeds.py`, `shortlists_norm.py`, `hardq_k8.py`, `window_endpoints.py` | `subsets_k8.json`, `restrict_refit_seeds.json`, `shortlists_norm.json`, `hardq_k8.json`, `window_endpoints.json` | S2 and S3 refits, restriction-versus-refit ARI, normalized-W and hard-q conventions, S2 topics, growth endpoints, 2018–2022 window |
| 8 | `s2_union_cost.py` | – | S2 seed-0 review-set sizes under the two assignment conventions (function; prints `results/s2_union_cost.json`) |
| 9 | `fig_workflow.py`, `fig2_corpus.py`, `fig_landscape.py`, `fig5_regen.py` | PNG files | Manuscript figures from the result files (copy the JSON files from `results/` to `work/` if steps 3–7 were not run) |

Three result files hold values computed from the saved seed-0 base-corpus fit and are archived as values: `extra_checks.json` (additional checks quoted in the manuscript), `growth_seed0_raw.json` (full-precision growth values), and `landscape_k8_seed0.json` (plotting values of the topic-landscape figure). The comparison with the preliminary 4,768-document analysis in `recompute_base.py` needs that analysis's outputs, which are not part of this archive; without them the script records the comparison as unavailable and computes everything else.

## Reproducing the analysis

1. Use Python 3.11 and install the recorded versions: `pip install -r code/requirements.txt`, then `python -m nltk.downloader stopwords wordnet omw-1.4`.
2. This archive does not redistribute the titles and abstracts. Retrieve them for the listed publication numbers from the WIPO PATENTSCOPE Database, and save a workbook (sheet `S0_11669`) or CSV containing the index columns plus `patent_title` and `patent_content` as `data/Sport_AI_Merged_S0_11669.xlsx`, or pass its path to `prepare_s0.py`.
3. Run the scripts in the order above.

Verification: in the recorded environment (Python 3.11, numpy 2.4.4, scipy 1.17.1, pandas 3.0.2, scikit-learn 1.8.0, gensim 4.4.0, nltk 3.10.3), running steps 1–5 and 7 on the authors' copy of the S0 workbook reproduced the archived `eda_summary.json`, `base_k8.json`, `ksweep_base_nmf.json`, `subsets_k8.json`, `restrict_refit_seeds.json`, `shortlists_norm.json`, `hardq_k8.json`, and `window_endpoints.json`. The only differences were recorded run times and the comparison with the preliminary analysis, whose outputs are not included. `base5_k8.py`, which also requires BERTopic and UMAP, was not re-run for this check.

## Data source and terms

Patent records: WIPO PATENTSCOPE Database. WIPO bears no responsibility for the integrity or accuracy of the data contained herein. The [PATENTSCOPE Terms of Use](https://www.wipo.int/en/web/patentscope/data/terms_patentscope) do not permit bulk redistribution of the database contents, so the record index lists publication numbers, dates, and analysis flags only and contains no titles, abstracts, or other text fields.

## License

The code in `code/` and the result files in `results/` are released under the MIT License (`LICENSE`). The record index in `data/` is provided for verification and research reuse; use of the underlying patent records is governed by the PATENTSCOPE Terms of Use.

## Citation

Please cite the manuscript and this archive:

Kim, Y., Han, D. H., & Lee, J. W. (2026). *Data and code for: Stable across Seeds, yet Sensitive to Choices: Verifying Document Selection in Sports Artificial Intelligence Patents* (Version 1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25418098

DOI of version 1.0.0: [10.5281/zenodo.25418098](https://doi.org/10.5281/zenodo.25418098); DOI of all versions: [10.5281/zenodo.25418097](https://doi.org/10.5281/zenodo.25418097). GitHub's "Cite this repository" button uses `CITATION.cff`.

## Funding

This work was supported by the Ministry of Education of the Republic of Korea and the National Research Foundation of Korea (NRF-2024S1A5A2A03040421).
