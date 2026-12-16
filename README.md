# Data and code: "Do Developers Still Need Publishers? Generative AI and Self-Publishing on Steam"

Bachelor's thesis, Victor Jonathan Dessin, ISTO, LMU Munich. Supervisor: Sophia Wetzler.

## Structure
```
01_Data/
  01_Raw/01_Base_dataset/games.csv                         Steam Games Dataset (Fronkon Games 2026), state of early March 2026
  01_Raw/02_Steam_store_collection/                        own collection from the Steam store, 5-7 November 2026
      storepages.csv.gz            one row per store page: page status, user tags (vote order), AI disclosure text
      appdetails_new_games.csv.gz  games released from 1 March 2026 on (publisher history for the broad definition)
      review_histograms.csv.gz     monthly positive / negative user reviews per game
  02_Analysis_table/analysis_table.csv.gz                  one row per game (146,700 rows); all analyses start here
02_Code/
  config.toml          all definitions (sample period, AI diffusion date, post period, self-publishing thresholds,
                       price and prior-release classes, robustness settings, paths, collection rate limits)
  settings.py, base_dataset.py, names.py   shared helpers (config, loading games.csv, developer/publisher name keys)
  01_Collection/       01_scrape.py (requests, cache, resume), steam.py (endpoints, parsers), http_client.py,
                       02_export.py (response cache -> files in 01_Raw/02_Steam_store_collection)
  02_Preparation/      01_build_analysis_table.py, rules.py (self-publishing classification, AI keywords, categories)
  03_Analysis/         one script per thesis chapter; results in 03_Results/03_Robustness_and_checks
  04_Tables_and_figures/  01_tables.py (formatted tables), 02_figures.py (figures)
  run_all.py, requirements.txt
03_Results/
  01_Tables/           Table_02.csv ... Table_D3.csv (layout and rounding as in the thesis), Text_numbers.csv
  02_Figures/          Figure_1 ... Figure_6 (.png)
  03_Robustness_and_checks/  unrounded results behind every table and figure (table_XX.csv, figure_X_data.csv)
04_Thesis/             final PDF
```

## Software
Python 3.12.0 with pandas 3.1.0, NumPy 2.5.4, pyfixest 0.60.0 (regressions, clustered SEs, logit), SciPy 1.18.1
(t- and F-tests) and matplotlib 3.11.2 (figures). Preparation also uses RapidFuzz 3.14.6 (name similarity);
the collection uses requests 2.34.2, Beautiful Soup 4.15.0 and lxml 6.1.3. Versions are pinned in
`02_Code/requirements.txt`. Figures use Times New Roman (falls back to Liberation Serif / a serif font).

## How to reproduce
```
cd 02_Code
pip install -r requirements.txt
python run_all.py             # all analyses, tables and figures from the analysis table (about 25 s)
python run_all.py --rebuild   # also rebuilds the analysis table from 01_Data/01_Raw first (about 50 s in total)
```
Run order (each script can also be run on its own from its folder, in this order):

| Step | Script | Input -> output |
|---|---|---|
| 1 | 01_Collection/01_scrape.py | Steam store -> response cache and parsed part files (not included; not needed to reproduce) |
| 2 | 01_Collection/02_export.py | response cache -> 01_Data/01_Raw/02_Steam_store_collection/*.csv.gz |
| 3 | 02_Preparation/01_build_analysis_table.py | games.csv + store collection -> 01_Data/02_Analysis_table/analysis_table.csv.gz |
| 4 | 03_Analysis/01_sample_and_descriptives.py ... 09_sensitivity_checks.py | analysis table -> 03_Results/03_Robustness_and_checks |
| 5 | 04_Tables_and_figures/01_tables.py, 02_figures.py | results -> 03_Results/01_Tables, 02_Figures |

Steps 1 and 2 are documented for completeness. The collection sent about 250,000 requests over two days;
`run_all.py` never runs it. The original collection ran the store search and appdetails in a second, parallel
process ("lane"); `01_scrape.py` runs all tasks in one sequential process with the same endpoints, parsers,
rate limits, caching and resume logic. All results can be reproduced from the analysis table (step 4 onward),
or from the raw files (step 3 onward). Rebuilding the analysis table gives a file identical to the one used
for the thesis on every column and row.

## Tables and figures
| Thesis | Script (02_Code/) | Output (03_Results/) |
|---|---|---|
| Table 1 | conceptual (overview of hypotheses), no code | – |
| Table 2 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_02.csv |
| Table 3 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_03.csv |
| Table 4 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_04.csv |
| Table 5 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_05.csv |
| Table 6 | 03_Analysis/02_h0.py | 01_Tables/Table_06.csv |
| Table 7 | 03_Analysis/03_h1_did.py | 01_Tables/Table_07.csv |
| Table 8 | 03_Analysis/03_h1_did.py | 01_Tables/Table_08.csv |
| Table 9 | 03_Analysis/05_robustness.py | 01_Tables/Table_09.csv |
| Table 10 | 03_Analysis/06_publisher_checks.py | 01_Tables/Table_10.csv |
| Table 11 | 03_Analysis/07_exploratory.py | 01_Tables/Table_11.csv |
| Table 12 | 03_Analysis/07_exploratory.py | 01_Tables/Table_12.csv |
| Table A1 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_A1.csv |
| Table A2 | 03_Analysis/01_sample_and_descriptives.py | 01_Tables/Table_A2.csv |
| Table A3 | conceptual (variable definitions), no code | – |
| Table B1 | 03_Analysis/04_h1_event_study.py | 01_Tables/Table_B1.csv |
| Table B2 | 03_Analysis/05_robustness.py | 01_Tables/Table_B2.csv |
| Table B3 | 03_Analysis/03_h1_did.py | 01_Tables/Table_B3.csv |
| Table C (C1) | 03_Analysis/06_publisher_checks.py | 01_Tables/Table_C1.csv |
| Table D1 | 03_Analysis/07_exploratory.py | 01_Tables/Table_D1.csv |
| Table D2 | 03_Analysis/07_exploratory.py | 01_Tables/Table_D2.csv |
| Table D3 | 03_Analysis/07_exploratory.py | 01_Tables/Table_D3.csv |
| Figure 1 | 03_Analysis/01_sample_and_descriptives.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_1.png |
| Figure 2 | 03_Analysis/01_sample_and_descriptives.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_2.png |
| Figure 3 | 03_Analysis/01_sample_and_descriptives.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_3.png |
| Figure 4 | 03_Analysis/04_h1_event_study.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_4.png |
| Figure 5 | 03_Analysis/07_exploratory.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_5.png |
| Figure 6 | 03_Analysis/07_exploratory.py (data), 04_Tables_and_figures/02_figures.py | 02_Figures/Figure_6.png |
| Numbers in the text | 03_Analysis/08_text_numbers.py | 01_Tables/Text_numbers.csv |

All formatted tables are produced by `04_Tables_and_figures/01_tables.py` from the files in
`03_Results/03_Robustness_and_checks`. Hypotheses: H0 = share of self-published games before and after AI
diffusion; H1 = difference-in-differences by the publishing mode of the developer's previous game.

## Notes on the results
- Table 6, column (4): the logit is estimated on the 78,393 games that also have a price class and a known
  number of prior releases (columns 2 and 3: 78,400), with 52,826 developer clusters.
- Table C1: publisher names that pandas reads as missing ("None", "N/A", "NA", "null") count as one publisher
  in Table C1 and Table 10, Panel A.

## Definitions as implemented (02_Preparation/rules.py)
- Own label (main definition, `own_labels_at_release`): a publisher name that name matching classifies as
  third party counts as the developer's own label for a game if, among the publisher's strictly earlier
  non-playtest releases (same-day releases do not count), either there is none, or the set of developers listed on
  *all* of these earlier releases (their intersection) contains at least one developer of the current game.
  Developer and publisher names are compared as case- and punctuation-insensitive keys. If only some of several
  publishers are own labels, the game is co-published.
- Name matching (`same_studio`): normalised names (generic words such as "Studio", "Games" removed) score 100 if
  the shorter one has at least five characters and is the beginning of the other; otherwise the maximum of
  RapidFuzz ratio and token-set ratio; a score of at least 90 counts as the same studio.
- Same publishing group (`in_house_group`): normalised/fuzzy name match or co-published, and the publisher is among
  the largest 5% of publishers with a third-party game by number of releases 2018-2025.

## Additional sensitivity and validation checks
Not reported in the thesis tables; they change no definition, default or thesis result.

| Check | Script | Output (03_Results/) |
|---|---|---|
| Own label: each earlier release shares >= 1 developer with the current game (instead of the intersection) | 03_Analysis/09_sensitivity_checks.py | 01_Tables/Table_robust_own_label_alt.csv |
| Same publishing group with publisher counts and threshold from 2018-2022 only | 03_Analysis/09_sensitivity_checks.py | 01_Tables/Table_robust_inhouse_pre2023.csv |
| Name matching without the five-character prefix rule; pairs matched only by that rule | 03_Analysis/09_sensitivity_checks.py | 01_Tables/Table_robust_no_prefix_rule.csv, validation_prefix_matches.csv |
| Without games (or previous games) with more than one listed developer | 03_Analysis/09_sensitivity_checks.py | 01_Tables/Table_robust_multidev.csv |
| Counts behind all of the above, developer-identity splitting, review-window coverage and truncation | 03_Analysis/09_sensitivity_checks.py | 03_Robustness_and_checks/sensitivity_checks_report.txt |
| Missing key fields, release-date range, classification shares (printed; asserts) | 02_Preparation/01_build_analysis_table.py (`validation_report`) | console output of `run_all.py --rebuild` |

Each table row reports the PrevPub x Post coefficient without controls (Table 8, column 1) and with quarter and
category fixed effects, price and prior-release classes (column 3), SEs clustered by developer, N and developers.

## Not included
- API keys (.env): not needed; all endpoints used by the collection are public.

## HonestDiD sensitivity analysis (Appendix B)

Robust confidence intervals for the event-study effects under violations of parallel trends (Rambachan & Roth 2023),
based on the unconditional event study (Table B1, column 1; Figure 4).

1. `03_Analysis/10_honestdid_export.py` (part of `run_all.py`) writes the 2018–2021 and 2023–2025 coefficients and
   their developer-clustered covariance to `03_Robustness_and_checks/honestdid_es_{beta,vcov}.csv`.
2. `03_Analysis/11_honestdid.R` is run separately with R (packages HonestDiD, highs, ggplot2; about 5 minutes):
   `Rscript 02_Code/03_Analysis/11_honestdid.R` from the repository root.

| Output | Content |
|---|---|
| `01_Tables/Table_B4_honestdid.csv` | robust 95% CIs (pp) for the average 2024–25 effect, relative magnitudes M̄ = 0–2 and smoothness M = 0–0.02 |
| `01_Tables/Table_B4_honestdid_breakdown.csv` | breakdown values for the average 2024–25 effect and each post year |
| `02_Figures/Figure_B2_honestdid_rm.png`, `Figure_B3_honestdid_sd.png` | sensitivity plots |
| `03_Robustness_and_checks/honestdid_ci.csv` | all CIs, all targets |

Breakdown values for the average 2024–25 effect: M̄ = 0.61 and M = 0.005 (0.5 pp per year²).

