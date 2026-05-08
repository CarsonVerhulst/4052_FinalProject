# Predicting NBA team scoring from pre-game features

STAT 4052 final project. Carson Verhulst and Mia Oleshko, Spring 2026.

The project builds 14 pre-game features for each team-game in the 2025-26 NBA regular season and compares OLS, Lasso, and Random Forest at predicting `team_score`. Final report: `report.pdf`.

## Reproduce

```r
# from project root, with R 4.5+ and packages: hoopR, glmnet, randomForest,
# MASS, dplyr, ggplot2, tidyr, knitr, rmarkdown
Rscript R/01_pull_data.R       # fetch + cache team box scores via hoopR
Rscript R/02_features.R        # build rolling-10 pre-game features
Rscript R/03_split_eda.R       # train/test split, EDA, Box-Cox
Rscript R/04_models.R          # fit OLS, Lasso (CV), RF (OOB-tuned mtry)
Rscript R/05_evaluate.R        # held-out test metrics + figures
Rscript R/06_cv_compare.R      # 10-fold CV with paired t-tests
Rscript R/07_temporal_split.R  # temporal-split robustness check
Rscript -e 'rmarkdown::render("report.Rmd")'  # knit the PDF
```

## Layout

- `R/` — analysis scripts, run in order
- `data/` — cached CSVs and saved fits
- `figures/` — generated PNGs used in the report
- `report.Rmd` / `report.pdf` — the writeup

## Data

Team box scores pulled from ESPN's NBA feed via the [`hoopR`](https://hoopR.sportsdataverse.org) R package on May 6, 2026. All-Star Weekend exhibition games (Team Stars, Team Stripes, World) were filtered out (they appear in the regular-season feed with non-standard team IDs).
