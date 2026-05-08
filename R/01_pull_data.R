## 01_pull_data.R
## Pull team-game box scores for the 2025-26 regular season via hoopR.
## Caches a CSV in data/ so we never re-hit the network during analysis.

suppressPackageStartupMessages({
  library(hoopR)
  library(dplyr)
})

set.seed(4052)
cache_path <- "data/team_box_2025_26.csv"

if (file.exists(cache_path)) {
  message("cache hit: ", cache_path)
  tb <- read.csv(cache_path, stringsAsFactors = FALSE)
} else {
  message("fetching team box scores from hoopR...")
  tb <- hoopR::load_nba_team_box(seasons = 2026)  # hoopR uses end-year (2026 = 2025-26)
  tb <- tb |>
    dplyr::filter(season_type == 2)               # 2 = regular season
  write.csv(tb, cache_path, row.names = FALSE)
  message("cached ", nrow(tb), " rows to ", cache_path)
}

cat("\n--- shape ---\n")
cat("rows:", nrow(tb), " cols:", ncol(tb), "\n")
cat("\n--- columns ---\n")
print(colnames(tb))
cat("\n--- date range ---\n")
print(range(as.Date(tb$game_date)))
cat("\n--- W/L counts ---\n")
print(table(tb$team_winner))
