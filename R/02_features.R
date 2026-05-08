## 02_features.R
## Build pre-game features for predicting team_score.
## Strict rule: every predictor must use only info available BEFORE tipoff.

suppressPackageStartupMessages({
  library(dplyr)
})

set.seed(4052)
WINDOW <- 10  # rolling-window length

raw <- read.csv("data/team_box_2025_26.csv", stringsAsFactors = FALSE)

## Drop All-Star weekend exhibition games (Team Stars / Team Stripes / World).
## hoopR uses ESPN ids: real NBA franchises are 1..30; exhibitions are 6-digit.
raw <- raw |> dplyr::filter(team_id <= 30, opponent_team_id <= 30)

## --- per-row derived stats (post-game, used to BUILD rolling features) ---
d <- raw |>
  mutate(
    game_date = as.Date(game_date),
    is_home   = ifelse(team_home_away == "home", 1L, 0L),
    efg       = (field_goals_made + 0.5 * three_point_field_goals_made) /
                  pmax(field_goals_attempted, 1),
    poss      = field_goals_attempted + 0.44 * free_throws_attempted +
                  turnovers - offensive_rebounds,
    pts_for   = team_score,
    pts_allow = opponent_team_score
  ) |>
  arrange(team_id, game_date)

## --- helper: mean of the k prior values, NA if not enough history ---
lag_roll_mean <- function(x, k) {
  n <- length(x); out <- rep(NA_real_, n)
  for (i in seq_len(n)) if (i > k) out[i] <- mean(x[(i - k):(i - 1)])
  out
}

## --- team rolling form (last WINDOW games, EXCLUDING the current game) ---
team_form <- d |>
  group_by(team_id) |>
  mutate(
    team_pts_l10        = lag_roll_mean(pts_for,    WINDOW),
    team_pts_allow_l10  = lag_roll_mean(pts_allow,  WINDOW),
    team_efg_l10        = lag_roll_mean(efg,        WINDOW),
    team_tov_l10        = lag_roll_mean(turnovers,  WINDOW),
    team_orb_l10        = lag_roll_mean(offensive_rebounds, WINDOW),
    team_pace_l10       = lag_roll_mean(poss,       WINDOW),
    rest_days           = as.integer(game_date - dplyr::lag(game_date)),
    game_num            = row_number()
  ) |>
  ungroup() |>
  mutate(
    rest_days = pmin(rest_days, 7L),  # cap at a week to tame all-star break
    b2b       = ifelse(rest_days == 1L, 1L, 0L)
  )

## --- opponent rolling form: same table, joined by opponent_team_id + date ---
opp_form <- team_form |>
  select(team_id, game_date,
         opp_pts_l10        = team_pts_l10,
         opp_pts_allow_l10  = team_pts_allow_l10,
         opp_efg_l10        = team_efg_l10,
         opp_pace_l10       = team_pace_l10)

features <- team_form |>
  left_join(opp_form,
            by = c("opponent_team_id" = "team_id", "game_date" = "game_date")) |>
  select(
    ## --- response ---
    team_score,
    ## --- pre-game predictors ---
    is_home, b2b, rest_days, game_num,
    team_pts_l10, team_pts_allow_l10, team_efg_l10,
    team_tov_l10, team_orb_l10, team_pace_l10,
    opp_pts_l10, opp_pts_allow_l10, opp_efg_l10, opp_pace_l10,
    ## --- ids kept for diagnostics, dropped before modeling ---
    game_id, game_date, team_abbreviation, opponent_team_abbreviation
  ) |>
  filter(!if_any(c(team_pts_l10, opp_pts_l10, rest_days), is.na))

cat("rows after warmup filter:", nrow(features), "\n")
cat("response summary:\n"); print(summary(features$team_score))
cat("\nfirst 6 rows (modeling cols only):\n")
print(head(features |> select(-game_id, -game_date,
                              -team_abbreviation, -opponent_team_abbreviation), 6))

write.csv(features, "data/features.csv", row.names = FALSE)
cat("\nwrote data/features.csv (", nrow(features), "rows,",
    ncol(features), "cols)\n")
