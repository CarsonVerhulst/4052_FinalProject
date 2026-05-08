## 03_split_eda.R
## 80/20 train/test split (by game_id, not row), EDA on the training set,
## Box-Cox check on response.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(MASS)   # boxcox
})

set.seed(4052)

f <- read.csv("data/features.csv", stringsAsFactors = FALSE)
predictors <- c("is_home","b2b","rest_days","game_num",
                "team_pts_l10","team_pts_allow_l10","team_efg_l10",
                "team_tov_l10","team_orb_l10","team_pace_l10",
                "opp_pts_l10","opp_pts_allow_l10","opp_efg_l10","opp_pace_l10")

## --- split by game_id so both teams of a game land in the same set ---
games  <- unique(f$game_id)
n_test <- round(0.2 * length(games))
test_g <- sample(games, n_test)

train <- f[!f$game_id %in% test_g, ]
test  <- f[ f$game_id %in% test_g, ]

cat(sprintf("train: %d rows (%d games)\n", nrow(train), length(unique(train$game_id))))
cat(sprintf("test:  %d rows (%d games)\n", nrow(test),  length(unique(test$game_id))))

## --- EDA on training set only ---
cat("\n--- response (train) ---\n"); print(summary(train$team_score))
cat("\n--- predictor summary (train, numeric) ---\n")
print(round(sapply(train[, predictors], function(v) c(mean=mean(v), sd=sd(v))), 2))

cat("\n--- correlations with response (train) ---\n")
print(round(sort(sapply(train[, predictors],
                        function(v) cor(v, train$team_score))), 3))

## --- distribution plots ---
ggsave("figures/01_response_hist.png",
       ggplot(train, aes(team_score)) +
         geom_histogram(bins = 30, fill = "steelblue", colour = "white") +
         labs(title = "Distribution of team_score (train)",
              x = "Points scored", y = "Count") +
         theme_minimal(),
       width = 6, height = 4, dpi = 120)

## --- Box-Cox on the response ---
ols_full <- lm(team_score ~ ., data = train[, c("team_score", predictors)])
png("figures/02_boxcox.png", width = 700, height = 450, res = 120)
bc <- MASS::boxcox(ols_full, lambda = seq(-2, 3, by = 0.1), plotit = TRUE)
dev.off()

idx <- which.max(bc$y)
lam_hat   <- bc$x[idx]
lam_ci_lo <- min(bc$x[bc$y >= max(bc$y) - 0.5 * qchisq(0.95, 1)])
lam_ci_hi <- max(bc$x[bc$y >= max(bc$y) - 0.5 * qchisq(0.95, 1)])
cat(sprintf("\nBox-Cox lambda hat = %.2f, 95%% CI [%.2f, %.2f]\n",
            lam_hat, lam_ci_lo, lam_ci_hi))
cat("--> lambda = 1 in CI?  ",
    (1 >= lam_ci_lo) && (1 <= lam_ci_hi), "(if TRUE, no transformation needed)\n")

## --- save splits ---
write.csv(train, "data/train.csv", row.names = FALSE)
write.csv(test,  "data/test.csv",  row.names = FALSE)
cat("\nwrote data/train.csv and data/test.csv\n")
