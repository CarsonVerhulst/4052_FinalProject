## 07_temporal_split.R
## Robustness check: redo the comparison with a TEMPORAL split instead of
## random. Train on games before CUTOFF, test on games on/after CUTOFF.
## Cutoff is picked so that ~80% of rows land in train, matching the original
## random-split sizes.

suppressPackageStartupMessages({
  library(dplyr)
  library(glmnet)
  library(randomForest)
})

set.seed(4052)

f <- read.csv("data/features.csv", stringsAsFactors = FALSE)
f$game_date <- as.Date(f$game_date)

predictors <- c("is_home","b2b","rest_days","game_num",
                "team_pts_l10","team_pts_allow_l10","team_efg_l10",
                "team_tov_l10","team_orb_l10","team_pace_l10",
                "opp_pts_l10","opp_pts_allow_l10","opp_efg_l10","opp_pace_l10")

## --- pick cutoff at the 80th-percentile date ---
cutoff <- as.Date(quantile(f$game_date, 0.80, type = 1))
cat(sprintf("temporal cutoff: %s\n", cutoff))

train <- f[f$game_date <  cutoff, ]
test  <- f[f$game_date >= cutoff, ]
cat(sprintf("train: %d rows  (%s to %s)\n",
            nrow(train), min(train$game_date), max(train$game_date)))
cat(sprintf("test:  %d rows  (%s to %s)\n",
            nrow(test),  min(test$game_date),  max(test$game_date)))

X_tr <- as.matrix(train[, predictors]); y_tr <- train$team_score
X_te <- as.matrix(test[,  predictors]); y_te <- test$team_score

## --- (1) OLS ---
ols <- lm(team_score ~ ., data = train[, c("team_score", predictors)])
p_ols <- predict(ols, newdata = test)

## --- (2) Lasso (lambda picked by inner CV on temporal train) ---
cvl  <- cv.glmnet(X_tr, y_tr, alpha = 1, nfolds = 10)
p_lasso_1se <- as.numeric(predict(cvl, X_te, s = "lambda.1se"))
p_lasso_min <- as.numeric(predict(cvl, X_te, s = "lambda.min"))
nz_1se <- sum(coef(cvl, s = "lambda.1se")[, 1] != 0) - 1
nz_min <- sum(coef(cvl, s = "lambda.min")[, 1] != 0) - 1
cat(sprintf("Lasso non-zero: lambda.1se = %d   lambda.min = %d\n", nz_1se, nz_min))

## --- (3) RF (mtry=3 fixed from earlier OOB tuning) ---
rf <- randomForest(x = X_tr, y = y_tr, mtry = 3, ntree = 500)
p_rf <- predict(rf, X_te)

## --- baseline: training mean ---
y_bar <- mean(y_tr)
p_baseline <- rep(y_bar, length(y_te))

metric <- function(actual, pred) {
  resid <- actual - pred
  c(RMSE = sqrt(mean(resid^2)),
    MAE  = mean(abs(resid)),
    R2   = 1 - sum(resid^2) / sum((actual - mean(actual))^2))
}

results <- rbind(
  Baseline    = metric(y_te, p_baseline),
  OLS         = metric(y_te, p_ols),
  `Lasso.1se` = metric(y_te, p_lasso_1se),
  `Lasso.min` = metric(y_te, p_lasso_min),
  RF          = metric(y_te, p_rf)
)
results <- results[order(results[, "RMSE"]), ]
cat("\n=== Temporal-split test performance ===\n")
print(round(results, 3))

## --- side-by-side with the random-split results we ran earlier ---
random_results <- read.csv("data/test_metrics.csv", stringsAsFactors = FALSE)
random_results$model <- toupper(random_results$model)
random_results$model[random_results$model == "BASELINE"] <- "Baseline"
random_results$model[random_results$model == "LASSO_1SE"] <- "Lasso.1se"
random_results$model[random_results$model == "LASSO_MIN"] <- "Lasso.min"
cat("\n=== Random-split test performance (for comparison) ===\n")
print(random_results)

write.csv(round(results, 3), "data/test_metrics_temporal.csv")
cat("\nwrote data/test_metrics_temporal.csv\n")
