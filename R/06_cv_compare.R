## 06_cv_compare.R
## 10-fold cross-validated comparison of OLS, Lasso (lambda.1se), and RF
## on the TRAINING set only. Test set stays untouched.
##
## Lasso uses nested CV: lambda is re-tuned by inner cv.glmnet inside each
## outer fold, matching the 4052 rule "refit on full training data after CV."
## RF uses the mtry=3 chosen earlier from OOB tuning.
## Folds are split by game_id so both rows of a game stay together.

suppressPackageStartupMessages({
  library(dplyr)
  library(glmnet)
  library(randomForest)
  library(ggplot2)
  library(tidyr)
})

set.seed(4052)

train <- read.csv("data/train.csv", stringsAsFactors = FALSE)

predictors <- c("is_home","b2b","rest_days","game_num",
                "team_pts_l10","team_pts_allow_l10","team_efg_l10",
                "team_tov_l10","team_orb_l10","team_pace_l10",
                "opp_pts_l10","opp_pts_allow_l10","opp_efg_l10","opp_pace_l10")

K <- 10
games <- unique(train$game_id)
fold_assign <- sample(rep(seq_len(K), length.out = length(games)))
game_fold <- setNames(fold_assign, games)
train$fold <- game_fold[as.character(train$game_id)]

rmse <- function(a, p) sqrt(mean((a - p)^2))
mae  <- function(a, p) mean(abs(a - p))

results <- vector("list", K)

for (k in seq_len(K)) {
  tr <- train[train$fold != k, ]
  va <- train[train$fold == k, ]

  X_tr <- as.matrix(tr[, predictors]);  y_tr <- tr$team_score
  X_va <- as.matrix(va[, predictors]);  y_va <- va$team_score

  ## OLS
  ols <- lm(team_score ~ ., data = tr[, c("team_score", predictors)])
  p_ols <- predict(ols, newdata = va)

  ## Lasso (inner CV picks lambda)
  cvg <- cv.glmnet(X_tr, y_tr, alpha = 1, nfolds = 10)
  p_lasso <- as.numeric(predict(cvg, X_va, s = "lambda.1se"))

  ## RF with mtry = 3
  rf <- randomForest(x = X_tr, y = y_tr, mtry = 3, ntree = 500)
  p_rf <- predict(rf, X_va)

  results[[k]] <- data.frame(
    fold      = k,
    n_val     = nrow(va),
    OLS_RMSE  = rmse(y_va, p_ols),  OLS_MAE  = mae(y_va, p_ols),
    LASSO_RMSE= rmse(y_va, p_lasso),LASSO_MAE= mae(y_va, p_lasso),
    RF_RMSE   = rmse(y_va, p_rf),   RF_MAE   = mae(y_va, p_rf)
  )
  cat(sprintf("fold %2d  n=%3d  OLS=%.2f  Lasso=%.2f  RF=%.2f\n",
              k, nrow(va), rmse(y_va, p_ols),
              rmse(y_va, p_lasso), rmse(y_va, p_rf)))
}

cv_df <- do.call(rbind, results)

## --- summary: mean and SE across folds ---
summarise_metric <- function(col) {
  c(mean = mean(cv_df[[col]]), sd = sd(cv_df[[col]]),
    se   = sd(cv_df[[col]]) / sqrt(K))
}
summary_tbl <- rbind(
  OLS   = c(summarise_metric("OLS_RMSE"),   summarise_metric("OLS_MAE")),
  Lasso = c(summarise_metric("LASSO_RMSE"), summarise_metric("LASSO_MAE")),
  RF    = c(summarise_metric("RF_RMSE"),    summarise_metric("RF_MAE"))
)
colnames(summary_tbl) <- c("RMSE_mean","RMSE_sd","RMSE_se",
                           "MAE_mean","MAE_sd","MAE_se")

cat("\n=== 10-fold CV summary (training set) ===\n")
print(round(summary_tbl, 3))

## --- paired comparison: are the differences real or noise? ---
cat("\n=== Paired tests on per-fold RMSE ===\n")
pt1 <- t.test(cv_df$OLS_RMSE,   cv_df$LASSO_RMSE, paired = TRUE)
pt2 <- t.test(cv_df$OLS_RMSE,   cv_df$RF_RMSE,    paired = TRUE)
pt3 <- t.test(cv_df$LASSO_RMSE, cv_df$RF_RMSE,    paired = TRUE)
cat(sprintf("OLS  vs Lasso : mean diff = %+.3f   p = %.3f\n",
            mean(cv_df$OLS_RMSE - cv_df$LASSO_RMSE), pt1$p.value))
cat(sprintf("OLS  vs RF    : mean diff = %+.3f   p = %.3f\n",
            mean(cv_df$OLS_RMSE - cv_df$RF_RMSE), pt2$p.value))
cat(sprintf("Lasso vs RF   : mean diff = %+.3f   p = %.3f\n",
            mean(cv_df$LASSO_RMSE - cv_df$RF_RMSE), pt3$p.value))

## --- save + plot ---
write.csv(cv_df, "data/cv_fold_results.csv", row.names = FALSE)
write.csv(round(summary_tbl, 3), "data/cv_summary.csv")

long <- cv_df |>
  select(fold, OLS = OLS_RMSE, Lasso = LASSO_RMSE, RF = RF_RMSE) |>
  pivot_longer(-fold, names_to = "model", values_to = "rmse")

ggsave("figures/07_cv_rmse_byfold.png",
       ggplot(long, aes(x = factor(fold), y = rmse, fill = model)) +
         geom_col(position = "dodge") +
         labs(title = "10-fold CV RMSE per fold (training set)",
              x = "Fold", y = "RMSE", fill = NULL) +
         theme_minimal(),
       width = 8, height = 4, dpi = 120)

cat("\nwrote data/cv_fold_results.csv, data/cv_summary.csv, figures/07_cv_rmse_byfold.png\n")
