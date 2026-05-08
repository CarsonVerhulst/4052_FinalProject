## 04_models.R
## Fit three meaningfully different regression methods on the training set:
##   (1) OLS                 — interpretable linear baseline
##   (2) Lasso (CV-tuned)    — sparse linear, automatic variable selection
##   (3) Random Forest       — nonlinear, captures interactions
## Save fitted objects + a tidy comparison-ready test-set prediction frame.

suppressPackageStartupMessages({
  library(dplyr)
  library(glmnet)
  library(randomForest)
})

set.seed(4052)

train <- read.csv("data/train.csv", stringsAsFactors = FALSE)
test  <- read.csv("data/test.csv",  stringsAsFactors = FALSE)

predictors <- c("is_home","b2b","rest_days","game_num",
                "team_pts_l10","team_pts_allow_l10","team_efg_l10",
                "team_tov_l10","team_orb_l10","team_pace_l10",
                "opp_pts_l10","opp_pts_allow_l10","opp_efg_l10","opp_pace_l10")

X_train <- as.matrix(train[, predictors])
X_test  <- as.matrix(test[,  predictors])
y_train <- train$team_score
y_test  <- test$team_score

## ---------- (1) OLS ----------
ols <- lm(team_score ~ ., data = train[, c("team_score", predictors)])
cat("\n=== OLS ===\n"); print(summary(ols)$coefficients)

pred_ols <- predict(ols, newdata = test)

## ---------- (2) Lasso ----------
## glmnet standardizes by default. CV picks lambda; we use lambda.1se for parsimony
## (lambda.min would be a slightly more aggressive fit; report both in writeup).
cv_lasso  <- cv.glmnet(X_train, y_train, alpha = 1, nfolds = 10)
lam_min   <- cv_lasso$lambda.min
lam_1se   <- cv_lasso$lambda.1se
cat(sprintf("\n=== Lasso ===\nlambda.min = %.4f   lambda.1se = %.4f\n",
            lam_min, lam_1se))

coef_1se <- as.matrix(coef(cv_lasso, s = "lambda.1se"))
cat("\nLasso coefs at lambda.1se (non-zero only):\n")
print(round(coef_1se[coef_1se[,1] != 0, , drop = FALSE], 3))

pred_lasso_min <- as.numeric(predict(cv_lasso, X_test, s = "lambda.min"))
pred_lasso_1se <- as.numeric(predict(cv_lasso, X_test, s = "lambda.1se"))

## ---------- (3) Random Forest ----------
## Tune mtry by OOB MSE over a small grid; ntree fixed at 500.
mtry_grid <- 2:6
oob_mse <- sapply(mtry_grid, function(m) {
  rf <- randomForest(x = X_train, y = y_train,
                     mtry = m, ntree = 500)
  rf$mse[length(rf$mse)]
})
best_mtry <- mtry_grid[which.min(oob_mse)]
cat("\n=== Random Forest ===\nmtry grid OOB MSE:\n")
print(setNames(round(oob_mse, 2), paste0("m=", mtry_grid)))
cat(sprintf("best mtry = %d\n", best_mtry))

rf <- randomForest(x = X_train, y = y_train, mtry = best_mtry, ntree = 500,
                   importance = TRUE)
pred_rf <- predict(rf, X_test)

cat("\nRF variable importance (%IncMSE):\n")
imp <- importance(rf)
print(round(imp[order(-imp[, "%IncMSE"]), ], 2))

## ---------- save predictions for evaluation ----------
preds <- data.frame(
  game_id   = test$game_id,
  team      = test$team_abbreviation,
  opp       = test$opponent_team_abbreviation,
  actual    = y_test,
  ols       = pred_ols,
  lasso_min = pred_lasso_min,
  lasso_1se = pred_lasso_1se,
  rf        = pred_rf
)
write.csv(preds, "data/test_predictions.csv", row.names = FALSE)
saveRDS(list(ols = ols, cv_lasso = cv_lasso, rf = rf, best_mtry = best_mtry),
        "data/fits.rds")
cat("\nwrote data/test_predictions.csv and data/fits.rds\n")
