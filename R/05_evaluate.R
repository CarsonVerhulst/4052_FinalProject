## 05_evaluate.R
## Test-set evaluation + diagnostic plots for OLS / Lasso / RF.

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(tidyr)
  library(glmnet)        # plot.cv.glmnet
  library(randomForest)  # varImpPlot, plot.randomForest
})

set.seed(4052)

preds <- read.csv("data/test_predictions.csv", stringsAsFactors = FALSE)
fits  <- readRDS("data/fits.rds")

## --- baseline: predict the training-set mean for every test obs ---
train <- read.csv("data/train.csv", stringsAsFactors = FALSE)
y_bar <- mean(train$team_score)
preds$baseline <- y_bar

metric_table <- function(actual, pred) {
  resid <- actual - pred
  rmse  <- sqrt(mean(resid^2))
  mae   <- mean(abs(resid))
  ss_res <- sum(resid^2)
  ss_tot <- sum((actual - mean(actual))^2)
  r2    <- 1 - ss_res / ss_tot
  c(RMSE = rmse, MAE = mae, R2 = r2)
}

models <- c("baseline", "ols", "lasso_1se", "lasso_min", "rf")
res <- t(sapply(models, function(m) metric_table(preds$actual, preds[[m]])))
res <- as.data.frame(res)
res <- res[order(res$RMSE), ]

cat("\n=== Test-set performance (sorted by RMSE) ===\n")
print(round(res, 3))

## --- predicted vs actual plot ---
long <- preds |>
  select(actual, ols, lasso_1se, rf) |>
  pivot_longer(-actual, names_to = "model", values_to = "pred")

ggsave("figures/03_pred_vs_actual.png",
       ggplot(long, aes(actual, pred)) +
         geom_point(alpha = 0.35, colour = "steelblue") +
         geom_abline(slope = 1, intercept = 0, colour = "red", linetype = "dashed") +
         facet_wrap(~ model) +
         labs(title = "Predicted vs actual team_score (test set)",
              x = "Actual", y = "Predicted") +
         theme_minimal(),
       width = 9, height = 3.5, dpi = 120)

## --- residual diagnostics for OLS (the only model with formal assumptions) ---
ols <- fits$ols
png("figures/04_ols_diagnostics.png", width = 800, height = 600, res = 120)
par(mfrow = c(2, 2))
plot(ols, which = 1:4)
dev.off()

## --- Lasso CV path ---
png("figures/05_lasso_cv.png", width = 700, height = 450, res = 120)
plot(fits$cv_lasso); title("Lasso 10-fold CV", line = 2.5)
dev.off()

## --- RF importance ---
png("figures/06_rf_importance.png", width = 700, height = 500, res = 120)
randomForest::varImpPlot(fits$rf, main = "Random Forest variable importance",
                         type = 1)  # %IncMSE only
dev.off()

cat("\nfigures written to figures/\n")

## --- save the comparison table for the .Rmd ---
res$model <- rownames(res)
res <- res[, c("model", "RMSE", "MAE", "R2")]
write.csv(res, "data/test_metrics.csv", row.names = FALSE)
cat("wrote data/test_metrics.csv\n")
