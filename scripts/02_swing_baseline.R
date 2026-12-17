# 02_swing_baseline.R
# Baseline for the swing stage: P(swing | current pitch, count, players).
# No sequence information. Train on 2023, evaluate on 2024.
# This is the model that later sequence terms must improve on.

library(data.table)
library(mgcv)
source("R/evaluation.R")

d <- readRDS("data/processed/pitches.rds")

# ---- 1. Modelling sample ---------------------------------------------------
# Same rows will be used by the sequence models later, so the comparison is fair:
#   complete PAs only, tracked pitches, no bunts, no pitchouts.
m <- d[pa_complete == TRUE & has_physics == TRUE & is_bunt == FALSE &
       description != "pitchout" & !is.na(plate_z_norm)]

# Pitcher-handedness-adjusted horizontal movement: positive = arm side.
m[, pfx_x_arm := fifelse(p_throws == "R", -pfx_x, pfx_x)]

# Same-side matchup (platoon).
m[, same_side := factor(p_throws == stand)]

# Location keeps raw plate_x; the location smooth is fitted separately by stand.
m[, stand := factor(stand)]

# Count group for the location smooth: the zone a batter defends changes most
# with two strikes.
m[, two_strikes := factor(strikes == 2, labels = c("lt2", "two"))]
m[, loc_group := interaction(stand, two_strikes, drop = TRUE)]

# Lump rare pitch types.
m[is.na(pitch_type) | pitch_type == "", pitch_type := "UN"]
pt_counts <- m[game_year == 2023, .N, by = pitch_type]
rare <- pt_counts[N < 2000, pitch_type]
m[pitch_type %in% rare | !pitch_type %in% pt_counts$pitch_type, pitch_type := "OTHER"]
m[, pitch_type := factor(pitch_type)]

m[, batter  := factor(batter)]
m[, pitcher := factor(pitcher)]
m[, y := as.integer(is_swing)]

# droplevels so the training factors only contain players seen in 2023.
train <- droplevels(m[game_year == 2023])
test  <- m[game_year == 2024]
cat("Train:", nrow(train), " Test:", nrow(test), "\n")
cat("Swing rate 2023:", round(mean(train$y), 4), " 2024:", round(mean(test$y), 4), "\n")

# ---- 2. Reference models ---------------------------------------------------
p_const <- rep(mean(train$y), nrow(test))

fit_count <- glm(y ~ count_state, family = binomial, data = train)
p_count   <- predict(fit_count, newdata = test, type = "response")

# ---- 3. Baseline GAM -------------------------------------------------------
t0 <- Sys.time()
fit_base <- bam(
  y ~ count_state + same_side + pitch_type +
    te(plate_x, plate_z_norm, by = loc_group, k = c(10, 10)) + loc_group +
    s(release_speed, k = 10) +
    te(pfx_x_arm, pfx_z, k = c(6, 6)) +
    s(batter, bs = "re") + s(pitcher, bs = "re"),
  family = binomial, data = train,
  discrete = TRUE, nthreads = 2
)
cat("Fit time:", format(Sys.time() - t0), "\n")
print(summary(fit_base)$s.table)

dir.create("models", showWarnings = FALSE)
saveRDS(fit_base, "models/swing_baseline.rds")

# ---- 4. Predict on 2024 ----------------------------------------------------
# Players who did not appear in 2023 have no random effect estimate. For them
# we predict with the random effects set to zero (the population mean).
re_terms  <- c("s(batter)", "s(pitcher)")
seen_bat  <- as.character(test$batter)  %in% levels(train$batter)
seen_pit  <- as.character(test$pitcher) %in% levels(train$pitcher)

test_re <- copy(test)
test_re[!seen_bat, batter  := levels(train$batter)[1]]
test_re[!seen_pit, pitcher := levels(train$pitcher)[1]]
test_re[, batter  := factor(batter,  levels = levels(train$batter))]
test_re[, pitcher := factor(pitcher, levels = levels(train$pitcher))]
test_re[, pitch_type := factor(pitch_type, levels = levels(train$pitch_type))]

eta_full <- predict(fit_base, newdata = test_re, type = "link")
eta_bat0 <- predict(fit_base, newdata = test_re, type = "link", exclude = "s(batter)")
eta_pit0 <- predict(fit_base, newdata = test_re, type = "link", exclude = "s(pitcher)")
eta_none <- predict(fit_base, newdata = test_re, type = "link", exclude = re_terms)

# Remove only the random effects that are unknown for each row.
re_bat <- eta_full - eta_bat0
re_pit <- eta_full - eta_pit0
eta    <- eta_none + fifelse(seen_bat, re_bat, 0) + fifelse(seen_pit, re_pit, 0)
p_base <- plogis(eta)

cat("Test rows with unseen batter:", sum(!seen_bat), " unseen pitcher:", sum(!seen_pit), "\n")

# ---- 5. Scores -------------------------------------------------------------
scores <- score_table(test$y, list(constant = p_const, count_only = p_count, baseline_gam = p_base))
print(scores)

cat("\nCalibration of baseline GAM on 2024:\n")
print(calibration_table(test$y, p_base))

dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)
fwrite(scores, "output/tables/swing_baseline_scores.csv")

# Keep the test predictions: the sequence models will be compared to these,
# pitch by pitch.
saveRDS(test[, .(game_pk, at_bat_number, pitch_number, y, p_base)],
        "data/processed/swing_baseline_test_pred.rds")
