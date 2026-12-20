# baseline_evolution.R
# One fixed situation (RHB vs RHP, slider, 2024 pitches), P(swing) maps over
# plate location for each model generation + observed swing rate.
# Panels: constant / count-only / A (additive) / F (projection x late break,
# distance tau) / champion (bpt RE + sequence) / observed.
# Light: cached fits + per-row eta files, predictions on the subset only.

suppressMessages({library(data.table); library(mgcv)})
setwd("/Users/kimog/Documents/대학원준비/UIUC/2026Fall/pitch_seqeunce")
KEY <- c("game_pk", "at_bat_number", "pitch_number")

d <- readRDS("data/processed/pitches.rds")

# ---- rebuild the 02 modelling frame exactly --------------------------------
m <- d[pa_complete == TRUE & has_physics == TRUE & is_bunt == FALSE &
       description != "pitchout" & !is.na(plate_z_norm)]
m[, pfx_x_arm := fifelse(p_throws == "R", -pfx_x, pfx_x)]
m[, same_side := factor(p_throws == stand)]
m[, stand := factor(stand)]
m[, two_strikes := factor(fifelse(strikes == 2, "two", "lt2"), levels = c("lt2", "two"))]
m[, loc_group := interaction(stand, two_strikes, drop = TRUE)]
m[is.na(pitch_type) | pitch_type == "", pitch_type := "UN"]
pt_counts <- m[game_year == 2023, .N, by = pitch_type]
rare <- pt_counts[N < 2000, pitch_type]
m[pitch_type %in% rare | !pitch_type %in% pt_counts$pitch_type, pitch_type := "OTHER"]
m[, pitch_type := factor(pitch_type)]
m[, batter := factor(batter)]
m[, pitcher := factor(pitcher)]
m[, y := as.integer(is_swing)]
train <- droplevels(m[game_year == 2023])

# ---- the fixed situation ---------------------------------------------------
sub <- m[game_year == 2024 & stand == "R" & p_throws == "R" & pitch_type == "SL"]
cat("subset rows:", nrow(sub), "\n")

# ---- generation 0/1: constant, count-only ----------------------------------
sub[, p_const := mean(train$y)]
cnt <- train[, .(p = mean(y)), by = count_state]
sub[cnt, p_count := i.p, on = "count_state"]
sub[is.na(p_count), p_count := mean(train$y)]

# ---- generation 2: model A (additive location + movement) ------------------
fitA <- readRDS("models/swing_baseline.rds")
sr <- copy(sub)
seen_bat <- as.character(sr$batter) %in% levels(train$batter)
seen_pit <- as.character(sr$pitcher) %in% levels(train$pitcher)
sr[!seen_bat, batter := levels(train$batter)[1]]
sr[!seen_pit, pitcher := levels(train$pitcher)[1]]
sr[, batter := factor(batter, levels = levels(train$batter))]
sr[, pitcher := factor(pitcher, levels = levels(train$pitcher))]
sr[, pitch_type := factor(as.character(pitch_type), levels = levels(train$pitch_type))]
sr[, loc_group := factor(as.character(loc_group), levels = levels(train$loc_group))]
eta_full <- predict(fitA, newdata = sr, type = "link", discrete = FALSE)
eta_b0 <- predict(fitA, newdata = sr, type = "link", exclude = "s(batter)", discrete = FALSE)
eta_p0 <- predict(fitA, newdata = sr, type = "link", exclude = "s(pitcher)", discrete = FALSE)
eta_n0 <- predict(fitA, newdata = sr, type = "link",
                  exclude = c("s(batter)", "s(pitcher)"), discrete = FALSE)
eta <- eta_n0 + fifelse(seen_bat, eta_full - eta_b0, 0) +
       fifelse(seen_pit, eta_full - eta_p0, 0)
sub[, p_A := plogis(as.numeric(eta))]
rm(fitA, sr, eta_full, eta_b0, eta_p0, eta_n0, eta); invisible(gc())

# ---- generation 3: F, distance tau (per-row eta cache) ----------------------
ef <- readRDS("data/processed/swing_baseline_dist_eta.rds")
sub[ef, p_F := plogis(i.eta_B), on = KEY]
cat("F eta matched:", sub[, mean(!is.na(p_F))], "\n")

# ---- generation 4: champion (bpt RE + full sequence) ------------------------
tab <- readRDS("models/champion/tab_swing_dist.rds")
tt <- tab[sub[, ..KEY], on = KEY, nomatch = 0L]
champ <- readRDS("models/champion/fit_swing_dist.rds")
tt[, p_champ := as.numeric(predict(champ, tt, type = "response"))]
sub[tt[, c(..KEY, "p_champ")], p_champ := i.p_champ, on = KEY]
cat("champion matched:", sub[, mean(!is.na(p_champ))], "\n")
rm(champ, tab, tt); invisible(gc())

# ---- binning ----------------------------------------------------------------
sub[, `:=`(xi = -12 * plate_x, zi = 12 * plate_z)]
B <- 3
sub[, `:=`(bx = B * floor(xi / B) + B / 2, bz = B * floor(zi / B) + B / 2)]
cols <- c("p_const", "p_count", "p_A", "p_F", "p_champ")
g <- sub[, c(.N, lapply(.SD, function(v) 100 * mean(v, na.rm = TRUE)),
             obs = 100 * mean(y)),
         by = .(bx, bz), .SDcols = cols]
setnames(g, c("bx", "bz", "n", cols, "obs"))
g <- g[n >= 100 & abs(bx) <= 24 & bz >= 0 & bz <= 54]

szt <- 12 * mean(sub$sz_top, na.rm = TRUE); szb <- 12 * mean(sub$sz_bot, na.rm = TRUE)

# ---- figure -----------------------------------------------------------------
palA <- colorRampPalette(c("#f7fbff", "#fee391", "#d7301f"))(64)
draw <- function(val, main) {
  xs <- sort(unique(g$bx)); zs <- sort(unique(g$bz))
  z <- matrix(NA_real_, length(xs), length(zs))
  z[cbind(match(g$bx, xs), match(g$bz, zs))] <- pmin(pmax(g[[val]], 0), 100)
  image(xs, zs, z, col = palA, zlim = c(0, 100),
        xlab = "plate x (in, 투수 시점: 오른쪽 = 우타자 몸쪽)", ylab = "plate z (in)", main = main)
  contour(xs, zs, z, add = TRUE, levels = seq(10, 90, 10), labcex = .8, lwd = .8)
  rect(-8.5, szb, 8.5, szt, border = "grey20", lwd = 1.6, lty = 2)
}
lls <- sapply(cols, function(p) sub[!is.na(get(p)),
  -mean(y * log(pmax(get(p), 1e-12)) + (1 - y) * log(pmax(1 - get(p), 1e-12)))])

png("output/figures/baseline_evolution_swing.png", 1800, 1250, res = 130)
par(mfrow = c(2, 3), mar = c(4, 4, 3, 1), family = "AppleGothic")
draw("p_const", sprintf("0. 상수 모델 (LL %.3f)", lls["p_const"]))
draw("p_count", sprintf("1. 카운트만 (LL %.3f)", lls["p_count"]))
draw("p_A",     sprintf("2. A: 위치+무브먼트 더하기 (LL %.3f)", lls["p_A"]))
draw("p_F",     sprintf("3. F: 투영 x late break, 28.75ft (LL %.3f)", lls["p_F"]))
draw("p_champ", sprintf("4. 챔피언: +타자x구종 RE+시퀀스 (LL %.3f)", lls["p_champ"]))
draw("obs",     sprintf("관측 스윙률 (n=%s)", format(sum(g$n), big.mark = ",")))
dev.off()
fwrite(g, "output/tables/baseline_evolution_swing.csv")
cat("saved. subset LLs:\n"); print(round(lls, 4))
