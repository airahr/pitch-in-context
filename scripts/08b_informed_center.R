# 08b_informed_center.R
# Informed prior mean for the player random effects in the swing baseline.
#
# What: the batter / pitcher_pt random effects currently shrink toward 0
# (= the league mean given the pitch). Here their center is moved to a
# prediction from PRIOR-SEASON aggregates, by adding covariate terms next to
# the REs, so low-sample and unseen players shrink toward an informed mean:
#   batter:      prior-season chase rate and in-zone swing rate (EB-shrunk logits)
#   pitcher_pt:  prior-season swing rate drawn by that pitcher's pitch type
# Why: in the 2023->2024 evaluation, 16% of pitchers and 19% of pitcher x
# pitch type cells were unseen, 44% of cells had < 200 prior pitches.
# Frame: fit on 2024 (covariates from 2023), evaluate ONCE on 2025
# (covariates from 2024). Specifications (formula F, tau) stay frozen from
# 2023. 2024->2025 has no rule change (ABS starts 2026).
# Models: M0 = F as-is, Mb = + batter covariates, Mp = + pitcher_pt
# covariates, Mbp = both. Gains decomposed over seen / low-sample / unseen
# players on the 2025 test rows.
# Runtime: 4 full F fits on the 2024 season, about 2-3 hours total.
# Cache: models/informed_center/eta_<model>.rds; skipped when present.
# Output: output/tables/informed_center_{gains,subsets,terms}.csv

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/season_pipeline.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
CORES <- 4
tau   <- readRDS("models/swing_v3_spec.rds")$best_tau
dir.create("models/informed_center", showWarnings = FALSE, recursive = TRUE)
cache <- function(name) paste0("models/informed_center/eta_", name, if (SMOKE) "_smoke", ".rds")

# ---- one table over 2023 (aggregates only), 2024 (fit), 2025 (test) ----
d <- rbind(load_season(2023), load_season(2024), load_season(2025), fill = TRUE)
if (SMOKE) {
  set.seed(1)
  keep <- d[, .(game_pk = sample(unique(game_pk), 200)), by = game_year]$game_pk
  d <- d[game_pk %in% keep]
}
m <- prepare_swing_data(d, stage = "swing", ref_year = 2024, rare_min = if (SMOKE) 200 else 2000)
rm(d); gc()
m[, in_zone := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1]
m[, split := fcase(game_year == 2024, "train", game_year == 2025, "test", default = "prior")]
m[, plate_x_raw := plate_x]
m[, plate_x_arm := arm(plate_x, p_throws)]
m[, pitcher_pt  := factor(paste(pitcher, pitch_type, sep = "_"))]
m[, hand_group  := paste0(stand, "_", p_throws)]
clamp_cols(m, c("plate_x", "plate_z_norm", "plate_x_arm", "pfx_x_arm", "pfx_z", "release_speed"))
set_projection(m, tau)

# ---- prior-season covariates (empirical-Bayes shrunk logits) ----
# The covariate is a FROZEN player attribute: stats from the season before
# the training season (2023), for the train AND the test rows. Swapping in
# 2024 stats at test time double-counts: the RE already encodes the player's
# 2024 level relative to the 2023-based center, so a 2024-based center adds
# the same information again (first run did this; covariates "hurt" +0.0035,
# worst for well-sampled players - the signature of double counting).
PSEUDO <- 50
shrunk <- function(k, n, p0) qlogis((k + PSEUDO * p0) / (n + PSEUDO))

add_covariates <- function(m, prior_year, target_split) {
  pr <- m[game_year == prior_year]
  p_ch <- pr[in_zone == FALSE, mean(y)]
  p_zs <- pr[in_zone == TRUE,  mean(y)]
  p_sw <- pr[, mean(y)]
  ab <- pr[, .(b_n = .N, k_ch = sum(y[!in_zone]), n_ch = sum(!in_zone),
               k_zs = sum(y[in_zone]),  n_zs = sum(in_zone)), by = .(b_key)]
  ab[, `:=`(b_ch_lgt = shrunk(k_ch, n_ch, p_ch), b_zs_lgt = shrunk(k_zs, n_zs, p_zs))]
  ap <- pr[, .(pt_n = .N, k_sw = sum(y)), by = .(pt_key)]
  ap[, pt_sw_lgt := shrunk(k_sw, pt_n, p_sw)]

  rows <- m$split == target_split
  m[rows, c("b_n", "b_ch_lgt", "b_zs_lgt") :=
      ab[.SD, .(b_n, b_ch_lgt, b_zs_lgt), on = "b_key"]]
  m[rows, c("pt_n", "pt_sw_lgt") := ap[.SD, .(pt_n, pt_sw_lgt), on = "pt_key"]]
  m[rows & is.na(b_n),  `:=`(b_n = 0L,  b_ch_lgt = qlogis(p_ch), b_zs_lgt = qlogis(p_zs))]
  m[rows & is.na(pt_n), `:=`(pt_n = 0L, pt_sw_lgt = qlogis(p_sw))]
  invisible(m)
}
m[, `:=`(b_key = as.character(batter), pt_key = as.character(pitcher_pt))]
add_covariates(m, 2023, "train")
add_covariates(m, 2023, "test")
m[split == "prior", `:=`(b_n = 0L, pt_n = 0L, b_ch_lgt = 0, b_zs_lgt = 0, pt_sw_lgt = 0)]
m[, `:=`(has_b_prior = factor(b_n > 0), has_pt_prior = factor(pt_n > 0))]

# ---- models ----
f0   <- swing_formulas()$F
covb <- as.formula(". ~ . + has_b_prior + s(b_ch_lgt, k = 6) + s(b_zs_lgt, k = 6)")
covp <- as.formula(". ~ . + has_pt_prior + s(pt_sw_lgt, k = 6)")
forms <- list(M0 = f0, Mb = update(f0, covb), Mp = update(f0, covp),
              Mbp = update(update(f0, covb), covp))

test_rows  <- m$split == "test"
train_rows <- m$split == "train"
eta <- list()
for (nm in names(forms)) {
  cf <- cache(nm)
  if (file.exists(cf)) {
    e <- readRDS(cf)
    if (length(e) == sum(test_rows)) { eta[[nm]] <- e; cat("cached", nm, "\n"); next }
  }
  cat("Fitting", nm, "\n")
  pfx <- if (nm %in% c("M0", "Mbp") && !SMOKE) paste0("models/informed_center/fit_", nm) else NULL
  eta[[nm]] <- fit_by_group(m, forms[[nm]], train_rows, test_rows, CORES, save_prefix = pfx)
  saveRDS(eta[[nm]], cf)
}

# ---- evaluation on 2025 ----
te <- m[test_rows]
for (nm in names(eta)) te[, (paste0("p_", nm)) := plogis(eta[[nm]])]

gains <- rbind(
  cbind(what = "Mb vs M0 (batter covariates)",    ll_gain(te$y, te$p_Mb,  te$p_M0, te$game_pk)),
  cbind(what = "Mp vs M0 (pitcher_pt covariates)", ll_gain(te$y, te$p_Mp,  te$p_M0, te$game_pk)),
  cbind(what = "Mbp vs M0 (both)",                 ll_gain(te$y, te$p_Mbp, te$p_M0, te$game_pk)),
  cbind(what = "Mbp vs Mb (pt | batter)",          ll_gain(te$y, te$p_Mbp, te$p_Mb, te$game_pk)),
  cbind(what = "Mbp vs Mp (batter | pt)",          ll_gain(te$y, te$p_Mbp, te$p_Mp, te$game_pk)))
cat("\n==== overall gains on 2025 (negative = covariates help) ====\n")
print(gains)
fwrite(gains, "output/tables/informed_center_gains.csv")

# Where does the gain live? Grouped by how much the TRAINING season (2024)
# saw of the player, which is what decides the quality of the RE.
ntr_b <- m[train_rows, .N, by = b_key];  ntr_p <- m[train_rows, .N, by = pt_key]
te[, n_tr_b := ntr_b[.SD, N, on = "b_key"]];   te[is.na(n_tr_b), n_tr_b := 0L]
te[, n_tr_p := ntr_p[.SD, N, on = "pt_key"]];  te[is.na(n_tr_p), n_tr_p := 0L]
te[, b_grp  := fcase(n_tr_b == 0L, "unseen", n_tr_b < 500, "low (<500)", default = "rest")]
te[, pt_grp := fcase(n_tr_p == 0L, "unseen", n_tr_p < 200, "low (<200)", default = "rest")]
sub_gain <- function(rows, label, p_new, p_old)
  cbind(subset = label, n = sum(rows),
        ll_gain(te$y[rows], p_new[rows], p_old[rows], te$game_pk[rows]))
subs <- rbind(
  rbindlist(lapply(unique(te$b_grp), function(g)
    sub_gain(te$b_grp == g, paste0("batter ", g), te$p_Mbp, te$p_M0))),
  rbindlist(lapply(unique(te$pt_grp), function(g)
    sub_gain(te$pt_grp == g, paste0("pitcher_pt ", g), te$p_Mbp, te$p_M0))))
cat("\n==== gains by player group (Mbp vs M0) ====\n")
print(subs)
fwrite(subs, "output/tables/informed_center_subsets.csv")

# Covariate smooths and RE edf, from the saved R_R fits (largest group).
if (!SMOKE) {
  terms <- rbindlist(lapply(c("M0", "Mbp"), function(nm) {
    f <- paste0("models/informed_center/fit_", nm, "_R_R.rds")
    if (!file.exists(f)) return(NULL)
    cbind(model = nm, chisq_table(readRDS(f)))
  }))
  cat("\n==== smooth terms, R_R group ====\n")
  print(terms[grepl("batter|pitcher_pt|lgt", term)])
  fwrite(terms, "output/tables/informed_center_terms.csv")
}
cat("Done.\n")
