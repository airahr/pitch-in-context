# 08m_t3c_location.R
# T3c: does the CHASE memory's own location modulate the vector response,
# continuously? (user 2026-12-19: buckets are not what was asked -- and the
# horizontal axis cannot be irrelevant, frontdoor/backdoor pitches exist.)
# The vector surfaces assume translation invariance; T3 (08m) tests a coarse
# low/other regime split. Here instead the memory's PLATE location enters as
# a continuous interaction with the displacement, on both axes:
#   te(mem_zn, dzp)  te(mem_zn, dzd)  te(mem_zn, ddz)   vertical
#   te(mem_xi, dxp)  te(mem_xi, dxd)  te(mem_xi, ddx)   horizontal
# (ddx/ddz = the T1 extra-break components -- user 2026-12-19: the extra
# break too must be conditioned on where the memory was.)
# all by = has_nn_swungc. Base spec = M1 + T1 difference-vector terms (T1
# won), same rows; scored vs the cached T1 fit on 2024 (game bootstrap). Memory coordinates are
# recovered exactly as current - delta (dxp/dzp conventions of
# add_nearest_memory). Null reading is asymmetric: a win establishes
# location dependence; a loss does not prove invariance.
# Runtime: one swing fit, ~20-30 min. Cache: models/memtests/.
# Output: appends to output/tables/memory_followups_{gains,terms}.csv
#         (test = T3c_chasexy_swing).

library(data.table)
library(mgcv)
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
dir.create("models/memtests", showWarnings = FALSE, recursive = TRUE)
stopifnot(file.exists("models/vecmem/fit_swing_M1.rds"))
CMP <- paste0("models/memtests/fit_T1_diffvec_swing", sfx, ".rds")
if (!file.exists(CMP)) { cat("NOTE: T1 fit not found, comparing vs M1\n")
                         CMP <- "models/vecmem/fit_swing_M1.rds" }

VEC4 <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)
vec_terms <- function(classes) {
  unlist(lapply(classes, function(o) c(
    sprintf("te(nn_dxp_%s, nn_dzp_%s, by = has_nn_%s, k = c(6, 6))", o, o, o),
    sprintf("te(nn_dxd_%s, nn_dzd_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))))
}
swung_split_terms <- function(pre) paste0(
  "te(", pre, "_tun_swung", c("z", "c"), ", ", pre, "_sep_swung", c("z", "c"),
  ", by = has_", pre, "_swung", c("z", "c"), ", k = c(6, 6))", collapse = " + ")

## ---- table: cached tab + current plate coords -> memory coords -------------

ts <- readRDS("models/vecmem/tab_swing.rds")
d <- readRDS("data/processed/pitches.rds")
pc <- d[, c(SEQ_KEY, "plate_x", "plate_z", "sz_bot", "sz_top", "stand"), with = FALSE]
rm(d); invisible(gc())
ts[pc, on = SEQ_KEY, `:=`(plate_x = i.plate_x, plate_z = i.plate_z,
                          sz_bot = i.sz_bot, sz_top = i.sz_top, stand = i.stand)]
rm(pc); invisible(gc())
stopifnot(ts[has_nn_swungc == 1, !anyNA(plate_x)])

# current coords in the vector frame: x in inches, + = inside (stand mirror)
ts[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]
# memory coords = current - delta; height zone-normalized
ts[, nn_mxi_swungc := fifelse(has_nn_swungc == 1, x_in - nn_dxp_swungc, 0)]
ts[, nn_mzn_swungc := fifelse(has_nn_swungc == 1,
     (plate_z - nn_dzp_swungc / 12 - sz_bot) / (sz_top - sz_bot), 0)]

cat("memory location sanity (has == 1):\n")
print(ts[has_nn_swungc == 1,
         .(mxi_med = round(median(nn_mxi_swungc), 1),
           mzn_med = round(median(nn_mzn_swungc), 2),
           share_below_zone = round(mean(nn_mzn_swungc < 0), 3),
           share_above_zone = round(mean(nn_mzn_swungc > 1), 3),
           share_outside_x = round(mean(abs(nn_mxi_swungc) > 10), 3))])

for (cl in c("nn_mxi_swungc", "nn_mzn_swungc")) {
  b <- quantile(ts[split != "test" & has_nn_swungc == 1, get(cl)], c(0.005, 0.995))
  set(ts, j = cl, value = pmin(pmax(ts[[cl]], b[1]), b[2]))
}

# T1 extra-break components (same construction and clamps as 08m)
for (o in c("swungz", "swungc")) {
  ts[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
  ts[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
  for (ax in c("x", "z")) {
    cl <- paste0("nn_dd", ax, "_", o)
    b <- quantile(ts[split != "test" & get(paste0("has_nn_", o)) == 1, get(cl)], c(0.005, 0.995))
    set(ts, j = cl, value = pmin(pmax(ts[[cl]], b[1]), b[2]))
  }
}
if (SMOKE) { set.seed(1); ts <- ts[game_pk %in% sample(unique(game_pk), 400)] }

## ---- formula: M1 + four location x displacement interactions ---------------

f_swing0 <- as.formula(paste("y ~ 1 + offset(eta) +",
  paste(c(SEQ_TERMS$core, SEQ_TERMS$lag1,
          mem_terms("nn", c("ball", "cstr")), swung_split_terms("nn"),
          SEQ_TERMS$tf,
          mem_terms("pnn", c("ball", "cstr")), swung_split_terms("pnn")),
        collapse = " + ")))
f_swing1 <- update(f_swing0,
  as.formula(paste("~ . +",
    paste(vec_terms(c("swungz", "swungc")), collapse = " + "))))
dd_terms <- sapply(c("swungz", "swungc"), function(o)
  sprintf("te(nn_ddx_%s, nn_ddz_%s, by = has_nn_%s, k = c(6, 6))", o, o, o))
f_t1 <- update(f_swing1, as.formula(paste("~ . +", paste(dd_terms, collapse = " + "))))
# v2 parameterization. v1 used te(mem, delta): since mem = current - delta,
# that tensor spans functions of the CURRENT location, which eta already
# carries -- the fit fought its own offset and diverged (train ll 0.539 vs
# M1 0.428, learned part +-12). Fix: memory-location MAIN surface (mem is
# genuinely new information) + ti() interactions, whose marginals are
# excluded so the current-location direction mem + delta is not spanned.
main_term <- "te(nn_mxi_swungc, nn_mzn_swungc, by = has_nn_swungc, k = c(5, 5))"
loc_terms <- c(
  "ti(nn_mzn_swungc, nn_dzp_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mzn_swungc, nn_dzd_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mzn_swungc, nn_ddz_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_dxp_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_dxd_swungc, by = has_nn_swungc, k = c(5, 5))",
  "ti(nn_mxi_swungc, nn_ddx_swungc, by = has_nn_swungc, k = c(5, 5))")
f_main <- update(f_t1, as.formula(paste("~ . +", main_term)))
f_t3c  <- update(f_main, as.formula(paste("~ . +", paste(loc_terms, collapse = " + "))))

## ---- fit and score vs cached M1 ---------------------------------------------

tr <- ts[split != "test"]; te_ <- ts[split == "test"]
cachem <- paste0("models/memtests/fit_T3c_main_swing", sfx, ".rds")
if (file.exists(cachem)) fitm <- readRDS(cachem) else {
  cat("fitting T3c mains-only on", nrow(tr), "rows\n")
  fitm <- fit_offset(f_main, tr); saveRDS(fitm, cachem)
}
cache <- paste0("models/memtests/fit_T3c_chasexy_swing", sfx, ".rds")
if (file.exists(cache)) fit <- readRDS(cache) else {
  cat("fitting T3c on", nrow(tr), "rows\n")
  fit <- fit_offset(f_t3c, tr); saveRDS(fit, cache)
}
fitM1 <- readRDS(CMP)
cat("comparator:", CMP, "\n")
p1 <- as.numeric(predict(fitM1, te_, type = "response"))
pm <- as.numeric(predict(fitm, te_, type = "response"))
p2 <- as.numeric(predict(fit, te_, type = "response"))
bm <- bootstrap_ll_diff(te_$y, pm, p1, te_$game_pk)
b  <- bootstrap_ll_diff(te_$y, p2, p1, te_$game_pk)
bi <- bootstrap_ll_diff(te_$y, p2, pm, te_$game_pk)
cat(sprintf("\nT3c mains vs comparator (neg = memory LOCATION main effect helps): %.7f [%.7f, %.7f]\n",
            bm[[1]], bm[[2]], bm[[3]]))
cat(sprintf("T3c full vs comparator (neg = location layer helps): %.7f [%.7f, %.7f]\n",
            b[[1]], b[[2]], b[[3]]))
cat(sprintf("T3c full vs mains (neg = location MODULATES the vectors): %.7f [%.7f, %.7f]\n",
            bi[[1]], bi[[2]], bi[[3]]))

s <- summary(fit)$s.table
terms <- data.table(test = "T3c_chasexy_swing", stage = "swing", term = rownames(s),
                    edf = round(s[, "edf"], 1), chi = round(s[, "Chi.sq"], 1))
cat("\nlocation-interaction terms:\n")
print(terms[grepl("mzn|mxi", term)])

gfile <- paste0("output/tables/memory_followups_gains", sfx, ".csv")
tfile <- paste0("output/tables/memory_followups_terms", sfx, ".csv")
g <- data.table(test = c("T3c_memloc_main_swing", "T3c_chasexy_swing", "T3c_modulation_swing"),
                stage = "swing",
                diff = c(bm[[1]], b[[1]], bi[[1]]),
                ci_low = c(bm[[2]], b[[2]], bi[[2]]),
                ci_high = c(bm[[3]], b[[3]], bi[[3]]))
if (file.exists(gfile)) {
  old <- fread(gfile)[!grepl("^T3c_", test)]
  fwrite(rbind(old, g), gfile)
} else fwrite(g, gfile)
if (file.exists(tfile)) {
  old <- fread(tfile)[test != "T3c_chasexy_swing"]
  fwrite(rbind(old, terms), tfile)
} else fwrite(terms, tfile)
cat("Done.\n")
