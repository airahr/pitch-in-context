# 11b: 감사 E4 — 동결 후보 사양(08r combined)의 소형 구성 요소 ablation, 2025 1회 채점.
#
# 사전 등록 (실행 전 고정):
#   비교 목록 (F* = models/memfull/fit_<stage>_combined.rds, 2023 train 적합)
#     S1 스윙: F* − 플래툰 dd 곡면 4개 (te(nn_ddx_swungz/c, by = has_*_sh/oh)) — T1 계열
#     S2 스윙: F* − 플래툰 벡터+dd 전체 12개 — 08l 경계 생존 확인용
#     W1 whiff: F* − te(nn_ddx_swung, nn_ddz_swung, by = has_nn_swung) 1개 — T1 whiff
#     W2 whiff: F* − 거른 공(ball/cstr) 벡터 블록 6개 — 08r whiff A 경계 생존 확인용
#   판정 기준: Δ = ll(F*) − ll(ablated)를 2025 전수에서 계산,
#     two-way pigeonhole(타자×투수, B = 2000, seed 1) CI가 0을 제외하고 Δ < 0이면 유지.
#     아니면 해당 블록을 동결 사양에서 제거. S2 제거면 S1은 자동 포함(상위 블록).
#   2025는 이 채점 한 번만 쓴다(두 번째 사전 등록 읽기, 사용자 승인 2026-12-20).
#   최종: 제거 반영한 F_final을 2023 train에 재적합, 2024 test와 2025에서 채점해 기록.
#     models/champion/fit_<stage>_final.rds. 제거가 없으면 combined fit이 그대로 final.
#
# 시간: ablation 적합 4개(~2.5h) + 2025 확장 테이블(~30분) + 예측/CI(~20분)
#       + final 재적합(필요시 ~1.2h). SMOKE=1: 300경기.
# 출력: output/tables/ablation_2025.csv, 캐시 models/ablation/, models/champion/*_final.rds

suppressMessages({library(data.table); library(mgcv)})
source("R/evaluation.R")
source("R/trajectory.R")
source("R/swing_data.R")
source("R/swing_features.R")
source("R/surprisal.R")
source("R/sequence_features.R")
source("R/sequence_models.R")
source("R/season_pipeline.R")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx   <- if (SMOKE) "_smoke" else ""
D_FT  <- 28.75
KEY   <- SEQ_KEY
tau_seq <- readRDS("models/swing_v3_spec.rds")$best_tau
dir.create("models/ablation", showWarnings = FALSE, recursive = TRUE)

VEC4   <- c("nn_dxp_swung", "nn_dzp_swung", "nn_dxd_swung", "nn_dzd_swung")
VEC_BC <- as.vector(outer(c("nn_dxp_", "nn_dzp_", "nn_dxd_", "nn_dzd_"),
                          c("ball", "cstr"), paste0))
PNNV   <- c("pnn_dxp_swung", "pnn_dzp_swung", "pnn_dxd_swung", "pnn_dzd_swung")
split_cols <- function(cols, s2) sub("swung", paste0("swung", s2), cols)

frz_hi <- function(t, tab_tr, col, has) {
  b <- max(tab_tr[get(has) == 1, get(col)])
  set(t, j = col, value = pmin(t[[col]], b)); invisible(t)
}
frz_both <- function(t, tab_tr, col, has) {
  b <- range(tab_tr[get(has) == 1, get(col)])
  set(t, j = col, value = pmin(pmax(t[[col]], b[1]), b[2])); invisible(t)
}

## ---- Part 1: ablation formulas from the cached combined fits ------------------

tl_of <- function(fit) attr(terms(fit$formula), "term.labels")
f_from <- function(tl) as.formula(paste("y ~ 1 + offset(eta) +", paste(tl, collapse = " + ")))

fitS <- readRDS("models/memfull/fit_swing_combined.rds")
tlS <- tl_of(fitS)
drop_S1 <- tlS[grepl("^te\\(nn_ddx_swung(z|c)", tlS) & grepl("has_nn_swung(z|c)_(sh|oh)", tlS)]
drop_S2 <- tlS[grepl("^te\\(nn_(dxp|dxd|ddx)_swung(z|c)", tlS) & grepl("_(sh|oh)", tlS)]
stopifnot(length(drop_S1) == 4, length(drop_S2) == 12, all(drop_S1 %in% drop_S2))

fitW <- readRDS("models/memfull/fit_whiff_combined.rds")
tlW <- tl_of(fitW)
drop_W1 <- tlW[grepl("^te\\(nn_ddx_swung,", tlW)]
drop_W2 <- tlW[grepl("^te\\(nn_(dxp|dxd|ddx)_(ball|cstr)", tlW)]
stopifnot(length(drop_W1) == 1, length(drop_W2) == 6)

ABL <- list(
  S1_platoon_dd      = list(stage = "swing", drop = drop_S1),
  S2_platoon_vectors = list(stage = "swing", drop = drop_S2),
  W1_dd_swung        = list(stage = "whiff", drop = drop_W1),
  W2_taken_vectors   = list(stage = "whiff", drop = drop_W2)
)

## ---- Part 2: fit ablations on the 2023 train of the memfull tables ------------

tabs <- list(swing = paste0("models/memfull/tab_swing", sfx, ".rds"),
             whiff = paste0("models/memfull/tab_whiff", sfx, ".rds"))
fits_abl <- list()
for (nm in names(ABL)) {
  a <- ABL[[nm]]
  cache <- paste0("models/ablation/fit_", nm, sfx, ".rds")
  if (file.exists(cache)) { fits_abl[[nm]] <- readRDS(cache); next }
  t <- readRDS(tabs[[a$stage]])
  if (SMOKE && !grepl("_smoke", tabs[[a$stage]])) {
    set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))]
  }
  tl <- if (a$stage == "swing") tlS else tlW
  f <- f_from(setdiff(tl, a$drop))
  tr <- t[split != "test"]
  cat("fitting", nm, "on", nrow(tr), "rows (dropped", length(a$drop), "terms)\n")
  fit <- fit_offset(f, tr)
  saveRDS(fit, cache); fits_abl[[nm]] <- fit
  rm(t, tr); invisible(gc())
}

## ---- Part 3: 2025 extended tables (frozen clamp protocol) ---------------------

T25S <- paste0("models/ablation/tab25x_swing", sfx, ".rds")
T25W <- paste0("models/ablation/tab25x_whiff", sfx, ".rds")
IDS25 <- paste0("models/ablation/ids25", sfx, ".rds")

if (!all(file.exists(c(T25S, T25W, IDS25)))) {
  cat("\n==== Part 3: 2025 extended tables ====\n")
  d <- load_season(2025)
  if (SMOKE) { set.seed(1); d <- d[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))] }
  saveRDS(unique(d[, .(game_pk, at_bat_number, pitch_number, batter, pitcher)]), IDS25)

  ## swing: VEC_BC + pnn z/c vectors onto tab25_swing_dist
  t25 <- readRDS(paste0("models/champion/tab25_swing_dist", if (SMOKE) "_smoke" else "", ".rds"))
  if (SMOKE) t25 <- t25[game_pk %in% unique(d$game_pk)]
  d <- setalloccol(d)
  setorder(d, game_pk, at_bat_number, pitch_number)
  d[, tau_row := pmax(t_plate - time_to_y(PLATE_PLANES[["front"]] + D_FT, vy0, ay), 0)]
  d[is.na(tau_row), tau_row := tau_seq]
  add_prev_relation(d, d$tau_row)
  d[, iz := abs(plate_x) <= 0.83 & plate_z_norm >= 0 & plate_z_norm <= 1 &
            !is.na(plate_x) & !is.na(plate_z_norm)]
  run_mem <- function() {
    old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_",
                names(d), value = TRUE)
    old <- old[!grepl("_sv$|swungz|swungc", old)]
    if (length(old)) d[, (old) := NULL]
    add_nearest_memory(d, d$tau_row); add_prev_pa_memory(d, d$tau_row)
  }
  stash <- function(cols, new) for (i in seq_along(cols)) d[, (new[i]) := get(cols[i])]
  run_mem()
  stash(VEC_BC, paste0(VEC_BC, "_sv"))
  d[, `:=`(is_whiff_sv = is_whiff, is_foul_sv = is_foul)]
  d[, `:=`(is_whiff = is_whiff_sv & iz, is_foul = is_foul_sv & iz)]
  run_mem()
  stash(PNNV, split_cols(PNNV, "z"))
  d[, `:=`(is_whiff = is_whiff_sv & !iz, is_foul = is_foul_sv & !iz)]
  run_mem()
  stash(PNNV, split_cols(PNNV, "c"))
  d[, `:=`(is_whiff = is_whiff_sv, is_foul = is_foul_sv)]
  newc <- c(paste0(VEC_BC, "_sv"), split_cols(PNNV, "z"), split_cols(PNNV, "c"))
  feat <- d[, c(KEY, newc), with = FALSE]
  setnames(feat, paste0(VEC_BC, "_sv"), VEC_BC)
  newc <- sub("_sv$", "", newc)
  t25[feat, on = KEY, (newc) := mget(paste0("i.", newc))]
  stopifnot(!anyNA(t25[, ..newc]))
  tr_s <- readRDS(tabs$swing)[split != "test"]
  for (cl in newc)
    frz_both(t25, tr_s, cl, sub("^(nn|pnn)_(dxp|dzp|dxd|dzd)_", "has_\\1_", cl))
  for (o in c("ball", "cstr")) {
    t25[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
    t25[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
    for (ax in c("x", "z")) frz_both(t25, tr_s, paste0("nn_dd", ax, "_", o), paste0("has_nn_", o))
  }
  for (o in c("swungz", "swungc")) {
    t25[, (paste0("pnn_ddx_", o)) := get(paste0("pnn_dxp_", o)) - get(paste0("pnn_dxd_", o))]
    t25[, (paste0("pnn_ddz_", o)) := get(paste0("pnn_dzp_", o)) - get(paste0("pnn_dzd_", o))]
    for (ax in c("x", "z")) frz_both(t25, tr_s, paste0("pnn_dd", ax, "_", o), paste0("has_pnn_", o))
  }
  # swungz memory location (B block): current - clamped delta, then frozen clamp
  t25[, nn_mxi_swungz := fifelse(has_nn_swungz == 1, x_in - nn_dxp_swungz, 0)]
  t25[, nn_mzn_swungz := fifelse(has_nn_swungz == 1,
       (plate_z - nn_dzp_swungz / 12 - sz_bot) / (sz_top - sz_bot), 0)]
  for (cl in c("nn_mxi_swungz", "nn_mzn_swungz")) frz_both(t25, tr_s, cl, "has_nn_swungz")
  rm(tr_s, feat); invisible(gc())
  saveRDS(t25, T25S); rm(t25); invisible(gc())

  ## whiff: VEC_BC + loc swung onto tab25_whiff
  t25w <- readRDS(paste0("models/champion/tab25_whiff", if (SMOKE) "_smoke" else "", ".rds"))
  if (SMOKE) t25w <- t25w[game_pk %in% unique(d$game_pk)]
  pc <- d[, c(KEY, "plate_x", "plate_z", "sz_bot", "sz_top", "stand"), with = FALSE]
  for (cl in c("plate_x", "plate_z", "sz_bot", "sz_top", "stand"))
    if (cl %in% names(t25w)) t25w[, (cl) := NULL]
  t25w <- merge(t25w, pc, by = KEY)
  # standard-pass memory at the whiff table's scalar tau
  old <- grep("^(nn|pnn)_(tun|sep|back|dc|dxp|dzp|dxd|dzd)_|^has_(nn|pnn)_", names(d), value = TRUE)
  old <- old[!grepl("_sv$|swungz|swungc", old)]
  if (length(old)) d[, (old) := NULL]
  add_nearest_memory(d, tau_seq)
  featw <- d[, c(KEY, VEC_BC), with = FALSE]
  t25w[featw, on = KEY, (VEC_BC) := mget(paste0("i.", VEC_BC))]
  stopifnot(!anyNA(t25w[, ..VEC_BC]))
  tr_w <- readRDS(tabs$whiff)[split != "test"]
  for (cl in VEC_BC)
    frz_both(t25w, tr_w, cl, sub("^nn_(dxp|dzp|dxd|dzd)_", "has_nn_", cl))
  for (o in c("ball", "cstr")) {
    t25w[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
    t25w[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
    for (ax in c("x", "z")) frz_both(t25w, tr_w, paste0("nn_dd", ax, "_", o), paste0("has_nn_", o))
  }
  t25w[, x_in := 12 * plate_x * fifelse(stand == "L", 1, -1)]
  t25w[, nn_mxi_swung := fifelse(has_nn_swung == 1, x_in - nn_dxp_swung, 0)]
  t25w[, nn_mzn_swung := fifelse(has_nn_swung == 1,
       (plate_z - nn_dzp_swung / 12 - sz_bot) / (sz_top - sz_bot), 0)]
  for (cl in c("nn_mxi_swung", "nn_mzn_swung")) frz_both(t25w, tr_w, cl, "has_nn_swung")
  rm(tr_w, featw, pc, d); invisible(gc())
  saveRDS(t25w, T25W); rm(t25w); invisible(gc())
}

## ---- Part 4: score once on 2025, two-way CI, verdicts -------------------------

pigeon_ci <- function(dv, bat, pit, B = 2000, seed = 1) {
  set.seed(seed)
  bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  nb <- max(bl); np <- max(pl)
  stats <- replicate(B, {
    w <- rpois(nb, 1)[bl] * rpois(np, 1)[pl]
    sum(w * dv) / sum(w)
  })
  quantile(stats, c(.025, .975))
}
llv <- function(y, p) { eps <- 1e-12; -(y * log(pmin(pmax(p, eps), 1 - eps)) + (1 - y) * log(pmin(pmax(1 - p, eps), 1))) }

ids <- readRDS(IDS25)
res <- list(); pfull <- list(); t25cache <- list()
get_t25 <- function(stage) {
  if (is.null(t25cache[[stage]])) t25cache[[stage]] <<- readRDS(if (stage == "swing") T25S else T25W)
  t25cache[[stage]]
}
for (stage in c("swing", "whiff")) {
  t25 <- get_t25(stage)
  fit_full <- if (stage == "swing") fitS else fitW
  pfull[[stage]] <- as.numeric(predict(fit_full, t25, type = "response"))
}
rm(fitS, fitW); invisible(gc())

for (nm in names(ABL)) {
  a <- ABL[[nm]]
  t25 <- get_t25(a$stage)
  p_abl <- as.numeric(predict(fits_abl[[nm]], t25, type = "response"))
  dv <- llv(t25$y, pfull[[a$stage]]) - llv(t25$y, p_abl)
  m <- merge(t25[, c(KEY, "y"), with = FALSE][, d := dv], ids, by = KEY)
  gci <- { per <- m[, .(s = sum(d), n = .N), by = game_pk]
           set.seed(1)
           st <- replicate(2000, { i <- sample.int(nrow(per), replace = TRUE); sum(per$s[i]) / sum(per$n[i]) })
           quantile(st, c(.025, .975)) }
  tci <- pigeon_ci(m$d, m$batter, m$pitcher)
  keep <- tci[2] < 0
  res[[nm]] <- data.table(ablation = nm, stage = a$stage, n_terms = length(a$drop),
    delta_2025 = mean(m$d), game_lo = gci[1], game_hi = gci[2],
    twoway_lo = tci[1], twoway_hi = tci[2], keep_component = keep)
  cat(sprintf("%-20s Δ2025 %.7f | game [%.7f, %.7f] | twoway [%.7f, %.7f] -> %s\n",
      nm, mean(m$d), gci[1], gci[2], tci[1], tci[2],
      if (keep) "블록 유지" else "블록 제거"))
  fits_abl[[nm]] <- NULL; invisible(gc())
}
out <- rbindlist(res)
fwrite(out, paste0("output/tables/ablation_2025", sfx, ".csv"))

## ---- Part 5: final frozen fits -------------------------------------------------

cat("\n==== Part 5: final frozen fits ====\n")
final_drop <- list(swing = character(), whiff = character())
if (!out[ablation == "S2_platoon_vectors", keep_component]) {
  final_drop$swing <- drop_S2
} else if (!out[ablation == "S1_platoon_dd", keep_component]) {
  final_drop$swing <- drop_S1
}
if (!out[ablation == "W1_dd_swung", keep_component]) final_drop$whiff <- c(final_drop$whiff, drop_W1)
if (!out[ablation == "W2_taken_vectors", keep_component]) final_drop$whiff <- c(final_drop$whiff, drop_W2)

for (stage in c("swing", "whiff")) {
  dr <- final_drop[[stage]]
  ffile <- paste0("models/champion/fit_", stage, "_final", sfx, ".rds")
  tl <- if (stage == "swing") tlS else tlW
  if (length(dr) == 0) {
    cat(stage, ": 제거 없음 — combined fit이 그대로 final\n")
    file.copy(paste0("models/memfull/fit_", stage, "_combined", sfx, ".rds"), ffile, overwrite = TRUE)
  } else if (file.exists(ffile)) {
    cat(stage, ": final fit 캐시 재사용\n")
  } else {
    t <- readRDS(tabs[[stage]])
    if (SMOKE && !grepl("_smoke", tabs[[stage]])) {
      set.seed(1); t <- t[game_pk %in% sample(unique(game_pk), min(300, uniqueN(game_pk)))]
    }
    cat("fitting final", stage, "(dropped", length(dr), "terms) on", nrow(t[split != "test"]), "rows\n")
    fit <- fit_offset(f_from(setdiff(tl, dr)), t[split != "test"])
    saveRDS(fit, ffile)
    # score on 2024 test and 2025
    te24 <- t[split == "test"]
    p24 <- as.numeric(predict(fit, te24, type = "response"))
    cat(sprintf("  final %s 2024 test ll: %.6f\n", stage, mean(llv(te24$y, p24))))
    t25 <- get_t25(stage)
    p25 <- as.numeric(predict(fit, t25, type = "response"))
    cat(sprintf("  final %s 2025 ll: %.6f (combined was %.6f)\n", stage,
        mean(llv(t25$y, p25)), mean(llv(t25$y, pfull[[stage]]))))
    rm(t, te24, fit); invisible(gc())
  }
}
saveRDS(final_drop, paste0("models/champion/final_dropped_terms", sfx, ".rds"))
cat("\nDone.\n")
