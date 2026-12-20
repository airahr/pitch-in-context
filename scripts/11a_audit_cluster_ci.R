# 11a: 감사 E1+E9 — 소형 사양 비교의 CI를 cluster bootstrap으로 재채점한다.
#
# 무엇을: 1e-5급 소형 사양 개선들(08h 볼 분리, 08i swung 분리, 08l 벡터,
#   08m T1·T4, 08r 승자들)의 2024(08r은 거리 스택) log loss 차이 CI를
#   경기 / 타자 / 투수 / 타자×투수 two-way pigeonhole(Owen 2007) 네 기준,
#   B = 2000으로 다시 낸다. 적합은 하지 않는다 — 캐시된 fit으로 예측만 한다.
# 왜: 경기 bootstrap은 같은 타자의 ~150경기를 독립 표본으로 섞는다.
#   시퀀스 감수성이 타자 특성(s_i retest 0.23)이므로 Δll은 타자 단위로
#   몰려 있고, 경기 CI는 과소평가다. 네 CI 중 가장 넓은 것이 판정 기준.
#   B=200 percentile의 Monte Carlo 오차(E9)도 B=2000으로 함께 해소.
# 어떻게: 비교마다 (fit_new, fit_old, table)을 로드해 test 행에서 예측,
#   per-row Δll을 models/audit_ci/pred_<이름>.rds에 캐시(재실행 시 예측 생략).
#   클러스터 id는 pitches.rds에서 SEQ_KEY로 merge.
# 시간: 예측이 지배적. 전체 약 30~60분. SMOKE=1이면 test 200경기만.
# 출력: output/tables/audit_cluster_ci.csv

suppressMessages({library(data.table); library(mgcv)})
source("R/evaluation.R")
SMOKE <- nzchar(Sys.getenv("SMOKE"))
sfx <- if (SMOKE) "_smoke" else ""
dir.create("models/audit_ci", showWarnings = FALSE, recursive = TRUE)

ARC <- "models/archive"
REG <- list(
  # name, fit_new, fit_old, tab, prep (NULL / "dd" / "dd+platoon")
  list("08h_ball_split_swing",  file.path(ARC, "ballmem/fit_M1.rds"),  file.path(ARC, "ballmem/fit_M0.rds"),  file.path(ARC, "ballmem/tab.rds"),  NULL),
  list("08i_swung_split_swing", file.path(ARC, "swungmem/fit_M1.rds"), file.path(ARC, "ballmem/fit_M0.rds"),  file.path(ARC, "swungmem/tab.rds"), NULL),
  list("08l_vectors_swing",     file.path(ARC, "vecmem/fit_swing_M1.rds"), file.path(ARC, "vecmem/fit_swing_M0.rds"), file.path(ARC, "vecmem/tab_swing.rds"), NULL),
  list("08l_vectors_whiff",     file.path(ARC, "vecmem/fit_whiff_M1.rds"), file.path(ARC, "vecmem/fit_whiff_M0.rds"), file.path(ARC, "vecmem/tab_whiff.rds"), NULL),
  list("08m_T1_diffvec_swing",  file.path(ARC, "memtests/fit_T1_diffvec_swing.rds"), file.path(ARC, "vecmem/fit_swing_M1.rds"), file.path(ARC, "vecmem/tab_swing.rds"), "dd"),
  list("08m_T1_diffvec_whiff",  file.path(ARC, "memtests/fit_T1_diffvec_whiff.rds"), file.path(ARC, "vecmem/fit_whiff_M1.rds"), file.path(ARC, "vecmem/tab_whiff.rds"), "dd"),
  list("08m_T4_platoon_swing",  file.path(ARC, "memtests/fit_T4_platoon_swing.rds"), file.path(ARC, "memtests/fit_T1_diffvec_swing.rds"), file.path(ARC, "vecmem/tab_swing.rds"), "dd+platoon"),
  list("08m_T4_platoon_whiff",  file.path(ARC, "memtests/fit_T4_platoon_whiff.rds"), file.path(ARC, "memtests/fit_T1_diffvec_whiff.rds"), file.path(ARC, "vecmem/tab_whiff.rds"), "dd+platoon")
)
# 08r 승자들(거리 스택, 챔피언 대비): 존재하는 fit만 자동 포함
mf <- list(
  c("08r_A_taken_vectors_swing",  "models/memfull/fit_swing_A_taken_vectors.rds",  "models/champion/fit_swing_dist.rds", "models/memfull/tab_swing.rds"),
  c("08r_B_swungz_location_swing","models/memfull/fit_swing_B_swungz_location.rds","models/champion/fit_swing_dist.rds", "models/memfull/tab_swing.rds"),
  c("08r_C_pnn_vectors_swing",    "models/memfull/fit_swing_C_pnn_vectors.rds",    "models/champion/fit_swing_dist.rds", "models/memfull/tab_swing.rds"),
  c("08r_combined_swing",         "models/memfull/fit_swing_combined.rds",         "models/champion/fit_swing_dist.rds", "models/memfull/tab_swing.rds"),
  c("08r_A_taken_vectors_whiff",  "models/memfull/fit_whiff_A_taken_vectors.rds",  "models/champion/fit_whiff.rds",      "models/memfull/tab_whiff.rds"),
  c("08r_B_swung_location_whiff", "models/memfull/fit_whiff_B_swung_location.rds", "models/champion/fit_whiff.rds",      "models/memfull/tab_whiff.rds"),
  c("08r_combined_whiff",         "models/memfull/fit_whiff_combined.rds",         "models/champion/fit_whiff.rds",      "models/memfull/tab_whiff.rds")
)
for (m in mf) if (file.exists(m[2])) REG[[length(REG) + 1]] <- list(m[1], m[2], m[3], m[4], NULL)

# ---- 비교별 feature 재구성(아카이브 스크립트와 동일 정의) ---------------------
prep_dd <- function(t) {
  cls <- unique(sub("^nn_dxp_", "", grep("^nn_dxp_", names(t), value = TRUE)))
  for (o in cls) {
    if (paste0("nn_ddx_", o) %in% names(t)) next
    t[, (paste0("nn_ddx_", o)) := get(paste0("nn_dxp_", o)) - get(paste0("nn_dxd_", o))]
    t[, (paste0("nn_ddz_", o)) := get(paste0("nn_dzp_", o)) - get(paste0("nn_dzd_", o))]
    for (ax in c("x", "z")) {
      cl <- paste0("nn_dd", ax, "_", o)
      b <- quantile(t[split != "test" & get(paste0("has_nn_", o)) == 1, get(cl)], c(0.005, 0.995))
      set(t, j = cl, value = pmin(pmax(t[[cl]], b[1]), b[2]))
    }
  }
}
prep_platoon <- function(t) {
  if (!"sh" %in% names(t)) t[, sh := as.numeric(substr(hand_group, 1, 1) == substr(hand_group, 3, 3))]
  cls <- unique(sub("^nn_dxp_", "", grep("^nn_dxp_", names(t), value = TRUE)))
  for (o in cls) {
    h <- paste0("has_nn_", o)
    if (!paste0(h, "_sh") %in% names(t)) {
      t[, (paste0(h, "_sh")) := get(h) * sh]
      t[, (paste0(h, "_oh")) := get(h) * (1 - sh)]
    }
  }
}

# ---- 클러스터 CI ---------------------------------------------------------------
cluster_ci <- function(d, cl, B = 2000, seed = 1) {
  set.seed(seed)
  per <- data.table(cl = cl, d = d)[, .(s = sum(d), n = .N), by = cl]
  stats <- replicate(B, {
    idx <- sample.int(nrow(per), replace = TRUE)
    sum(per$s[idx]) / sum(per$n[idx])
  })
  quantile(stats, c(.025, .975))
}
pigeon_ci <- function(d, bat, pit, B = 2000, seed = 1) {
  set.seed(seed)
  bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  nb <- max(bl); np <- max(pl)
  stats <- replicate(B, {
    w <- rpois(nb, 1)[bl] * rpois(np, 1)[pl]
    sum(w * d) / sum(w)
  })
  quantile(stats, c(.025, .975))
}

ll <- function(y, p) { eps <- 1e-12; -(y * log(pmin(pmax(p, eps), 1 - eps)) + (1 - y) * log(pmin(pmax(1 - p, eps), 1))) }

ids <- readRDS("data/processed/pitches.rds")[, .(game_pk, at_bat_number, pitch_number, batter, pitcher)]

res <- list()
for (r in REG) {
  name <- r[[1]]
  ok <- TRUE
  pf <- paste0("models/audit_ci/pred_", name, sfx, ".rds")
  if (file.exists(pf)) { pd <- readRDS(pf) } else {
    if (!all(file.exists(c(r[[2]], r[[3]], r[[4]])))) { cat("skip (파일 없음):", name, "\n"); next }
    cat("predicting:", name, "\n")
    t <- setalloccol(readRDS(r[[4]]))
    if (!is.null(r[[5]])) { prep_dd(t); if (r[[5]] == "dd+platoon") prep_platoon(t) }
    te <- t[split == "test"]
    rm(t); invisible(gc())
    if (SMOKE) { set.seed(1); te <- te[game_pk %in% sample(unique(game_pk), min(200, uniqueN(game_pk)))] }
    fa <- readRDS(r[[2]])
    p_new <- tryCatch(as.numeric(predict(fa, te, type = "response")), error = function(e) { cat("skip(예측 실패):", name, conditionMessage(e), "\n"); NULL })
    rm(fa); invisible(gc())
    if (is.null(p_new)) { ok <- FALSE } else {
    fb <- readRDS(r[[3]]); p_old <- as.numeric(predict(fb, te, type = "response")); rm(fb); invisible(gc())
    pd <- te[, .(game_pk, at_bat_number, pitch_number, y)]
    pd[, d := ll(y, p_new) - ll(y, p_old)]
    pd <- merge(pd, ids, by = c("game_pk", "at_bat_number", "pitch_number"))
    saveRDS(pd, pf)
    }
    rm(te); invisible(gc())
  }
  if (!ok) next
  est <- mean(pd$d)
  cg <- cluster_ci(pd$d, pd$game_pk)
  cb <- cluster_ci(pd$d, pd$batter)
  cp <- cluster_ci(pd$d, pd$pitcher)
  c2 <- pigeon_ci(pd$d, pd$batter, pd$pitcher)
  widest <- rbind(cg, cb, cp, c2)
  w <- which.max(widest[, 2] - widest[, 1])
  survives <- widest[w, 2] < 0
  res[[name]] <- data.table(comparison = name, estimate = est,
    game_lo = cg[1], game_hi = cg[2], batter_lo = cb[1], batter_hi = cb[2],
    pitcher_lo = cp[1], pitcher_hi = cp[2], twoway_lo = c2[1], twoway_hi = c2[2],
    widest = c("game", "batter", "pitcher", "twoway")[w], survives_widest = survives)
  cat(sprintf("%-28s est %.7f | game [%.7f, %.7f] | 최광 %s [%.7f, %.7f] %s\n",
      name, est, cg[1], cg[2], c("game", "batter", "pitcher", "twoway")[w],
      widest[w, 1], widest[w, 2], if (survives) "생존" else "** 0 포함 **"))
}
out <- rbindlist(res)
fwrite(out, paste0("output/tables/audit_cluster_ci", sfx, ".csv"))
cat("\nsaved output/tables/audit_cluster_ci", sfx, ".csv (", nrow(out), " comparisons )\n", sep = "")
