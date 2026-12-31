# 27a_chain_fill.R
# What: fill the two holes of the thin run-value chain (20b).
#   hole 1: P(called strike | take). 20b used the pre-repair take score, and a count mean for swung pitches.
#           Here: repaired take stack (22b, eta_seq) for taken pitches; for swung pitches the repaired
#           baseline (T3 + 22a repair layer) predicted as if the pitch had been taken.
#   hole 2: P(whiff | swing) for pitches not swung at. 20b used a count x pitch-type mean.
#           Here: the thin whiff model predicted on every pitch (refit once with saved group fits).
#   Then the chain is recomposed and compared with the 20b chain on 2024 realized delta_run_exp.
# Status: scaffolding (stage 4-5 thin slice). Never use it to choose upstream specs.
# Time: about 40 minutes. Output: output/tables/chain_fill{,_shift}.csv
# ---- everything down to the reward merge is 10a verbatim (cached) ----
library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R")
source("R/swing_features.R")
if (nzchar(Sys.getenv("SMOKE"))) stop("no smoke mode: the caches are full-sample")

SMOKE <- nzchar(Sys.getenv("SMOKE"))
dir.create("models/contact_thin", showWarnings = FALSE, recursive = TRUE)
KEY <- c("game_pk", "at_bat_number", "pitch_number")
CORES <- 4

cache <- function(f, builder) {
  if (file.exists(f)) return(readRDS(f))
  x <- builder(); saveRDS(x, f); x
}

## ---- 데이터 ----------------------------------------------------------------
d <- readRDS("data/processed/pitches.rds")
cv <- readRDS("data/processed/contact_values_2023_2024.rds")

m <- prepare_swing_data(d, stage = "swing", ref_year = 2023)
m <- prepare_swing_features(m)
rm(d); invisible(gc())
cv[, delta_run_exp := NULL]
m <- merge(m, cv, by = KEY, all.x = TRUE)
if (SMOKE) { set.seed(10); m <- m[game_pk %in% sample(unique(game_pk), 300)] }

# 얇은 슬라이스의 분할: 2023 = train, 2024 = score (모델 선택 없음)
m[, tr := game_year == 2023]

# 결과 라벨 (스윙 프레임 기준)
m[, out5 := fcase(is_swing & is_whiff, "whiff",
                  is_swing & is_foul, "foul",
                  is_swing & is_inplay, "inplay",
                  !is_swing & is_called_strike, "cs",
                  default = "ball")]
m[, contacted := is_swing & !is_whiff]

## ---- 단계 5(얇음): 가치표 --------------------------------------------------
# (결과 x 카운트) 평균 dre - dre가 카운트 전이·타석 종료를 이미 가격화한다.
ov <- m[tr == TRUE & !is.na(delta_run_exp),
        .(r = mean(delta_run_exp), n = .N), by = .(out5, balls, strikes)]
fwrite(ov, "output/tables/contact_thin_outcome_values.csv")

# 참고용 V(카운트): 그 카운트에서 타석 끝까지의 dre 누적합 평균
va <- m[!is.na(delta_run_exp)][order(game_pk, at_bat_number, pitch_number)]
va[, cum_before := cumsum(delta_run_exp) - delta_run_exp, by = .(game_pk, at_bat_number)]
va[, fut := rev(cumsum(rev(delta_run_exp))), by = .(game_pk, at_bat_number)]
cnt_v <- va[tr == TRUE, .(V = mean(cum_before), martingale_chk = mean(fut), n = .N),
            by = .(balls, strikes)][order(balls, strikes)]
fwrite(cnt_v, "output/tables/contact_thin_count_values.csv")
cat("V(count) = 0-0 대비 도달 가치; martingale_chk는 0 근처여야 정상:\n"); print(cnt_v)
rm(va); invisible(gc())

## ---- 단계 4 적합 (얇음: baseline 피처만) ------------------------------------
f_thin <- function(resp) as.formula(paste(resp, "~ count_state + pitch_type +
  s(release_speed, k = 10) + te(pfx_x_arm, pfx_z, k = c(6, 6)) +
  te(plate_x, plate_z_norm, k = c(10, 10)) +
  s(batter, bs = 're') + s(pitcher, bs = 're')"))

# 4a. P(파울 | 컨택)
mc <- m[contacted == TRUE]
mc[, y := as.integer(is_foul)]
foul <- cache("models/contact_thin/foul_eta.rds", function() {
  fit_by_group(mc, f_thin("y"), mc$tr, rep(TRUE, nrow(mc)), CORES,
               save_prefix = if (SMOKE) NULL else "models/contact_thin/foul",
               re_vars = c("batter", "pitcher"))
})
mc[, p_foul := plogis(foul)]
ll_f <- mc[tr == FALSE, log_loss(y, pmin(pmax(p_foul, 1e-6), 1 - 1e-6))]
cb <- mc[tr == TRUE, .(p0 = mean(y)), by = count_state]
mc <- merge(mc, cb, by = "count_state", all.x = TRUE)
ll_f0 <- mc[tr == FALSE, log_loss(y, p0)]
cat(sprintf("foul|contact 2024: thin %.5f vs count-only %.5f\n", ll_f, ll_f0))

# 4b. 인플레이 가치: gaussian 두 타깃 (단일 bam, RE 포함)
mi <- m[out5 == "inplay" & !is.na(delta_run_exp)]
fit_val <- function(resp, file) {
  cache(file, function() {
    fit <- bam(f_thin(resp), data = droplevels(mi[tr == TRUE]), discrete = TRUE, nthreads = 2)
    eta <- predict_with_unseen(fit, mi[tr == TRUE], mi, c("batter", "pitcher"), type = "link")
    if (!SMOKE) saveRDS(fit, sub("_eta", "_fit", file))
    eta
  })
}
mi[, v_dre  := fit_val("delta_run_exp", "models/contact_thin/value_dre_eta.rds")]
has_xw <- !is.na(mi$estimated_woba_using_speedangle)
mi2 <- mi[has_xw]
mi2[, v_xw := fit_val("estimated_woba_using_speedangle",
                      "models/contact_thin/value_xw_eta.rds")[has_xw]]

sc <- function(y, p) mean((y - p)^2)
val_rows <- rbindlist(list(
  data.table(target = "delta_run_exp", what = "thin model",
             mse = mi[tr == FALSE, sc(delta_run_exp, v_dre)]),
  data.table(target = "delta_run_exp", what = "train mean",
             mse = mi[tr == FALSE, sc(delta_run_exp, mi[tr == TRUE, mean(delta_run_exp)])]),
  data.table(target = "woba_value (실현)", what = "thin xwOBAcon model",
             mse = mi2[tr == FALSE & !is.na(woba_value), sc(woba_value, v_xw)]),
  data.table(target = "woba_value (실현)", what = "오라클 상한(실제 타구 EV·LA를 본 Savant xwOBAcon)",
             mse = mi2[tr == FALSE & !is.na(woba_value),
                       sc(woba_value, estimated_woba_using_speedangle)]),
  data.table(target = "woba_value (실현)", what = "train mean",
             mse = mi2[tr == FALSE & !is.na(woba_value), sc(woba_value, mi2[tr == TRUE, mean(woba_value, na.rm = TRUE)])])
))
print(val_rows)
fwrite(val_rows, "output/tables/contact_thin_value.csv")

# calibration: dre 모델 십분위
calib <- mi[tr == FALSE][, dec := cut(v_dre, quantile(v_dre, 0:10 / 10), include.lowest = TRUE, labels = FALSE)][
  , .(pred = mean(v_dre), real = mean(delta_run_exp), n = .N), by = dec][order(dec)]
print(calib)
fwrite(calib, "output/tables/contact_thin_value_calib.csv")
fwrite(data.table(what = c("thin", "count-only"), ll_2024 = c(ll_f, ll_f0)),
       "output/tables/contact_thin_foul.csv")

## ---- 반사실 가지 확률 (얇은 whiff|swing 모델) --------------------------------
ms <- m[is_swing == TRUE]
ms[, y := as.integer(is_whiff)]
wh <- cache("models/contact_thin/whiff_eta.rds", function() {
  fit_by_group(ms, f_thin("y"), ms$tr, rep(TRUE, nrow(ms)), CORES,
               re_vars = c("batter", "pitcher"))
})
ms[, p_whiff := plogis(wh)]

## ---- 합성: 투구 기대 run value ----------------------------------------------
# 가지 확률을 전 투구로 확장: 컨택 모델들은 스윙 프레임 피처만 쓰므로 전 행 예측 가능.
# (스윙 안 한 공에 대한 whiff/foul/value는 외삽 - scaffolding 한계)
pred_all <- function(prefix, dat) {
  groups <- sort(unique(dat$hand_group))
  out <- rep(NA_real_, nrow(dat))
  for (g in groups) {
    f <- sprintf("models/contact_thin/%s_%s.rds", prefix, g)
    if (!file.exists(f)) next
    fit <- readRDS(f)
    idx <- which(dat$hand_group == g)
    tr_g <- droplevels(mc[tr == TRUE & hand_group == g])
    out[idx] <- predict_with_unseen(fit, tr_g, dat[idx], c("batter", "pitcher"), type = "link")
    rm(fit); invisible(gc())
  }
  out
}

te24 <- m[tr == FALSE]
if (!SMOKE) {
  te24[, p_foul_all := plogis(pred_all("foul", te24))]
} else te24[, p_foul_all := mean(mc$y)]

# whiff eta는 ms(스윙 행)에서만 캐시됨 - 전 행 확장은 같은 식 재적합이 필요해
# 얇은 슬라이스에서는 스윙 행 값 + 비스윙 행은 (카운트 x 구종) 평균으로 메운다.
te24 <- merge(te24, ms[, c(KEY, "p_whiff"), with = FALSE], by = KEY, all.x = TRUE)
wh_tab <- ms[tr == TRUE, .(pw = mean(y)), by = .(count_state, pitch_type)]
te24 <- merge(te24, wh_tab, by = c("count_state", "pitch_type"), all.x = TRUE)
te24[is.na(p_whiff), p_whiff := pw][is.na(p_whiff), p_whiff := ms[tr == TRUE, mean(y)]]

# 인플레이 가치 전 행: value_dre fit 하나로 예측
if (!SMOKE && file.exists("models/contact_thin/value_dre_fit.rds")) {
  vf <- readRDS("models/contact_thin/value_dre_fit.rds")
  te24[, v_in := predict_with_unseen(vf, droplevels(mi[tr == TRUE]), te24,
                                     c("batter", "pitcher"), type = "link")]
  rm(vf); invisible(gc())
} else te24[, v_in := mi[tr == TRUE, mean(delta_run_exp)]]

# 테이크 가지: P(콜스트|테이크) - 심판 기억 baseline eta (2023+2024 take 표본)
tk <- readRDS("data/processed/take_baseline_ump_eta.rds")
etac <- intersect(c("eta_best", "eta", "eta_ump"), names(tk))[1]
if (is.na(etac)) etac <- setdiff(names(tk), KEY)[1]
te24 <- merge(te24, tk[, c(KEY, etac), with = FALSE], by = KEY, all.x = TRUE)
te24[, p_cs := plogis(get(etac))]
cs_tab <- m[tr == TRUE & !is_swing, .(pc = mean(is_called_strike)), by = count_state]
te24 <- merge(te24, cs_tab, by = "count_state", all.x = TRUE)
te24[is.na(p_cs), p_cs := pc]

## ---- hole 1: P(called strike | take) on every 2024 pitch ----
pcs <- cache("models/contact_thin/pcs_all_2024.rds", function() {
  d2 <- readRDS("data/processed/pitches.rds")
  d2[game_year == 2024 & is_swing == TRUE, is_swing := FALSE]     # 2023 rows untouched: same clamps, levels, splits
  a <- prepare_swing_features(d2, stage = "take"); rm(d2); invisible(gc())
  add_count_grp(a)
  a[, plate_z_abs := plate_z]; clamp_cols(a, "plate_z_abs")
  a[, pitch_grp := factor(fifelse(pitch_type %in% c("FF", "SI", "FC"), "FB",
                          fifelse(pitch_type %in% c("SL", "CU", "ST", "KC", "SV"), "BR", "OS")))]
  a[, count_state := factor(count_state)]
  a[, `:=`(strikes_f = factor(strikes), balls_f = factor(balls))]
  eta_B <- rep(NA_real_, nrow(a)); eta_R <- rep(NA_real_, nrow(a))
  for (g in sort(unique(a$hand_group))) {
    idx <- which(a$hand_group == g & a$game_year == 2024)
    tr  <- droplevels(a[game_year == 2023 & hand_group == g])
    fit <- readRDS(sprintf("models/take_T3_%s.rds", g))
    eta_B[idx] <- predict_with_unseen(fit, tr, a[idx], TAKE_RE$T3, type = "link")
    fr <- readRDS(sprintf("models/repair/take_repair_%s.rds", g))
    nd <- copy(a[idx]); nd[, eta_B := eta_B[idx]]
    for (v in intersect(all.vars(formula(fr)), names(nd))) if (is.factor(fr$model[[v]])) {
      lv <- levels(fr$model[[v]]); z <- as.character(nd[[v]])
      z[!z %in% lv] <- names(which.max(table(fr$model[[v]])))
      set(nd, j = v, value = factor(z, levels = lv))
    }
    eta_R[idx] <- as.numeric(predict(fr, nd, type = "link"))
    rm(fit, fr, nd); invisible(gc()); cat("take scores predicted for", g, "\n")
  }
  a[game_year == 2024, c(KEY), with = FALSE][, `:=`(eta_B_all = eta_B[a$game_year == 2024], eta_R_all = eta_R[a$game_year == 2024])]
})
tr_take <- readRDS("data/processed/take_baseline_repair_ump_eta.rds")
chk <- merge(pcs, tr_take[, c(KEY, "eta_B", "eta_R", "eta_seq"), with = FALSE], by = KEY)
cat(sprintf("reproduction on actual 2024 takes (n %d): max |eta_B diff| %.4f, max |eta_R diff| %.4f, mean |eta_R diff| %.5f\n",
    nrow(chk), max(abs(chk$eta_B_all - chk$eta_B)), max(abs(chk$eta_R_all - chk$eta_R)), mean(abs(chk$eta_R_all - chk$eta_R))))
stopifnot(mean(abs(chk$eta_R_all - chk$eta_R)) < 0.02)
te24 <- merge(te24, pcs[, c(KEY, "eta_R_all"), with = FALSE], by = KEY, all.x = TRUE)
te24 <- merge(te24, tr_take[, c(KEY, "eta_seq"), with = FALSE], by = KEY, all.x = TRUE)
te24[, p_cs2 := plogis(fifelse(!is.na(eta_seq), eta_seq, eta_R_all))]
cat(sprintf("P(called strike): rows with the full take stack %d | repaired baseline only %d | missing %d\n",
    te24[, sum(!is.na(eta_seq))], te24[, sum(is.na(eta_seq) & !is.na(eta_R_all))], te24[, sum(is.na(p_cs2))]))

## ---- hole 2: thin P(whiff | swing) on every 2024 pitch ----
pw_all <- cache("models/contact_thin/whiff_all_2024.rds", function() {
  out <- rep(NA_real_, nrow(te24))
  res <- parallel::mclapply(sort(unique(ms$hand_group)), function(g) {
    tr_g <- droplevels(ms[tr == TRUE & hand_group == g])
    fit <- bam(f_thin("y"), family = binomial, data = tr_g, discrete = TRUE)
    idx <- which(te24$hand_group == g)
    list(idx = idx, eta = predict_with_unseen(fit, tr_g, te24[idx], c("batter", "pitcher"), type = "link"))
  }, mc.cores = CORES)
  for (r in res) { if (inherits(r, "try-error")) stop(r); out[r$idx] <- r$eta }
  data.table(te24[, c(KEY), with = FALSE], pw_thin_all = plogis(out))
})
te24 <- merge(te24, pw_all, by = KEY, all.x = TRUE)
cat(sprintf("thin whiff on swung 2024 pitches: correlation of the refit with the cached thin score %.4f\n",
    te24[!is.na(pw_thin_all) & is_swing == TRUE, cor(pw_thin_all, p_whiff)]))

# 결과 보상 r(out, count) 머지
for (o in c("whiff", "foul", "cs", "ball")) {
  te24 <- merge(te24, ov[out5 == o, .(balls, strikes, r = r)], by = c("balls", "strikes"),
                all.x = TRUE, suffixes = c("", paste0("_", o)))
  setnames(te24, "r", paste0("r_", o))
}

## ---- current stack: P(swing) and P(whiff | swing) with and without sequence ----
pigeon_ci <- function(dv, bat, pit, B = 2000) {
  set.seed(1); bl <- as.integer(factor(bat)); pl <- as.integer(factor(pit))
  quantile(replicate(B, { w <- rpois(max(bl), 1)[bl] * rpois(max(pl), 1)[pl]; sum(w * dv) / sum(w) }), c(.025, .975))
}
ts <- readRDS("models/champion/final_tab_swing_r5.rds")[split == "test"]
sw <- ts[, c(KEY), with = FALSE]
set(sw, j = "ps_old_base", value = plogis(ts$eta_G_old))
set(sw, j = "ps_old_seq",  value = plogis(ts$eta_champ_old))
set(sw, j = "ps_base",     value = plogis(ts$eta_G))
set(sw, j = "ps_seq",      value = plogis(ts$eta_champ))
rm(ts); invisible(gc())
tw <- readRDS("models/champion/final_tab_whiff_r3.rds")[split == "test"]
wf <- tw[, c(KEY), with = FALSE]
set(wf, j = "pw_base", value = plogis(tw$eta_G))
set(wf, j = "pw_seq",  value = plogis(tw$eta_champ))
set(wf, j = "tw_has", value = 1L)
rm(tw); invisible(gc())
x <- merge(te24, sw, by = KEY)
x <- merge(x, wf, by = KEY, all.x = TRUE)
# rows that were not swung keep the thin fill-in for P(whiff | swing) in both versions
x[is.na(pw_base), pw_base := p_whiff][is.na(pw_seq), pw_seq := p_whiff]
x <- x[!is.na(delta_run_exp) & !is.na(p_cs) & !is.na(v_in) & !is.na(p_foul_all)]

x[, pw_seq2 := fifelse(is.na(tw_has), pw_thin_all, pw_seq)][, pw_base2 := fifelse(is.na(tw_has), pw_thin_all, pw_base)]
x <- x[!is.na(p_cs2) & !is.na(pw_seq2)]
chain <- function(psw, pwh, pcs) {
  psw * (pwh * x$r_whiff + (1 - pwh) * (x$p_foul_all * x$r_foul + (1 - x$p_foul_all) * x$v_in)) +
  (1 - psw) * (pcs * x$r_cs + (1 - pcs) * x$r_ball)
}
ev <- list(
  base       = chain(x$ps_base, x$pw_base,  x$p_cs),
  seq        = chain(x$ps_seq,  x$pw_seq,   x$p_cs),
  base_cs    = chain(x$ps_base, x$pw_base,  x$p_cs2),
  seq_cs     = chain(x$ps_seq,  x$pw_seq,   x$p_cs2),
  base_fill  = chain(x$ps_base, x$pw_base2, x$p_cs2),
  seq_fill   = chain(x$ps_seq,  x$pw_seq2,  x$p_cs2))
yv <- x$delta_run_exp
se <- lapply(ev, function(p) (yv - p)^2)
res <- data.table(what = names(ev), mse = sapply(se, mean), n = nrow(x))
print(res)
cmp <- function(a, b) {
  dv <- se[[a]] - se[[b]]; ci <- pigeon_ci(dv, x$batter, x$pitcher)
  data.table(new = a, old = b, diff = mean(dv), lo = ci[1], hi = ci[2])
}
gains <- rbind(cmp("seq", "base"), cmp("seq_cs", "seq"), cmp("seq_fill", "seq_cs"), cmp("seq_fill", "seq"),
               cmp("seq_fill", "base_fill"))
print(gains)
fwrite(merge(res, gains, by.x = "what", by.y = "new", all = TRUE), "output/tables/chain_fill.csv")
## why the 20b chain scored better: its fill rule depended on what happened to the pitch
## (count mean of P(called strike) exactly when the pitch was swung at). Check with uniform rules.
ev2 <- list(
  cs_mean_all  = chain(x$ps_seq, x$pw_seq2, x$pc),                              # no location in the take branch, any row
  cs_leak      = chain(x$ps_seq, x$pw_seq2, fifelse(x$is_swing, x$pc, x$p_cs2)), # 20b rule: mean only for swung rows
  cs_filled    = ev$seq_fill)
se2 <- lapply(ev2, function(p) (yv - p)^2)
cat("fill-rule check (mse):\n"); print(sapply(se2, mean))
for (pr in list(c("cs_filled", "cs_mean_all"), c("cs_leak", "cs_filled"))) {
  dv <- se2[[pr[1]]] - se2[[pr[2]]]; ci <- pigeon_ci(dv, x$batter, x$pitcher)
  cat(sprintf("  %s vs %s: %.7f [twoway %.7f, %.7f]\n", pr[1], pr[2], mean(dv), ci[1], ci[2]))
}
cat("by what happened, mse of the 20b chain -> filled chain:\n")
x[, `:=`(se_old = se$seq, se_new = se$seq_fill)]
print(x[, .(n = .N, old = mean(se_old), new = mean(se_new), diff = mean(se_new - se_old)), by = out5][order(out5)])
dlt <- ev$seq_fill - ev$base_fill; d0 <- ev$seq - ev$base
cat(sprintf("sd of expected run value of a pitch: %.4f -> %.4f | sd of the sequence shift: %.4f -> %.4f\n",
    sd(ev$seq), sd(ev$seq_fill), sd(d0), sd(dlt)))
x[, dlt := dlt]
by_cnt <- x[, .(n = .N, sd_shift = sd(dlt), mean_abs = mean(abs(dlt))), by = .(balls, strikes)][order(balls, strikes)]
print(by_cnt); fwrite(by_cnt, "output/tables/chain_fill_shift.csv")
x[, q := cut(ev$seq_fill, quantile(ev$seq_fill, 0:10 / 10), include.lowest = TRUE, labels = FALSE)]
x[, `:=`(p_new = ev$seq_fill)]
cat("decile calibration of the filled chain:\n"); print(x[, .(pred = mean(p_new), real = mean(delta_run_exp), n = .N), by = q][order(q)])
x[, res_base := yv - ev$base_fill]
cat("slope of realized residual on predicted sequence shift:\n"); print(summary(lm(res_base ~ dlt, data = x))$coefficients)
cat("\nDone.\n")
