# 10a_contact_value_thin.R
# 단계 4·5의 얇은 슬라이스(scaffolding). 지위 제한(2026-12-20 사용자 확정):
# 여기서 나온 결론은 참고용일 뿐, 상류 사양의 적합·선택·기각 근거로 쓰지 않는다.
# practical question 정산은 완성판에서만.
#
# 무엇을: 컨택 이후를 조악하게 end-to-end로 닫는다.
#   4a) P(파울 | 컨택): binomial, 손그룹 4병렬 (컨택 = 스윙 & !헛스윙; foul_tip은 헛스윙)
#   4b) E[가치 | 인플레이]: gaussian 두 타깃 - xwOBAcon(질, 저분산) / delta_run_exp(run 단위)
#   5)  가치표: (결과 x 카운트)별 평균 delta_run_exp (2023) - Savant dre가 상태 전이까지
#       이미 가격화하므로 이 표가 얇은 MDP 역할을 한다. V(카운트) 표도 참고로 출력.
#   합성) 2024 보류 투구마다 E[dre] = P(스윙)[P(헛스윙)r(whiff,c) + P(컨택)(P(파울)r(foul,c)
#       + P(인플레이)E[dre|인플레이])] + P(테이크)[P(콜스트)r(cs,c) + P(볼)r(ball,c)]
#       를 만들어 실현 dre로 채점(MSE + 십분위 calibration). P(스윙)은 챔피언(시퀀스 포함)
#       vs eta_G(시퀀스 없음) 두 벌로 - 시퀀스가 run value 예측에 주는 몫의 참고치.
#   4a/4b의 컨택 모델은 시퀀스 없이 baseline 피처만 쓴다(얇음). 스윙하지 않은 공에 대한
#   P(헛스윙|스윙) 등 반사실 가지는 외삽이고 collider 주의(§9-⑦) - scaffolding 한계로 명시.
# 시간: 적합 4개 + 챔피언 예측 1회, 약 1.5~2.5시간. SMOKE=1이면 300경기.
# 출력: output/tables/contact_thin_{foul,value,chain,count_values,outcome_values}.csv
# 캐시: models/contact_thin/

library(data.table)
library(mgcv)
source("R/evaluation.R"); source("R/trajectory.R"); source("R/swing_data.R")
source("R/swing_features.R")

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

# 결과 보상 r(out, count) 머지
for (o in c("whiff", "foul", "cs", "ball")) {
  te24 <- merge(te24, ov[out5 == o, .(balls, strikes, r = r)], by = c("balls", "strikes"),
                all.x = TRUE, suffixes = c("", paste0("_", o)))
  setnames(te24, "r", paste0("r_", o))
}

# P(스윙): 챔피언(시퀀스 포함) vs eta_G(시퀀스 없음)
tab <- readRDS("models/champion/tab_swing_dist.rds")
pcol <- cache("models/contact_thin/champ_pswing_2024.rds", function() {
  ch <- readRDS("models/champion/fit_swing_dist.rds")
  tt <- tab[split == "test"]
  p <- as.numeric(predict(ch, tt, type = "response", discrete = TRUE))
  rm(ch); invisible(gc())
  tt[, c(KEY), with = FALSE][, p_champ := p][]
})
te24 <- merge(te24, pcol, by = KEY, all.x = TRUE)
te24 <- merge(te24, tab[split == "test", c(KEY, "eta"), with = FALSE], by = KEY, all.x = TRUE)
te24[, p_base := plogis(eta)]

chain_score <- function(psw) {
  psw * (te24$p_whiff * te24$r_whiff +
         (1 - te24$p_whiff) * (te24$p_foul_all * te24$r_foul + (1 - te24$p_foul_all) * te24$v_in)) +
  (1 - psw) * (te24$p_cs * te24$r_cs + (1 - te24$p_cs) * te24$r_ball)
}
te24[, ev_champ := chain_score(p_champ)]
te24[, ev_base  := chain_score(p_base)]
lg <- m[tr == TRUE, .(p_o = .N), by = .(out5, balls, strikes)][, p_o := p_o / sum(p_o), by = .(balls, strikes)]
lgw <- dcast(merge(lg, ov, by = c("out5", "balls", "strikes")), balls + strikes ~ out5,
             value.var = c("p_o", "r"), fill = 0)
lgw[, ev0 := p_o_whiff * r_whiff + p_o_foul * r_foul + p_o_cs * r_cs + p_o_ball * r_ball +
       p_o_inplay * r_inplay]
te24 <- merge(te24, lgw[, .(balls, strikes, ev0)], by = c("balls", "strikes"), all.x = TRUE)

ok <- te24[!is.na(ev_champ) & !is.na(delta_run_exp) & !is.na(ev_base)]
res <- data.table(
  what = c("카운트 평균(ev0)", "eta_G 사슬", "챔피언 사슬"),
  mse = c(ok[, sc(delta_run_exp, ev0)], ok[, sc(delta_run_exp, ev_base)],
          ok[, sc(delta_run_exp, ev_champ)]),
  n = nrow(ok))
print(res)
fwrite(res, "output/tables/contact_thin_chain.csv")

cal2 <- ok[, dec := cut(ev_champ, quantile(ev_champ, 0:10 / 10), include.lowest = TRUE, labels = FALSE)][
  , .(pred = mean(ev_champ), real = mean(delta_run_exp), n = .N), by = dec][order(dec)]
cat("\n챔피언 사슬 calibration (십분위):\n"); print(cal2)
fwrite(cal2, "output/tables/contact_thin_chain_calib.csv")
cat("\nDone.\n")
