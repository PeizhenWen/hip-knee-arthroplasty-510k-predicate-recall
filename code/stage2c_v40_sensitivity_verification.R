#!/usr/bin/env Rscript
# Article 25 (v4.0 — sensitivity Arbitration Verification Suite)
# Lightweight verification calculations requested during 1-to-1 critical arbitration:
#  1. Unclustered AG Cox WITH log_n_pred (decomposing clustering vs predicate-count attenuation for A25-01)
#  2. Delete-1-applicant jackknife 95% CIs for 10-year Hip, Knee, and Knee-minus-Hip recall incidence difference + clustered Cox Knee vs Hip (A25-11)
#  3. Strict FDA public posting-date deterministic missing-exposure scenarios across all 1,605 clearances (A25-07)

suppressPackageStartupMessages({
  library(survival)
  library(jsonlite)
})

base_dir <- str(Path(__file__).resolve().parents[1])
res_dir  <- file.path(base_dir, "_WORK", "03_results")
censor_date <- as.Date("2026-10-28")

df <- read.csv(file.path(res_dir, "arthroplasty_devices_v32_posted.csv"), stringsAsFactors = FALSE)
df$t0 <- as.Date(df$decision_date)
df$t_ev <- as.Date(ifelse(df$first_recall_date != "" & !is.na(df$first_recall_date), df$first_recall_date, NA))
df$recalled_any <- as.integer(df$recalled_any)
df$is_implant <- as.integer(df$is_implant)
df$has_predicate_link <- as.integer(df$has_predicate_link)
df$is_knee <- as.integer(df$joint == "Knee")
df$is_large_oem <- as.integer(df$is_large_oem)
df$hr_arch <- as.integer(df$is_high_risk_bearing_or_design)
df$log_n_pred <- log(pmax(1, as.numeric(df$n_direct_predicates)))

d_prim <- subset(df, is_implant == 1 & pathway == "510(k)" & !is.na(t0) & t0 >= as.Date("2003-01-01") & t0 <= censor_date)
d_prim$stop_dt <- as.Date(ifelse(d_prim$recalled_any == 1 & !is.na(d_prim$t_ev), d_prim$t_ev, censor_date), origin = "1970-01-01")
d_prim$dur_yr <- pmax(as.numeric(d_prim$stop_dt - d_prim$t0) / 365.25, 1 / 365.25)
d_linked <- subset(d_prim, has_predicate_link == 1)
stopifnot(nrow(d_prim) == 1605, nrow(d_linked) == 1446)

extract_term <- function(fit, term_name) {
  s <- summary(fit)
  co <- s$coefficients
  ci <- s$conf.int
  pcol <- if ("Pr(>|z|)" %in% colnames(co)) "Pr(>|z|)" else ncol(co)
  list(
    n = as.integer(fit$n),
    nevent = as.integer(fit$nevent),
    hr = round(unname(ci[term_name, "exp(coef)"]), 3),
    ci_low = round(unname(ci[term_name, "lower .95"]), 3),
    ci_high = round(unname(ci[term_name, "upper .95"]), 3),
    p = round(unname(co[term_name, pcol]), 4)
  )
}

build_ag_date <- function(dat, exp_col, force_always_exposed_col = NULL) {
  out <- list(); k <- 1L
  for (i in seq_len(nrow(dat))) {
    t0 <- dat$t0[i]
    tstop <- dat$stop_dt[i]
    ev <- dat$recalled_any[i]
    dur <- dat$dur_yr[i]
    if (!is.null(force_always_exposed_col) && dat[[force_always_exposed_col]][i] == 1L) {
      r <- dat[i, , drop = FALSE]; r$start <- 0; r$stop <- dur; r$event <- ev; r$tainted <- 1L
      out[[k]] <- r; k <- k + 1L; next
    }
    ed_str <- dat[[exp_col]][i]
    ed <- if (!is.na(ed_str) && nzchar(ed_str)) as.Date(ed_str) else as.Date(NA)
    if (is.na(ed) || ed >= tstop) {
      r <- dat[i, , drop = FALSE]; r$start <- 0; r$stop <- dur; r$event <- ev; r$tainted <- 0L
      out[[k]] <- r; k <- k + 1L
    } else if (ed <= t0) {
      r <- dat[i, , drop = FALSE]; r$start <- 0; r$stop <- dur; r$event <- ev; r$tainted <- 1L
      out[[k]] <- r; k <- k + 1L
    } else {
      t_sw <- as.numeric(ed - t0) / 365.25
      if (t_sw <= 1 / 365.25) {
        r <- dat[i, , drop = FALSE]; r$start <- 0; r$stop <- dur; r$event <- ev; r$tainted <- 1L
        out[[k]] <- r; k <- k + 1L
      } else if (t_sw >= dur - 1e-6) {
        r <- dat[i, , drop = FALSE]; r$start <- 0; r$stop <- dur; r$event <- ev; r$tainted <- 0L
        out[[k]] <- r; k <- k + 1L
      } else {
        r1 <- dat[i, , drop = FALSE]; r1$start <- 0; r1$stop <- t_sw; r1$event <- 0L; r1$tainted <- 0L
        r2 <- dat[i, , drop = FALSE]; r2$start <- t_sw; r2$stop <- dur; r2$event <- ev; r2$tainted <- 1L
        out[[k]] <- r1; out[[k + 1L]] <- r2; k <- k + 2L
      }
    }
  }
  do.call(rbind, out)
}

# 1. Decompose clustering vs log_n_pred on exact same AG dataset (stage2_survival_models.R parity)
ag_init <- build_ag_date(d_linked, "earliest_distinct_dir_recall_date")
m_ag_unclust_with_pred <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = ag_init)

# 2. Delete-1-applicant jackknife 95% CIs for 10-yr Hip, Knee, and Knee-minus-Hip difference (N=1,605, 162 clusters)
km_h <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = subset(d_prim, joint == "Hip"))
km_k <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = subset(d_prim, joint == "Knee"))
p10_h <- 1 - summary(km_h, times = 10)$surv
p10_k <- 1 - summary(km_k, times = 10)$surv
diff_full <- p10_k - p10_h

cl_ids <- unique(d_prim$applicant_cluster)
M <- length(cl_ids)
jk_h <- numeric(M); jk_k <- numeric(M); jk_d <- numeric(M)
for (j in seq_len(M)) {
  sub_j <- d_prim[d_prim$applicant_cluster != cl_ids[j], , drop = FALSE]
  kh <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = subset(sub_j, joint == "Hip"))
  kk <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = subset(sub_j, joint == "Knee"))
  jk_h[j] <- 1 - summary(kh, times = 10)$surv
  jk_k[j] <- 1 - summary(kk, times = 10)$surv
  jk_d[j] <- jk_k[j] - jk_h[j]
}
se_h <- sqrt(((M - 1) / M) * sum((jk_h - mean(jk_h))^2))
se_k <- sqrt(((M - 1) / M) * sum((jk_k - mean(jk_k))^2))
se_d <- sqrt(((M - 1) / M) * sum((jk_d - mean(jk_d))^2))
p_d <- 2 * pnorm(-abs(diff_full / se_d))

m_kh_clust <- coxph(Surv(dur_yr, recalled_any) ~ is_knee, data = d_prim, cluster = applicant_cluster)

# 3. Strict FDA public posting-date deterministic missing-exposure scenarios (N=1,605; log_n_pred omitted)
d_pb0 <- d_prim; d_pb0$p_exp <- ifelse(d_pb0$has_predicate_link == 1, as.integer(d_pb0$baseline_tainted_dir_posted_strict), 0L)
m_unlinked_post_base_0 <- coxph(Surv(dur_yr, recalled_any) ~ p_exp + is_knee + is_large_oem + hr_arch + strata(era), data = d_pb0, cluster = applicant_cluster)

d_pb1 <- d_prim; d_pb1$p_exp <- ifelse(d_pb1$has_predicate_link == 1, as.integer(d_pb1$baseline_tainted_dir_posted_strict), 1L)
m_unlinked_post_base_1 <- coxph(Surv(dur_yr, recalled_any) ~ p_exp + is_knee + is_large_oem + hr_arch + strata(era), data = d_pb1, cluster = applicant_cluster)

d_pag0 <- d_prim; d_pag0$ed_s <- ifelse(d_pag0$has_predicate_link == 1, d_pag0$earliest_distinct_dir_posted_strict, "")
ag_pu0 <- build_ag_date(d_pag0, "ed_s")
m_unlinked_post_ag_0 <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + strata(era), data = ag_pu0, cluster = applicant_cluster)

d_pag1 <- d_prim; d_pag1$force_exp <- ifelse(d_pag1$has_predicate_link == 0, 1L, 0L)
ag_pu1 <- build_ag_date(d_pag1, "earliest_distinct_dir_posted_strict", force_always_exposed_col = "force_exp")
m_unlinked_post_ag_1 <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + strata(era), data = ag_pu1, cluster = applicant_cluster)

out <- list(
  schema_version = "4.0.0",
  ag_unclustered_with_log_n_pred = extract_term(m_ag_unclust_with_pred, "tainted"),
  cluster_aware_10yr_joint_jackknife = list(
    n_clusters = M,
    hip_10yr_pct = round(p10_h * 100, 2),
    hip_ci_low_pct = round((p10_h - 1.96 * se_h) * 100, 2),
    hip_ci_high_pct = round((p10_h + 1.96 * se_h) * 100, 2),
    knee_10yr_pct = round(p10_k * 100, 2),
    knee_ci_low_pct = round((p10_k - 1.96 * se_k) * 100, 2),
    knee_ci_high_pct = round((p10_k + 1.96 * se_k) * 100, 2),
    knee_minus_hip_pp = round(diff_full * 100, 2),
    diff_se_pp = round(se_d * 100, 2),
    diff_ci_low_pp = round((diff_full - 1.96 * se_d) * 100, 2),
    diff_ci_high_pp = round((diff_full + 1.96 * se_d) * 100, 2),
    diff_p = round(p_d, 4),
    clustered_unadjusted_cox_knee_vs_hip = extract_term(m_kh_clust, "is_knee")
  ),
  unlinked_159_posted_strict_baseline_all_unexposed = extract_term(m_unlinked_post_base_0, "p_exp"),
  unlinked_159_posted_strict_baseline_all_exposed = extract_term(m_unlinked_post_base_1, "p_exp"),
  unlinked_159_posted_strict_ag_all_unexposed = extract_term(m_unlinked_post_ag_0, "tainted"),
  unlinked_159_posted_strict_ag_all_exposed = extract_term(m_unlinked_post_ag_1, "tainted")
)

write_json(out, file.path(res_dir, "stage2c_v40_astra_verification.json"), auto_unbox = TRUE, pretty = TRUE)
cat(toJSON(out, auto_unbox = TRUE, pretty = TRUE), "\n")
