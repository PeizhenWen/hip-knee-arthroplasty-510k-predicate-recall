#!/usr/bin/env Rscript
# Stage 2: Strict Survival, Andersen-Gill Time-Varying Cox, Shared Frailty,
# Fine-Gray Competing Risks, Left-Truncation Immortal-Time Bias Audit, and
# Proportional Hazards Diagnostics for Article 25 (O04).

suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = FALSE)
script_path <- gsub("~\\+~", " ", sub("--file=", "", args[grep("--file=", args)]))
article_dir <- dirname(dirname(dirname(normalizePath(script_path))))
res_dir <- file.path(article_dir, "_WORK", "03_results")
ver_dir <- file.path(article_dir, "_WORK", "06_verification")
dir.create(ver_dir, recursive = TRUE, showWarnings = FALSE)

# Write R session info lock for reproducibility
sink(file.path(ver_dir, "r_session_info.txt"))
print(sessionInfo())
sink()

df <- read.csv(file.path(res_dir, "arthroplasty_devices_analytic.csv"), stringsAsFactors = FALSE)
censor_date <- as.Date("2026-10-28")
trunc_date  <- as.Date("2003-01-01")

df$t0    <- as.Date(df$decision_date)
df$t_rec <- as.Date(ifelse(df$first_recall_date == "", NA, df$first_recall_date))
df$t_hr  <- as.Date(ifelse(df$first_high_risk_recall_date == "", NA, df$first_high_risk_recall_date))
df$t_adm <- as.Date(ifelse(df$first_admin_recall_date == "", NA, df$first_admin_recall_date))
df$t_c12 <- as.Date(ifelse(df$first_class12_date == "", NA, df$first_class12_date))

# Follow-up ends at the first recall or the administrative censor date.
# A half-day is used only for a same-day event so that it remains inside the risk set.
# Clearances dated after the censor date are excluded; they are not given a fictional day of follow-up.
df$t_end <- as.Date(ifelse(is.na(df$t_rec), censor_date, pmin(df$t_rec, censor_date)), origin = "1970-01-01")
raw_days <- as.numeric(df$t_end - df$t0)
df$dur_yr <- ifelse(is.na(raw_days) | raw_days <= 0, 0.5, raw_days) / 365.25
df$is_knee <- as.integer(df$joint == "Knee")
df$is_pma  <- as.integer(df$pathway == "PMA")
df$is_implant <- as.integer(df$is_implant)
df$hr_arch <- as.integer(df$is_high_risk_bearing_or_design)
df$log_n_pred <- log(pmax(as.numeric(df$n_direct_predicates), 1))
df$applicant_cluster <- ifelse(is.na(df$applicant_cluster) | df$applicant_cluster == "", "UNKNOWN APPLICANT", df$applicant_cluster)
df$event_cluster <- ifelse(df$recalled_any == 1 & nzchar(df$first_recall_event_id),
                           paste0("E", df$first_recall_event_id),
                           paste0("D", df$device_id))
df$first_is_clinical <- as.integer(df$recalled_any == 1 & df$first_recall_risk_tier == "High_Clinical_Risk")
df$first_is_admin <- as.integer(df$recalled_any == 1 & df$first_recall_risk_tier != "" & df$first_recall_risk_tier != "High_Clinical_Risk")

# Helper to extract Cox summary cleanly
extract_cox <- function(fit, robust = FALSE) {
  sm <- summary(fit)
  cf <- sm$coefficients
  ci <- sm$conf.int
  pcol <- ifelse("Pr(>|z|)" %in% colnames(cf), "Pr(>|z|)", ncol(cf))
  out <- list()
  for (rn in rownames(cf)) {
    out[[rn]] <- list(
      hr = round(unname(ci[rn, "exp(coef)"]), 3),
      ci_low = round(unname(ci[rn, "lower .95"]), 3),
      ci_high = round(unname(ci[rn, "upper .95"]), 3),
      p = signif(unname(cf[rn, pcol]), 4)
    )
  }
  list(
    n = fit$n,
    nevent = fit$nevent,
    concordance = round(unname(sm$concordance[1]), 4),
    concordance_se = round(unname(sm$concordance[2]), 4),
    terms = out
  )
}

# Helper to compute KM cumulative incidence (1 - S(t)) at 3, 5, 10, 15 yr
km_at_times <- function(sf, times = c(3, 5, 10, 15)) {
  sm <- summary(sf, times = times, extend = TRUE)
  res <- list()
  for (i in seq_along(times)) {
    tval <- as.character(times[i])
    res[[paste0("yr_", tval)]] <- list(
      cum_inc_pct = round(100 * (1 - sm$surv[i]), 2),
      ci_low_pct  = round(100 * (1 - sm$upper[i]), 2),
      ci_high_pct = round(100 * (1 - sm$lower[i]), 2),
      n_risk      = sm$n.risk[i]
    )
  }
  res
}

# Helper to build Andersen-Gill counting process dataframe for time-varying ancestor recall
ag_piece <- function(r, start, stop, event, tainted) {
  data.frame(
    id = r$device_id, era = r$era, mfr_group = r$mfr_group,
    applicant_cluster = r$applicant_cluster, product_code = r$product_code,
    event_cluster = r$event_cluster,
    start = start, stop = stop, event = event, tainted = tainted,
    is_knee = r$is_knee, is_large_oem = r$is_large_oem,
    hr_arch = r$hr_arch, depth = r$lineage_depth, log_n_pred = r$log_n_pred,
    stringsAsFactors = FALSE
  )
}

build_ag <- function(sub, date_col, outcome_col = "recalled_any", outcome_date_col = "first_recall_date", lag_days = 0) {
  rows <- vector("list", nrow(sub) * 2)
  k <- 0
  for (i in seq_len(nrow(sub))) {
    r <- sub[i, ]
    t0 <- r$t0
    out_raw <- r[[outcome_date_col]]
    out_dt <- if (!is.na(out_raw) && nzchar(out_raw)) as.Date(out_raw) else as.Date(NA)
    tend <- if (is.na(out_dt)) censor_date else min(out_dt, censor_date)
    raw <- as.numeric(tend - t0)
    dur <- ifelse(is.na(raw) | raw <= 0, 0.5, raw) / 365.25
    ev <- as.integer(r[[outcome_col]])
    if (!is.na(out_dt) && out_dt > censor_date) ev <- 0L
    raw_rd <- r[[date_col]]
    rd <- if (!is.na(raw_rd) && nzchar(raw_rd)) as.Date(raw_rd) + lag_days else as.Date(NA)

    if (is.na(rd) || rd >= tend) {
      k <- k + 1
      rows[[k]] <- ag_piece(r, 0, dur, ev, 0L)
    } else if (rd <= t0) {
      k <- k + 1
      rows[[k]] <- ag_piece(r, 0, dur, ev, 1L)
    } else {
      t_split <- as.numeric(rd - t0) / 365.25
      if (t_split > 0.002 && t_split < dur - 0.002) {
        k <- k + 1
        rows[[k]] <- ag_piece(r, 0, t_split, 0L, 0L)
        k <- k + 1
        rows[[k]] <- ag_piece(r, t_split, dur, ev, 1L)
      } else {
        k <- k + 1
        rows[[k]] <- ag_piece(r, 0, dur, ev, ifelse(t_split <= 0.002, 1L, 0L))
      }
    }
  }
  do.call(rbind, rows[seq_len(k)])
}

# Primary formula: era-stratified, adjusted for joint, Big-4 scale, corrected design class,
# and log direct-predicate count (lineage complexity).
primary_formula <- Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era)
model_based_formula <- Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + strata(era)

results <- list()

# ==============================================================================
# 1. STRICT >=2003-01-01 TIME-ORIGIN vs NAIVE PRE-2003 IMMORTAL-TIME BIAS AUDIT
# ==============================================================================
# Implantable devices only. Instrument, cutting-guide, planner, trial, and broach
# clearances are counted in the flow diagram and excluded from hazard models.
# Clearances after the censor date are excluded rather than assigned one day of follow-up.
d_all_510k <- df[df$pathway == "510(k)" & df$is_implant == 1 & df$t0 <= censor_date, ]
d_ge2003_510k <- df[df$pathway == "510(k)" & df$is_implant == 1 & df$t0 >= trunc_date & df$t0 <= censor_date, ]
d_ge2003_all  <- df[df$is_implant == 1 & df$t0 >= trunc_date & df$t0 <= censor_date, ]
d_linked      <- d_ge2003_510k[d_ge2003_510k$has_predicate_link == 1, ]
n_window_510k <- sum(df$pathway == "510(k)" & df$t0 >= trunc_date & df$t0 <= censor_date)
n_nonimplant <- sum(df$pathway == "510(k)" & df$t0 >= trunc_date & df$t0 <= censor_date & df$is_implant == 0)
n_post_censor <- sum(df$pathway == "510(k)" & df$t0 > censor_date)

# (a) Primary Strict >=2003-01-01 510(k) KM
sf_primary_510k <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_ge2003_510k)
sf_primary_joint <- survfit(Surv(dur_yr, recalled_any) ~ joint, data = d_ge2003_510k)
lr_joint <- survdiff(Surv(dur_yr, recalled_any) ~ joint, data = d_ge2003_510k)
p_lr_joint <- signif(1 - pchisq(lr_joint$chisq, df = 1), 4)

sf_hip  <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_ge2003_510k[d_ge2003_510k$joint == "Hip", ])
sf_knee <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_ge2003_510k[d_ge2003_510k$joint == "Knee", ])

# (b) Naive All-Time (1976-2026) WITHOUT left-truncation protection (IMPROPER / IMMORTAL-TIME BIASED!)
sf_naive_all <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_all_510k)

# (c) Proper Left-Truncated / Delayed-Entry All-Time (1976-2026) entering risk set at max(0, 2003-01-01 - T0)!
d_lt <- d_all_510k
d_lt$entry_yr <- pmax(0, as.numeric(trunc_date - d_lt$t0)) / 365.25
# Devices recalled before 2003-01-01 or with dur <= entry are excluded from post-2003 risk set
d_lt <- d_lt[d_lt$dur_yr > d_lt$entry_yr + 0.001, ]
sf_lt_all <- survfit(Surv(entry_yr, dur_yr, recalled_any) ~ 1, data = d_lt)

# (d) PMA vs 510(k) in the contemporary and delayed-entry cohorts
sf_pma_ge2003 <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_ge2003_all[d_ge2003_all$pathway == "PMA", ])
d_lt_both <- df[df$is_implant == 1 & df$t0 <= censor_date, ]
d_lt_both$entry_yr <- pmax(0, as.numeric(trunc_date - d_lt_both$t0)) / 365.25
d_lt_both <- d_lt_both[d_lt_both$dur_yr > d_lt_both$entry_yr + 0.001, ]
cox_lt_pma <- coxph(Surv(entry_yr, dur_yr, recalled_any) ~ is_pma + is_knee + is_large_oem + hr_arch + strata(era), data = d_lt_both)

results$left_truncation_audit <- list(
  window_510k_on_or_before_censor_n = n_window_510k,
  nonimplant_excluded_n = n_nonimplant,
  post_censor_clearance_excluded_n = n_post_censor,
  primary_ge2003_510k_n = nrow(d_ge2003_510k),
  primary_ge2003_510k_events = sum(d_ge2003_510k$recalled_any),
  primary_ge2003_km = km_at_times(sf_primary_510k),
  primary_hip_n = sum(d_ge2003_510k$joint == "Hip"),
  primary_hip_events = sum(d_ge2003_510k$recalled_any[d_ge2003_510k$joint == "Hip"]),
  primary_hip_km = km_at_times(sf_hip),
  primary_knee_n = sum(d_ge2003_510k$joint == "Knee"),
  primary_knee_events = sum(d_ge2003_510k$recalled_any[d_ge2003_510k$joint == "Knee"]),
  primary_knee_km = km_at_times(sf_knee),
  hip_vs_knee_logrank_p = p_lr_joint,
  naive_alltime_n = nrow(d_all_510k),
  naive_alltime_events = sum(d_all_510k$recalled_any),
  naive_alltime_km_immortal_biased = km_at_times(sf_naive_all),
  delayed_entry_alltime_n = nrow(d_lt),
  delayed_entry_alltime_events = sum(d_lt$recalled_any),
  delayed_entry_alltime_km = km_at_times(sf_lt_all),
  pma_ge2003_n = sum(d_ge2003_all$pathway == "PMA"),
  pma_ge2003_events = sum(d_ge2003_all$recalled_any[d_ge2003_all$pathway == "PMA"]),
  pma_ge2003_km = km_at_times(sf_pma_ge2003, times = c(3, 5, 10)),
  delayed_entry_pma_vs_510k_cox = extract_cox(cox_lt_pma)
)

# ==============================================================================
# 2. PRIMARY ANDERSEN-GILL TIME-VARYING PREDICATE-CHAIN CASCADE MODELS (N=1,446 linked clearances)
# ==============================================================================
ag_dir_0   <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "recalled_any", "first_recall_date", lag_days = 0)
ag_dir_30  <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "recalled_any", "first_recall_date", lag_days = 30)
ag_dir_180 <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "recalled_any", "first_recall_date", lag_days = 180)
ag_dir_hr  <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "recalled_high_risk", "first_high_risk_recall_date", lag_days = 0)
ag_anc_0   <- build_ag(d_linked, "earliest_distinct_anc_recall_date", "recalled_any", "first_recall_date", lag_days = 0)
ag_konly   <- build_ag(d_linked, "earliest_distinct_konly_anc_recall_date", "recalled_any", "first_recall_date", lag_days = 0)

# Cause-specific outcomes: an administrative first recall censors the clinical-first analysis.
ag_cs_clin <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "first_is_clinical", "first_recall_date", lag_days = 0)
ag_cs_admin <- build_ag(d_linked, "earliest_distinct_dir_recall_date", "first_is_admin", "first_recall_date", lag_days = 0)

base_rhs <- "baseline_tainted_direct + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era)"

# Pre-specified primary: applicant-cluster robust variance and lineage complexity.
m_dir_unadj <- coxph(Surv(start, stop, event) ~ tainted + strata(era), data = ag_dir_0)
m_dir_model_based <- coxph(model_based_formula, data = ag_dir_0)
m_dir_applicant_only <- coxph(model_based_formula, data = ag_dir_0, cluster = applicant_cluster)
m_dir_primary <- coxph(primary_formula, data = ag_dir_0, cluster = applicant_cluster)
m_dir_event <- coxph(primary_formula, data = ag_dir_0, cluster = event_cluster)
m_dir_robust <- coxph(model_based_formula, data = ag_dir_0, cluster = mfr_group)
m_dir_within <- coxph(
  Surv(start, stop, event) ~ tainted + is_knee + hr_arch + log_n_pred + factor(era) + strata(applicant_cluster),
  data = ag_dir_0
)
m_dir_product <- coxph(
  Surv(start, stop, event) ~ tainted + is_large_oem + hr_arch + log_n_pred + strata(product_code),
  data = ag_dir_0, cluster = applicant_cluster
)
m_dir_frailty <- coxph(
  Surv(start, stop, event) ~ tainted + is_knee + hr_arch + log_n_pred + strata(era) + frailty(mfr_group),
  data = ag_dir_0
)

m_dir_lag30 <- coxph(primary_formula, data = ag_dir_30, cluster = applicant_cluster)
m_dir_lag180 <- coxph(primary_formula, data = ag_dir_180, cluster = applicant_cluster)
m_dir_hr_out <- coxph(primary_formula, data = ag_cs_clin, cluster = applicant_cluster)
m_dir_admin_out <- coxph(primary_formula, data = ag_cs_admin, cluster = applicant_cluster)
m_dir_ever_hr <- coxph(primary_formula, data = ag_dir_hr, cluster = applicant_cluster)
m_anc_primary <- coxph(primary_formula, data = ag_anc_0, cluster = applicant_cluster)

# Proportional hazards on the same mean model, without the cluster term (point estimates match).
m_zph_fit <- coxph(primary_formula, data = ag_dir_0)
zph_primary <- cox.zph(m_zph_fit)
zph_tbl <- as.data.frame(zph_primary$table)
zph_out <- lapply(rownames(zph_tbl), function(rn) {
  list(term = rn, chisq = round(zph_tbl[rn, "chisq"], 3), p = signif(zph_tbl[rn, "p"], 4))
})

m_dir_hip <- coxph(
  Surv(start, stop, event) ~ tainted + is_large_oem + hr_arch + log_n_pred + strata(era),
  data = ag_dir_0[ag_dir_0$is_knee == 0, ], cluster = applicant_cluster
)
m_dir_knee <- coxph(
  Surv(start, stop, event) ~ tainted + is_large_oem + hr_arch + log_n_pred + strata(era),
  data = ag_dir_0[ag_dir_0$is_knee == 1, ], cluster = applicant_cluster
)
m_dir_int <- coxph(
  Surv(start, stop, event) ~ tainted * is_knee + is_large_oem + hr_arch + log_n_pred + strata(era),
  data = ag_dir_0, cluster = applicant_cluster
)

sf_sm <- survfit(Surv(start, stop, event) ~ tainted, data = ag_dir_0)
sm_clean <- survfit(Surv(start, stop, event) ~ 1, data = ag_dir_0[ag_dir_0$tainted == 0, ])
sm_tainted <- survfit(Surv(start, stop, event) ~ 1, data = ag_dir_0[ag_dir_0$tainted == 1, ])

m_base_2003 <- coxph(
  as.formula(paste("Surv(dur_yr, recalled_any) ~", base_rhs)),
  data = d_linked, cluster = applicant_cluster
)
d_2012 <- d_linked[d_linked$t0 >= as.Date("2012-01-01"), ]
m_base_2012 <- coxph(
  as.formula(paste("Surv(dur_yr, recalled_any) ~", base_rhs)),
  data = d_2012, cluster = applicant_cluster
)
d_2015 <- d_linked[d_linked$t0 >= as.Date("2015-01-01"), ]
m_base_2015 <- coxph(
  as.formula(paste("Surv(dur_yr, recalled_any) ~", base_rhs)),
  data = d_2015, cluster = applicant_cluster
)

d_2013 <- d_linked[d_linked$t0 >= as.Date("2013-01-01"), ]
d_2013$t_c12_end <- as.Date(ifelse(is.na(d_2013$t_c12), censor_date, pmin(d_2013$t_c12, censor_date)), origin = "1970-01-01")
raw_c12 <- as.numeric(d_2013$t_c12_end - d_2013$t0)
d_2013$dur_c12 <- ifelse(is.na(raw_c12) | raw_c12 <= 0, 0.5, raw_c12) / 365.25
ag_dir_2013 <- build_ag(d_2013, "earliest_distinct_dir_recall_date", "recalled_class12_post2012", "first_class12_date", lag_days = 0)
m_dir_2013_c12 <- coxph(primary_formula, data = ag_dir_2013, cluster = applicant_cluster)
m_base_2013_c12 <- coxph(
  as.formula(paste("Surv(dur_c12, recalled_class12_post2012) ~", base_rhs)),
  data = d_2013, cluster = applicant_cluster
)

# Predicate Creep Depth & Lineage Age & Cross-Code Jump
d_linked$depth_grp <- factor(
  ifelse(d_linked$lineage_depth <= 1, "Gen_1",
  ifelse(d_linked$lineage_depth <= 3, "Gen_2_3",
  ifelse(d_linked$lineage_depth <= 6, "Gen_4_6", "Gen_7plus"))),
  levels = c("Gen_1", "Gen_2_3", "Gen_4_6", "Gen_7plus")
)
d_linked$lineage_age_10yr <- d_linked$lineage_age_years / 10.0
m_depth <- coxph(Surv(dur_yr, recalled_any) ~ depth_grp + is_knee + is_large_oem + hr_arch + strata(era), data = d_linked)
m_age   <- coxph(Surv(dur_yr, recalled_any) ~ lineage_age_10yr + cross_code_jump + is_knee + is_large_oem + hr_arch + strata(era), data = d_linked[!is.na(d_linked$lineage_age_10yr), ])

# Compare recall hazards for 159 unlinked and 1,446 linked implantable clearances.
d_ge2003_510k$unlinked <- 1L - d_ge2003_510k$has_predicate_link
m_missing_audit <- coxph(Surv(dur_yr, recalled_any) ~ unlinked + is_knee + is_large_oem + hr_arch + strata(era), data = d_ge2003_510k)

# E-value for primary aHR (VanderWeele & Ding 2017 approximation for HR -> RR via rare/common conversion sqrt(HR))
e_val_hr <- function(hr) {
  if (hr < 1) hr <- 1 / hr
  rr_approx <- (1 - 0.5^sqrt(hr)) / (1 - 0.5^(1 / sqrt(hr)))
  round(rr_approx + sqrt(rr_approx * (rr_approx - 1)), 2)
}
primary_hr_pt <- unname(summary(m_dir_primary)$conf.int["tainted", "exp(coef)"])
primary_hr_lo <- unname(summary(m_dir_primary)$conf.int["tainted", "lower .95"])

extract_tainted_only <- function(fit) {
  sm <- summary(fit)
  ci <- sm$conf.int
  cf <- sm$coefficients
  pcol <- ifelse("Pr(>|z|)" %in% colnames(cf), "Pr(>|z|)", ncol(cf))
  list(
    n = unname(fit$n),
    nevent = unname(fit$nevent),
    terms = list(
      tainted = list(
        hr = round(unname(ci["tainted", "exp(coef)"]), 3),
        ci_low = round(unname(ci["tainted", "lower .95"]), 3),
        ci_high = round(unname(ci["tainted", "upper .95"]), 3),
        p = signif(unname(cf["tainted", pcol]), 4)
      )
    )
  )
}

results$risk_set_audit <- list(
  window_510k_on_or_before_censor_n = n_window_510k,
  nonimplant_excluded_n = n_nonimplant,
  post_censor_clearance_excluded_n = n_post_censor,
  implant_primary_n = nrow(d_ge2003_510k),
  implant_linked_n = nrow(d_linked),
  linkage_pct = round(100 * nrow(d_linked) / nrow(d_ge2003_510k), 1),
  baseline_direct_exposed_n = sum(d_linked$baseline_tainted_direct == 1),
  simon_makuch_interval_rows_exposed = sum(ag_dir_0$tainted == 1),
  simon_makuch_devices_exposed_at_time0 = sum(ag_dir_0$start == 0 & ag_dir_0$tainted == 1),
  linked_recall_devices = sum(d_linked$recalled_any == 1),
  linked_distinct_recall_events = length(unique(d_linked$first_recall_event_id[d_linked$recalled_any == 1 & nzchar(d_linked$first_recall_event_id)])),
  n_applicant_clusters = length(unique(d_linked$applicant_cluster)),
  n_coarse_mfr_groups = length(unique(d_linked$mfr_group)),
  clinical_first_n = sum(d_linked$first_is_clinical == 1),
  admin_first_n = sum(d_linked$first_is_admin == 1),
  ever_high_risk_after_admin_first_n = sum(d_linked$recalled_high_risk == 1 & d_linked$first_is_admin == 1)
)

results$predicate_cascade_models <- list(
  ag_dir_unadjusted = extract_cox(m_dir_unadj),
  ag_dir_model_based = extract_cox(m_dir_model_based),
  ag_dir_applicant_cluster_no_lineage = extract_cox(m_dir_applicant_only),
  ag_dir_primary = extract_cox(m_dir_primary),
  ag_dir_shared_recall_event_cluster = extract_cox(m_dir_event),
  ag_dir_within_applicant = extract_cox(m_dir_within),
  ag_dir_product_code_strata = extract_cox(m_dir_product),
  ag_dir_mfr_cluster_robust = extract_cox(m_dir_robust),
  ag_dir_coarse_frailty = extract_tainted_only(m_dir_frailty),
  ag_dir_lag30 = extract_cox(m_dir_lag30),
  ag_dir_lag180 = extract_cox(m_dir_lag180),
  ag_dir_high_risk_outcome = extract_cox(m_dir_hr_out),
  ag_dir_admin_first_outcome = extract_cox(m_dir_admin_out),
  ag_dir_ever_high_risk_ignoring_competing = extract_cox(m_dir_ever_hr),
  ag_any_ancestor_saturated = extract_cox(m_anc_primary),
  ag_dir_hip_only = extract_cox(m_dir_hip),
  ag_dir_knee_only = extract_cox(m_dir_knee),
  ag_dir_joint_interaction_p = signif(summary(m_dir_int)$coefficients["tainted:is_knee", "Pr(>|z|)"], 4),
  ag_dir_2013_class12_verified = extract_cox(m_dir_2013_c12),
  baseline_dir_2003 = extract_cox(m_base_2003),
  baseline_dir_2012_mature = extract_cox(m_base_2012),
  baseline_dir_2015_modern = extract_cox(m_base_2015),
  baseline_dir_2013_class12_verified = extract_cox(m_base_2013_c12),
  depth_model = extract_cox(m_depth),
  lineage_age_and_crosscode_model = extract_cox(m_age),
  unlinked_missingness_audit = extract_cox(m_missing_audit),
  zph_primary = zph_out,
  simon_makuch_direct_clean = km_at_times(sm_clean, times = c(3, 5, 10, 15)),
  simon_makuch_direct_tainted = km_at_times(sm_tainted, times = c(3, 5, 10, 15)),
  e_value_point = e_val_hr(primary_hr_pt),
  e_value_ci_low = ifelse(primary_hr_lo > 1, e_val_hr(primary_hr_lo), 1.00),
  primary_specification = "Applicant-cluster robust Andersen-Gill Cox, adjusted for joint, Big-4 manufacturer, corrected design class, and log direct-predicate count, stratified by clearance era"
)

# ==============================================================================
# 3. FULL ARTHROPLASTY ARCHITECTURE & 510(k) vs PMA MODEL (N=1,623, >=2003)
# ==============================================================================
pref_families <- c(
  "Cemented Standard Hip",
  "Uncemented / Porous Hip",
  "Ceramic Bearing Hip",
  "Hemiarthroplasty / Bipolar Hip",
  "Metal-on-Metal / Metal Acetabular",
  "Modular-Neck / Dual-Taper Hip",
  "Dual-Mobility Hip",
  "Cemented Standard Knee",
  "Uncemented / Porous Knee",
  "Antioxidant / Additive Polyethylene",
  "Constrained / Revision Arthroplasty"
)
obs_families <- unique(as.character(d_ge2003_all$design_family))
fam_levels <- c(intersect(pref_families, obs_families), sort(setdiff(obs_families, pref_families)))
d_ge2003_all$design_ref <- factor(d_ge2003_all$design_family, levels = fam_levels)
m_arch_full <- coxph(
  Surv(dur_yr, recalled_any) ~ design_ref + is_pma + is_large_oem + strata(era),
  data = d_ge2003_all, cluster = applicant_cluster
)
m_arch_indicators <- coxph(
  Surv(dur_yr, recalled_any) ~ is_pma + is_knee + is_large_oem + is_mom + is_dual_mob + is_constrained_rev + is_antiox_pe + is_mod_neck + strata(era),
  data = d_ge2003_all, cluster = applicant_cluster
)
d_ge2003_all$t_hr_end <- as.Date(ifelse(is.na(d_ge2003_all$t_hr), censor_date, pmin(d_ge2003_all$t_hr, censor_date)), origin = "1970-01-01")
raw_hr <- as.numeric(d_ge2003_all$t_hr_end - d_ge2003_all$t0)
d_ge2003_all$dur_hr_yr <- ifelse(is.na(raw_hr) | raw_hr <= 0, 0.5, raw_hr) / 365.25
m_arch_hr_only <- coxph(
  Surv(dur_hr_yr, recalled_high_risk) ~
    is_pma + is_knee + is_large_oem + is_mom + is_dual_mob + is_constrained_rev + is_antiox_pe + is_mod_neck + strata(era),
  data = d_ge2003_all, cluster = applicant_cluster
)

# KM per design family at 5 & 10 yr
fam_km <- list()
for (fam in levels(d_ge2003_all$design_ref)) {
  sub_f <- d_ge2003_all[d_ge2003_all$design_family == fam, ]
  if (nrow(sub_f) >= 10) {
    sf_f <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = sub_f)
    fam_km[[fam]] <- list(
      n = nrow(sub_f),
      events_any = sum(sub_f$recalled_any),
      events_high_risk = sum(sub_f$recalled_high_risk),
      km = km_at_times(sf_f, times = c(3, 5, 10))
    )
  }
}

results$architecture_and_pathway <- list(
  n_total_ge2003 = nrow(d_ge2003_all),
  n_events_any = sum(d_ge2003_all$recalled_any),
  n_events_high_risk = sum(d_ge2003_all$recalled_high_risk),
  cox_design_families = extract_cox(m_arch_full),
  cox_indicators_any = extract_cox(m_arch_indicators),
  cox_indicators_high_risk = extract_cox(m_arch_hr_only),
  design_family_km = fam_km
)

# ==============================================================================
# 4. FINE-GRAY COMPETING RISKS (HIGH-CLINICAL-RISK vs ADMINISTRATIVE/LABELING RECALL)
# ==============================================================================
# Build competing-risk status for first recall in >=2003 cohort (N=1,623):
#   0 = Censored (no recall by 2026-10-28)
#   1 = High-Clinical-Risk recall (first recall is High_Clinical_Risk)
#   2 = Administrative / Labeling recall (first recall is Administrative_Labeling)
d_cr <- d_ge2003_all
d_cr$cr_status <- ifelse(
  d_cr$recalled_any == 0, 0L,
  ifelse(d_cr$first_recall_risk_tier == "High_Clinical_Risk", 1L, 2L)
)
# Aalen-Johansen Cumulative Incidence Functions (overall and by joint & high-risk architecture)
ci_all <- cuminc(ftime = d_cr$dur_yr, fstatus = d_cr$cr_status, cencode = 0)
ci_joint <- cuminc(ftime = d_cr$dur_yr, fstatus = d_cr$cr_status, group = d_cr$joint, cencode = 0)
ci_arch <- cuminc(ftime = d_cr$dur_yr, fstatus = d_cr$cr_status, group = d_cr$hr_arch, cencode = 0)

extract_cif <- function(ci_obj, group_key, times = c(3, 5, 10, 15)) {
  tp <- timepoints(ci_obj, times)
  est <- tp$est[group_key, ]
  var <- tp$var[group_key, ]
  res <- list()
  for (i in seq_along(times)) {
    p_hat <- unname(est[i])
    se <- sqrt(unname(var[i]))
    res[[paste0("yr_", times[i])]] <- list(
      cif_pct = round(100 * p_hat, 2),
      ci_low_pct = round(100 * max(0, p_hat - 1.96 * se), 2),
      ci_high_pct = round(100 * min(1, p_hat + 1.96 * se), 2)
    )
  }
  res
}

# Fine-Gray regression (cmprsk::crr) adjusted for era dummies, joint, large OEM, high-risk design, PMA
era_mat <- model.matrix(~ factor(era) - 1, data = d_cr)[, -1, drop = FALSE]
cov_mat <- cbind(
  is_pma = d_cr$is_pma,
  is_knee = d_cr$is_knee,
  is_large_oem = d_cr$is_large_oem,
  is_mom = d_cr$is_mom,
  is_dual_mob = d_cr$is_dual_mob,
  is_constrained_rev = d_cr$is_constrained_rev,
  is_antiox_pe = d_cr$is_antiox_pe,
  is_mod_neck = d_cr$is_mod_neck,
  era_mat
)
fg_high  <- crr(ftime = d_cr$dur_yr, fstatus = d_cr$cr_status, cov1 = cov_mat, failcode = 1, cencode = 0)
fg_admin <- crr(ftime = d_cr$dur_yr, fstatus = d_cr$cr_status, cov1 = cov_mat, failcode = 2, cencode = 0)

extract_crr <- function(fit) {
  sm <- summary(fit)
  cf <- sm$coef
  ci <- sm$conf.int
  out <- list()
  for (rn in rownames(cf)) {
    out[[rn]] <- list(
      shr = round(unname(ci[rn, "exp(coef)"]), 3),
      ci_low = round(unname(ci[rn, "2.5%"]), 3),
      ci_high = round(unname(ci[rn, "97.5%"]), 3),
      p = signif(unname(cf[rn, "p-value"]), 4)
    )
  }
  list(n = fit$n, terms = out)
}

# Also Fine-Gray on predicate-linked >=2012 mature cohort for baseline_tainted_direct!
d_cr12 <- d_2012
d_cr12$cr_status <- ifelse(
  d_cr12$recalled_any == 0, 0L,
  ifelse(d_cr12$first_recall_risk_tier == "High_Clinical_Risk", 1L, 2L)
)
era12 <- model.matrix(~ factor(era) - 1, data = d_cr12)[, -1, drop = FALSE]
cov12 <- cbind(
  baseline_tainted_direct = d_cr12$baseline_tainted_direct,
  is_knee = d_cr12$is_knee,
  is_large_oem = d_cr12$is_large_oem,
  hr_arch = d_cr12$hr_arch,
  era12
)
fg_dir12_high <- crr(ftime = d_cr12$dur_yr, fstatus = d_cr12$cr_status, cov1 = cov12, failcode = 1, cencode = 0)
fg_dir12_admin <- crr(ftime = d_cr12$dur_yr, fstatus = d_cr12$cr_status, cov1 = cov12, failcode = 2, cencode = 0)

results$competing_risks_fine_gray <- list(
  status_counts_ge2003 = list(
    censored = sum(d_cr$cr_status == 0),
    high_clinical_risk_first = sum(d_cr$cr_status == 1),
    admin_labeling_first = sum(d_cr$cr_status == 2)
  ),
  cif_overall_high_risk = extract_cif(ci_all, "1 1"),
  cif_overall_admin = extract_cif(ci_all, "1 2"),
  cif_hip_high_risk = extract_cif(ci_joint, "Hip 1"),
  cif_knee_high_risk = extract_cif(ci_joint, "Knee 1"),
  gray_test_joint_high_risk_p = signif(unname(ci_joint$Tests["1", "pv"]), 4),
  cif_std_arch_high_risk = extract_cif(ci_arch, "0 1"),
  cif_hr_arch_high_risk = extract_cif(ci_arch, "1 1"),
  gray_test_arch_high_risk_p = signif(unname(ci_arch$Tests["1", "pv"]), 4),
  fg_model_high_clinical_risk = extract_crr(fg_high),
  fg_model_admin_labeling = extract_crr(fg_admin),
  fg_mature2012_direct_tainted_high_risk = extract_crr(fg_dir12_high),
  fg_mature2012_direct_tainted_admin = extract_crr(fg_dir12_admin)
)

# Export plotting curve coordinates (KM & Simon-Makuch & Aalen-Johansen CIF) for Python publication figures!
save_sf_csv <- function(sf, fname, grp_label, n_at_zero) {
  d_out <- data.frame(
    time = c(0, sf$time),
    cum_inc = c(0, 1 - sf$surv),
    ci_low = c(0, 1 - sf$upper),
    ci_high = c(0, 1 - sf$lower),
    n_risk = c(n_at_zero, sf$n.risk),
    group = grp_label,
    stringsAsFactors = FALSE
  )
  write.csv(d_out, file.path(res_dir, fname), row.names = FALSE)
}
n_hip <- sum(d_ge2003_510k$joint == "Hip")
n_knee <- sum(d_ge2003_510k$joint == "Knee")
save_sf_csv(sf_primary_510k, "curve_km_primary_ge2003.csv",
            sprintf("Implantable 510(k), 2003 onward (N=%d)", nrow(d_ge2003_510k)), nrow(d_ge2003_510k))
save_sf_csv(sf_naive_all, "curve_km_naive_alltime.csv", "Naive all-time, no left truncation", nrow(d_all_510k))
save_sf_csv(sf_lt_all, "curve_km_delayed_entry.csv", "Delayed entry at 1 January 2003",
            sum(d_lt$entry_yr <= 0.001))
save_sf_csv(sm_clean, "curve_sm_direct_clean.csv", "Direct predicate not yet recalled",
            sum(ag_dir_0$start == 0 & ag_dir_0$tainted == 0))
save_sf_csv(sm_tainted, "curve_sm_direct_tainted.csv", "Direct predicate already recalled",
            sum(ag_dir_0$start == 0 & ag_dir_0$tainted == 1))
save_sf_csv(sf_hip, "curve_km_hip_ge2003.csv", sprintf("Hip (N=%d)", n_hip), n_hip)
save_sf_csv(sf_knee, "curve_km_knee_ge2003.csv", sprintf("Knee (N=%d)", n_knee), n_knee)

# Also save Aalen-Johansen CIF curves for High-Risk vs Admin
cif_df <- rbind(
  data.frame(time = ci_all[["1 1"]]$time, est = ci_all[["1 1"]]$est, var = ci_all[["1 1"]]$var, curve = "Overall High-Clinical-Risk"),
  data.frame(time = ci_all[["1 2"]]$time, est = ci_all[["1 2"]]$est, var = ci_all[["1 2"]]$var, curve = "Overall Administrative/Labeling"),
  data.frame(time = ci_arch[["1 1"]]$time, est = ci_arch[["1 1"]]$est, var = ci_arch[["1 1"]]$var, curve = "High-Risk Design: Clinical Recall"),
  data.frame(time = ci_arch[["0 1"]]$time, est = ci_arch[["0 1"]]$est, var = ci_arch[["0 1"]]$var, curve = "Standard Design: Clinical Recall")
)
write.csv(cif_df, file.path(res_dir, "curve_cif_competing_risks.csv"), row.names = FALSE)

write_json(results, file.path(res_dir, "stage2_r_survival_results.json"), auto_unbox = TRUE, pretty = TRUE)
cat("[Stage 2 R] ALL SURVIVAL, ANDERSEN-GILL, FINE-GRAY & LEFT-TRUNCATION MODELS COMPLETE!\n")
cat("  Primary TV Direct Predicate aHR:", results$predicate_cascade_models$ag_dir_primary$terms$tainted$hr,
    "(", results$predicate_cascade_models$ag_dir_primary$terms$tainted$ci_low, "-",
    results$predicate_cascade_models$ag_dir_primary$terms$tainted$ci_high, "), P =",
    results$predicate_cascade_models$ag_dir_primary$terms$tainted$p, "\n")
cat("  Cluster-Robust Mfr SE P =", results$predicate_cascade_models$ag_dir_mfr_cluster_robust$terms$tainted$p, "\n")
cat("  10-yr Primary >=2003 KM CumInc:", results$left_truncation_audit$primary_ge2003_km$yr_10$cum_inc_pct,
    "% vs Naive Immortal-Biased:", results$left_truncation_audit$naive_alltime_km_immortal_biased$yr_10$cum_inc_pct,
    "% vs Delayed-Entry:", results$left_truncation_audit$delayed_entry_alltime_km$yr_10$cum_inc_pct, "%\n")
cat("  10-yr Aalen-Johansen High-Risk CIF:", results$competing_risks_fine_gray$cif_overall_high_risk$yr_10$cif_pct,
    "% vs Admin/Labeling CIF:", results$competing_risks_fine_gray$cif_overall_admin$yr_10$cif_pct, "%\n")
