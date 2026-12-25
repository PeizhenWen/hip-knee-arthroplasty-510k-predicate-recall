#!/usr/bin/env Rscript
# Article 25 (Sensitivity and Verification Suite) R Sensitivity & Verification Suite:
#  1. Aligned log(pmax(1, n_direct_predicates)) matching stage2_survival_models.R
#  2. Strict FDA posting date (<= and <), true pre-2007-only fallback
#  3. Deterministic unlinked-device missing-exposure scenarios (explicit baseline indicator, no 2002-09-01 hack)
#  4. 510(k)-only (N=1,605) and linked (N=1,446) Aalen-Johansen CIFs + Gray tests
#  5. Within-knee Uncemented vs Cemented contrast from exact architecture Cox covariance
#  6. Child-name-only design architecture sensitivity (zero predicate-quote contamination)
#  7. Explicit K-number-only linkage sensitivity (excluding name-matched edges)
#  8. Instrument-keyword-excluded clearance-recall sensitivity
#  9. Applicant-clustered jackknife CI for 10-year overall KM recall incidence

suppressPackageStartupMessages({
  library(survival)
  library(cmprsk)
  library(jsonlite)
})

args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
base_dir <- normalizePath(file.path(script_dir, ".."), mustWork = FALSE)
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
df$hr_arch_child <- as.integer(df$hr_arch_child_only)
df$log_n_pred <- log(pmax(1, as.numeric(df$n_direct_predicates)))

d_comb <- subset(df, is_implant == 1 & !is.na(t0) & t0 >= as.Date("2003-01-01") & t0 <= censor_date)
d_comb$stop_dt <- as.Date(ifelse(d_comb$recalled_any == 1 & !is.na(d_comb$t_ev), d_comb$t_ev, censor_date), origin = "1970-01-01")
d_comb$dur_yr <- pmax(as.numeric(d_comb$stop_dt - d_comb$t0) / 365.25, 1 / 365.25)

d_prim <- subset(d_comb, pathway == "510(k)")
d_linked <- subset(d_prim, has_predicate_link == 1)
stopifnot(nrow(d_comb) == 1623, nrow(d_prim) == 1605, nrow(d_linked) == 1446)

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

build_ag_date <- function(dat, exp_col, force_always_exposed_col = NULL, dur_col = "dur_yr", stop_col = "stop_dt", ev_col = "recalled_any") {
  out <- list(); k <- 1L
  for (i in seq_len(nrow(dat))) {
    t0 <- dat$t0[i]
    tstop <- dat[[stop_col]][i]
    ev <- dat[[ev_col]][i]
    dur <- dat[[dur_col]][i]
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

# 1. FDA public posting date (strict <=, strict <, and true pre-2007-only fallback) with aligned log(n_pred)
m_base_post_strict <- coxph(Surv(dur_yr, recalled_any) ~ baseline_tainted_dir_posted_strict + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = d_linked, cluster = applicant_cluster)
m_base_post_strict_lt <- coxph(Surv(dur_yr, recalled_any) ~ baseline_tainted_dir_posted_strict_lt + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = d_linked, cluster = applicant_cluster)
ag_post_strict <- build_ag_date(d_linked, "earliest_distinct_dir_posted_strict")
m_ag_post_strict <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = ag_post_strict, cluster = applicant_cluster)

m_base_pre2007 <- coxph(Surv(dur_yr, recalled_any) ~ baseline_tainted_dir_posted_pre2007fb + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = d_linked, cluster = applicant_cluster)
ag_pre2007 <- build_ag_date(d_linked, "earliest_distinct_dir_posted_pre2007fb")
m_ag_pre2007 <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = ag_pre2007, cluster = applicant_cluster)

# 2. Deterministic unlinked-device missing-exposure scenarios (n = 1,605; explicit indicator, no 2002-09-01 hack)
d_b0 <- d_prim; d_b0$b_exp <- ifelse(d_b0$has_predicate_link == 1, as.integer(d_b0$baseline_tainted_direct), 0L)
m_unlinked_base_0 <- coxph(Surv(dur_yr, recalled_any) ~ b_exp + is_knee + is_large_oem + hr_arch + strata(era), data = d_b0, cluster = applicant_cluster)
d_b1 <- d_prim; d_b1$b_exp <- ifelse(d_b1$has_predicate_link == 1, as.integer(d_b1$baseline_tainted_direct), 1L)
m_unlinked_base_1 <- coxph(Surv(dur_yr, recalled_any) ~ b_exp + is_knee + is_large_oem + hr_arch + strata(era), data = d_b1, cluster = applicant_cluster)

d_ag0 <- d_prim; d_ag0$ed_s <- ifelse(d_ag0$has_predicate_link == 1, d_ag0$earliest_distinct_dir_recall_date, "")
ag_u0 <- build_ag_date(d_ag0, "ed_s")
m_unlinked_ag_0 <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + strata(era), data = ag_u0, cluster = applicant_cluster)

d_ag1 <- d_prim; d_ag1$force_exp <- ifelse(d_ag1$has_predicate_link == 0, 1L, 0L)
ag_u1 <- build_ag_date(d_ag1, "earliest_distinct_dir_recall_date", force_always_exposed_col = "force_exp")
m_unlinked_ag_1 <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + strata(era), data = ag_u1, cluster = applicant_cluster)

# 3. 510(k)-only (N=1,605) & Linked 510(k) (N=1,446) Aalen-Johansen CIFs
compute_cif_block <- function(dat) {
  st <- ifelse(dat$recalled_any == 0, 0L, ifelse(dat$first_recall_risk_tier == "Administrative_Labeling", 2L, 1L))
  ci_all <- cuminc(dat$dur_yr, st, cencode = 0)
  ci_jnt <- cuminc(dat$dur_yr, st, group = dat$joint, cencode = 0)
  get_t <- function(obj, key, yr) {
    tp <- timepoints(obj, yr)
    rn <- rownames(tp$est)
    idx <- which(rn == key)
    if (length(idx) == 0) idx <- grep(paste0("^", key, "$"), rn)
    if (length(idx) == 0 && key == "1 1") idx <- which(rn %in% c("1 1", "1"))
    if (length(idx) == 0 && key == "1 2") idx <- which(rn %in% c("1 2", "2"))
    stopifnot(length(idx) >= 1)
    list(cif_pct = round(as.numeric(tp$est[idx[1], 1]) * 100, 2), se_pct = round(sqrt(as.numeric(tp$var[idx[1], 1])) * 100, 2))
  }
  list(
    n = nrow(dat),
    n_clin_first = sum(st == 1L),
    n_admin_first = sum(st == 2L),
    overall_clin_5yr = get_t(ci_all, "1 1", 5),
    overall_clin_10yr = get_t(ci_all, "1 1", 10),
    overall_clin_15yr = get_t(ci_all, "1 1", 15),
    overall_admin_5yr = get_t(ci_all, "1 2", 5),
    overall_admin_10yr = get_t(ci_all, "1 2", 10),
    overall_admin_15yr = get_t(ci_all, "1 2", 15),
    hip_clin_10yr = get_t(ci_jnt, "Hip 1", 10),
    hip_clin_15yr = get_t(ci_jnt, "Hip 1", 15),
    knee_clin_10yr = get_t(ci_jnt, "Knee 1", 10),
    knee_clin_15yr = get_t(ci_jnt, "Knee 1", 15),
    gray_joint_clin_p = round(as.numeric(ci_jnt$Tests[1, "pv"]), 4)
  )
}
cif_510k <- compute_cif_block(d_prim)
cif_linked <- compute_cif_block(d_linked)

# 4. Within-knee Uncemented vs Cemented contrast from exact architecture Cox model
d_comb$design_ref <- relevel(factor(d_comb$design_family), ref = "Cemented Standard Hip")
m_arch <- coxph(Surv(dur_yr, recalled_any) ~ design_ref + is_large_oem + strata(era), data = d_comb, cluster = applicant_cluster)
b_arch <- coef(m_arch); V_arch <- vcov(m_arch)
t_unc <- "design_refUncemented / Porous Knee"; t_cem <- "design_refCemented Standard Knee"
diff_b <- unname(b_arch[t_unc] - b_arch[t_cem])
se_diff <- sqrt(unname(V_arch[t_unc, t_unc] + V_arch[t_cem, t_cem] - 2 * V_arch[t_unc, t_cem]))
z_diff <- diff_b / se_diff
within_knee <- list(
  contrast = "Uncemented / Porous Knee vs Cemented Standard Knee",
  hr = round(exp(diff_b), 3),
  ci_low = round(exp(diff_b - 1.96 * se_diff), 3),
  ci_high = round(exp(diff_b + 1.96 * se_diff), 3),
  p = round(2 * pnorm(-abs(z_diff)), 4)
)

# 5. Child-name-only architecture sensitivity (zero predicate-quote text)
m_base_ch <- coxph(Surv(dur_yr, recalled_any) ~ baseline_tainted_direct + is_knee + is_large_oem + hr_arch_child + log_n_pred + strata(era), data = d_linked, cluster = applicant_cluster)
ag_prim <- build_ag_date(d_linked, "earliest_distinct_dir_recall_date")
m_ag_ch <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch_child + log_n_pred + strata(era), data = ag_prim, cluster = applicant_cluster)
d_comb$design_ch_ref <- relevel(factor(d_comb$design_family_child_only), ref = "Cemented Standard Hip")
m_arch_ch <- coxph(Surv(dur_yr, recalled_any) ~ design_ch_ref + is_large_oem + strata(era), data = d_comb, cluster = applicant_cluster)

# 6. Explicit K-number-only linkage sensitivity (excluding name-matched edges)
d_ko <- subset(d_prim, has_konly_link == 1)
d_ko$log_n_pred_ko <- log(pmax(1, as.numeric(d_ko$n_direct_predicates_konly)))
m_base_ko <- coxph(Surv(dur_yr, recalled_any) ~ baseline_tainted_dir_konly + is_knee + is_large_oem + hr_arch + log_n_pred_ko + strata(era), data = d_ko, cluster = applicant_cluster)
ag_ko <- build_ag_date(d_ko, "earliest_distinct_dir_konly_date")
m_ag_ko <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred_ko + strata(era), data = ag_ko, cluster = applicant_cluster)

# 7. Instrument-keyword-excluded clearance-recall sensitivity
d_ni <- d_linked
d_ni$t_ev_ni <- as.Date(ifelse(d_ni$first_recall_date_noninstr != "" & !is.na(d_ni$first_recall_date_noninstr), d_ni$first_recall_date_noninstr, NA))
d_ni$stop_dt_ni <- as.Date(ifelse(d_ni$recalled_noninstr == 1 & !is.na(d_ni$t_ev_ni), d_ni$t_ev_ni, censor_date), origin = "1970-01-01")
d_ni$dur_yr_ni <- pmax(as.numeric(d_ni$stop_dt_ni - d_ni$t0) / 365.25, 1 / 365.25)
m_base_ni <- coxph(Surv(dur_yr_ni, recalled_noninstr) ~ baseline_tainted_dir_noninstr + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = d_ni, cluster = applicant_cluster)
ag_ni <- build_ag_date(d_ni, "earliest_distinct_dir_noninstr_date", dur_col = "dur_yr_ni", stop_col = "stop_dt_ni", ev_col = "recalled_noninstr")
m_ag_ni <- coxph(Surv(start, stop, event) ~ tainted + is_knee + is_large_oem + hr_arch + log_n_pred + strata(era), data = ag_ni, cluster = applicant_cluster)

# 8. Applicant-clustered delete-1-cluster jackknife CI for 10-yr overall 510(k) KM incidence (N=1,605)
km_full <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = d_prim)
p10_full <- 1 - summary(km_full, times = 10)$surv
cl_ids <- unique(d_prim$applicant_cluster)
M <- length(cl_ids)
jk_vals <- numeric(M)
for (j in seq_len(M)) {
  sub_j <- d_prim[d_prim$applicant_cluster != cl_ids[j], , drop = FALSE]
  kf <- survfit(Surv(dur_yr, recalled_any) ~ 1, data = sub_j)
  jk_vals[j] <- 1 - summary(kf, times = 10)$surv
}
jk_se <- sqrt(((M - 1) / M) * sum((jk_vals - mean(jk_vals))^2))
km10_cluster_ci <- list(
  est_pct = round(p10_full * 100, 2),
  cluster_se_pct = round(jk_se * 100, 2),
  ci_low_pct = round(max(0, (p10_full - 1.96 * jk_se)) * 100, 2),
  ci_high_pct = round(min(1, (p10_full + 1.96 * jk_se)) * 100, 2),
  n_clusters = M
)

out <- list(
  n_linked = nrow(d_linked),
  n_baseline_exposed_init_date = as.integer(sum(d_linked$baseline_tainted_direct == 1)),
  n_baseline_exposed_posted_strict = as.integer(sum(d_linked$baseline_tainted_dir_posted_strict == 1)),
  n_baseline_exposed_posted_strict_lt = as.integer(sum(d_linked$baseline_tainted_dir_posted_strict_lt == 1)),
  n_baseline_exposed_pre2007fb = as.integer(sum(d_linked$baseline_tainted_dir_posted_pre2007fb == 1)),
  baseline_dir_posted_strict = extract_term(m_base_post_strict, "baseline_tainted_dir_posted_strict"),
  baseline_dir_posted_strict_lt = extract_term(m_base_post_strict_lt, "baseline_tainted_dir_posted_strict_lt"),
  ag_dir_posted_strict = extract_term(m_ag_post_strict, "tainted"),
  baseline_dir_pre2007fb = extract_term(m_base_pre2007, "baseline_tainted_dir_posted_pre2007fb"),
  ag_dir_pre2007fb = extract_term(m_ag_pre2007, "tainted"),
  unlinked_159_baseline_all_unexposed = extract_term(m_unlinked_base_0, "b_exp"),
  unlinked_159_baseline_all_exposed = extract_term(m_unlinked_base_1, "b_exp"),
  unlinked_159_ag_all_unexposed = extract_term(m_unlinked_ag_0, "tainted"),
  unlinked_159_ag_all_exposed = extract_term(m_unlinked_ag_1, "tainted"),
  cif_510k_only_1605 = cif_510k,
  cif_linked_1446 = cif_linked,
  within_knee_uncemented_vs_cemented = within_knee,
  child_name_only_baseline = extract_term(m_base_ch, "baseline_tainted_direct"),
  child_name_only_ag = extract_term(m_ag_ch, "tainted"),
  child_name_only_dual_mob = extract_term(m_arch_ch, "design_ch_refDual-Mobility Hip"),
  child_name_only_constrained = extract_term(m_arch_ch, "design_ch_refConstrained / Revision Arthroplasty"),
  child_name_only_uncem_knee = extract_term(m_arch_ch, "design_ch_refUncemented / Porous Knee"),
  explicit_konly_n = nrow(d_ko),
  explicit_konly_baseline = extract_term(m_base_ko, "baseline_tainted_dir_konly"),
  explicit_konly_ag = extract_term(m_ag_ko, "tainted"),
  noninstr_recalled_n = as.integer(sum(d_ni$recalled_noninstr == 1)),
  noninstr_baseline_exposed_n = as.integer(sum(d_ni$baseline_tainted_dir_noninstr == 1)),
  noninstr_baseline = extract_term(m_base_ni, "baseline_tainted_dir_noninstr"),
  noninstr_ag = extract_term(m_ag_ni, "tainted"),
  cluster_aware_10yr_km_ci = km10_cluster_ci
)

write_json(out, file.path(res_dir, "stage2b_v32_sensitivity_r.json"), auto_unbox = TRUE, pretty = TRUE)
cat("A25 Round-1 R sensitivity suite complete.\n")
