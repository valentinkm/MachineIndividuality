#!/usr/bin/env Rscript

# 07_verify_lmm_fits.R
# Independent acceptance checks for one norm's REML fit. Not a pipeline step:
# the pipeline's own check runs inside every fit (see lmm_fit.R). This script
# asks the slower questions once, for a fit that already exists.
#
# Usage:
#   Rscript src/analysis/LMM/07_verify_lmm_fits.R --norm valence_mohammad \
#       --output_dir outputs/results/LMM_Full_filtered \
#       [--reference_csv path/to/earlier/lme_variance_partitioning_global.csv]
#       [--checks points,restart_pipeline,restart_default,optimizers]
#       [--optimizers Nelder_Mead,nloptwrap] [--verify_dir DIR]
#
# For the solution stored in <output_dir>/lme_variance_partitioning_global.csv
# it reports, on the same data the fit used:
#   points            the REML criterion at the solution, at the ANOVA moment
#                     estimates and, if --reference_csv is given, at that
#                     earlier solution; for the solution and the reference
#                     also whether the point is a minimum (check_ok): the
#                     parabolic refinement started there must not lower the
#                     criterion by more than its noise floor;
#   restart_pipeline  BOBYQA restarted from the solution with the pipeline's
#                     settings (initial trust radius 2e-3);
#   restart_default   BOBYQA restarted with lme4's default settings. minqa
#                     evaluates the start, but builds its model around a
#                     point in which any parameter closer to its bound than
#                     the initial trust radius (0.2 * max theta) has been
#                     moved out to that distance, and it does not return the
#                     start even if nothing better is found. With a small
#                     model variance this restart can therefore end slightly
#                     above the criterion it started from;
#   optimizers        two other optimizers, from the moment estimates and
#                     from lme4's default start (theta = 1).
# Every optimizer result is listed as returned and after the refinement.
# Output: <verify_dir>/verify_<norm>.csv (one row per evaluated point);
# verify_dir defaults to output_dir. From lme4's default start the other
# optimizers need 15-45 minutes each on the full data; select checks with
# --checks points,restart_pipeline,restart_default,optimizers (default: all).

options(width = 200)
suppressPackageStartupMessages({
    library(data.table)
    library(lme4)
})
SCRIPT_DIR <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1]))
source(file.path(SCRIPT_DIR, "lmm_fit.R"))

args <- commandArgs(trailingOnly = TRUE)
arg <- function(flag, default = NULL) {
    i <- match(flag, args)
    if (!is.na(i) && i < length(args)) args[i + 1] else default
}
target_norm <- arg("--norm")
output_dir <- arg("--output_dir", "outputs/results/LMM_Full_filtered")
reference_csv <- arg("--reference_csv")
verify_dir <- arg("--verify_dir", output_dir)
optimizers <- setdiff(strsplit(arg("--optimizers", "Nelder_Mead,nloptwrap"), ",")[[1]], "none")
checks <- strsplit(arg("--checks", "points,restart_pipeline,restart_default,optimizers"), ",")[[1]]
if (length(optimizers) == 0) checks <- setdiff(checks, "optimizers")
dir.create(verify_dir, recursive = TRUE, showWarnings = FALSE)
if (is.null(target_norm)) stop("Must provide --norm argument!")
say <- function(...) message(format(Sys.time(), "%H:%M:%S "), ...)

# --- data: identical to 02_lmm_per_norm_full_server.R ---
full_data <- as.data.table(arrow::read_parquet(
    file.path("outputs/raw_behavior/model_norms_arrow", paste0(target_norm, ".parquet"))
))
full_data <- full_data[is_effective_valid == TRUE & !is.na(rating_val)]
full_data[, word := as.factor(word)]
full_data[, model := as.factor(model)]

formula <- rating_val ~ 1 + (1 | word) + (1 | model) + (1 | word:model)
ctrl <- lmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
lmod <- lFormula(formula, data = full_data, REML = TRUE, control = ctrl)
devfun <- do.call(mkLmerDevfun, c(lmod, list(control = ctrl)))
terms <- names(lmod$reTrms$cnms)
lower <- environment(devfun)$lower
n <- nrow(full_data)
p <- ncol(lmod$X)

theta_from_row <- function(r) {
    v <- c(`word:model` = r$var_interaction, word = r$var_trait, model = r$var_method)
    unname(sqrt(v[terms] / r$var_residual))
}
shares_at <- function(th) {
    devfun(th)
    rho <- environment(devfun)
    sig2 <- (rho$resp$wrss() + rho$pp$sqrL(1)) / (n - p)
    v <- c(setNames(th^2 * sig2, terms), Residual = sig2)
    100 * v[c("word:model", "word", "model", "Residual")] / sum(v)
}

fit_row <- fread(file.path(output_dir, "lme_variance_partitioning_global.csv"))[norm == target_norm]
if (nrow(fit_row) != 1) stop(paste("No fitted solution for", target_norm, "in", output_dir))
if (fit_row$n_obs != n) stop("Data used here differ from the data the fit used (n_obs mismatch)")
theta_fit <- theta_from_row(fit_row)
crit_fit <- devfun(theta_fit)

rows <- list()
add <- function(point, th, crit, feval = NA_integer_, conv = NA_integer_, check_ok = NA, note = "") {
    s <- shares_at(th)
    ord <- match(c("word:model", "word", "model"), terms)
    rows[[length(rows) + 1]] <<- data.table(
        norm = target_norm, point = point, reml_crit = crit, crit_minus_fit = crit - crit_fit,
        theta_inter = th[ord[1]], theta_word = th[ord[2]], theta_model = th[ord[3]],
        pct_idio = s[[1]], pct_trait = s[[2]], pct_bias = s[[3]], pct_resid = s[[4]],
        feval = feval, conv = conv, check_ok = check_ok, note = note
    )
    say(sprintf("%-40s crit=%.4f (%+.3e vs fit)  shares idio/trait/bias/resid = %.3f/%.3f/%.3f/%.3f  %s",
        point, crit, crit - crit_fit, s[[1]], s[[2]], s[[3]], s[[4]], note))
    fwrite(rbindlist(rows), file.path(verify_dir, paste0("verify_", target_norm, ".csv")))
}

# Is `th` a minimum? Start the refinement there and see whether it finds
# anything better than the noise floor.
at_minimum <- function(th) {
    f0 <- devfun(th)
    r <- refine_theta(devfun, th, lower)
    gain <- f0 - r$crit
    list(
        ok = r$ok && gain <= LMM_NOISE_FLOOR,
        note = paste0(
            sprintf("refinement from here lowers the criterion by %.3g and moves theta by up to %.3g%%", gain, 100 * max(abs(r$theta / th - 1))),
            if (r$ok) "" else paste0("; ", r$message)
        )
    )
}

run <- function(point, optimizer, start, control = list()) {
    opt <- tryCatch(
        optimizeLmer(devfun, optimizer = optimizer, start = start, control = control, calc.derivs = FALSE),
        error = function(e) {
            say(point, ": optimizer error: ", conditionMessage(e))
            NULL
        }
    )
    if (is.null(opt)) return(invisible(NULL))
    fe <- if (is.null(opt$feval)) NA_integer_ else as.integer(opt$feval)
    add(point, opt$par, opt$fval, feval = fe, conv = as.integer(opt$conv))
    r <- refine_theta(devfun, opt$par, lower)
    add(paste(point, "+ refinement"), r$theta, r$crit, feval = r$n_eval, check_ok = r$ok, note = r$message)
}

mom <- moment_estimates(full_data$rating_val, full_data$word, full_data$model)
theta_mom <- unname(sqrt(pmax(mom[terms], 0) / mom[["Residual"]]))

if ("points" %in% checks) {
    m_fit <- at_minimum(theta_fit)
    add("fit", theta_fit, crit_fit, check_ok = m_fit$ok, note = m_fit$note)
    add("moment estimates", theta_mom, devfun(theta_mom))
    if (!is.null(reference_csv)) {
        ref_row <- fread(reference_csv)[norm == target_norm]
        if (nrow(ref_row) == 1) {
            theta_ref <- theta_from_row(ref_row)
            m_ref <- at_minimum(theta_ref)
            add("reference solution", theta_ref, devfun(theta_ref), check_ok = m_ref$ok, note = m_ref$note)
        }
    }
}
if ("restart_pipeline" %in% checks) {
    run("restart: bobyqa from fit, pipeline settings", "bobyqa", theta_fit, control = list(rhobeg = 2e-3, rhoend = 2e-7))
}
if ("restart_default" %in% checks) {
    run("restart: bobyqa from fit, lme4 defaults", "bobyqa", theta_fit)
}
if ("optimizers" %in% checks) {
    for (o in optimizers) {
        run(paste0(o, " from moment estimates"), o, theta_mom)
        run(paste0(o, " from default start"), o, rep(1, length(theta_fit)))
    }
}
say("Saved: ", file.path(verify_dir, paste0("verify_", target_norm, ".csv")))
