# lmm_fit.R
# Shared REML fitting routine for the crossed random-effects model
#
#     y ~ 1 + (1 | word) + (1 | model) + (1 | word:model)
#
# used by 02_lmm_per_norm_full_server.R and by the parametric null simulation.
#
# Why this file exists
# --------------------
# With ~5.3 million observations the REML criterion is about a million times
# more curved along the word and word:model parameters than along the model
# parameter (10 levels), and its value carries rounding noise of roughly 1e-4.
# Two consequences, both observed on the study data:
#
#   1. Started from lme4's default theta = 1, BOBYQA can end far from the
#      optimum in the model parameter (model variance inflated up to ~100-fold)
#      while reporting convergence code 0. Restarting from that point barely
#      moves it. lme4's derivative check does not help: its finite-difference
#      step (1e-4) is at the noise level, so it flags good and bad fits alike.
#   2. Even when BOBYQA ends near the optimum, it cannot place the model
#      parameter more precisely than about 1%, because the criterion changes
#      by less than its own noise over that range.
#
# The routine therefore (a) starts BOBYQA at ANOVA moment estimates, which for
# this nearly balanced design are already close to the REML solution, and
# (b) refines and verifies the result by parabolic interpolation along each
# parameter, at step sizes chosen so that the criterion changes by about 100
# times its noise. Step (b) is also the convergence check: a fit whose
# parameters are not at the vertex of those parabolas is reported as failed.
#
# The model, the REML criterion and the optimizer (BOBYQA via lme4) are
# unchanged; only the starting values and the final refinement/check are new.
#
# Precision: on the study data the refined model parameter is the same to
# about 2e-4 (relative) whatever point the refinement starts from, and the
# symmetric three-point parabola itself carries a bias of about h^2/3 = 2e-4.
# Variance shares are therefore determined to roughly +/-0.02 percentage
# points; the criterion alone cannot resolve them more finely.

suppressPackageStartupMessages({
    library(lme4)
})

LMM_RE_TERMS <- c("word:model", "word", "model")

# Criterion change (in units of the REML criterion, i.e. -2 log-likelihood)
# that the refinement steps aim for, and the level below which differences
# are treated as rounding noise. Measured noise on the study data is ~1e-4.
LMM_REFINE_TARGET <- 0.01
LMM_NOISE_FLOOR <- 1e-3
# Largest step (in log theta) at which a parameter is refined. The parabola
# is symmetric in log theta and the criterion is not, so wide steps would
# bias the vertex. A parameter that needs a wider step to show a criterion
# change (a variance component close to zero, as in the null simulation) is
# not refined by interpolation; it is checked against points up to a
# log-step of 0.3 away and moved only if one of them is better.
LMM_REFINE_MAX_STEP <- 0.05

# ---------------------------------------------------------------------------
# ANOVA (unweighted-means) moment estimates of the four variance components.
# Uses the word x model table of cell means; words that lack a model are left
# out of the mean squares. Exact REML for a balanced design, a close starting
# point otherwise. Base R only, so it is safe inside forked workers.
# ---------------------------------------------------------------------------
moment_estimates <- function(y, word, model) {
    word <- factor(word)
    model <- factor(model)
    W <- nlevels(word)
    M <- nlevels(model)
    id <- (as.integer(word) - 1L) * M + as.integer(model)
    y <- y - mean(y) # centring keeps the sums of squares well conditioned

    n_c <- tabulate(id, nbins = W * M)
    s_c <- numeric(W * M)
    q_c <- numeric(W * M)
    rs <- rowsum(cbind(y, y^2), id, reorder = TRUE)
    idx <- as.integer(rownames(rs))
    s_c[idx] <- rs[, 1]
    q_c[idx] <- rs[, 2]

    filled <- n_c > 0L
    var_resid <- sum(q_c[filled] - s_c[filled]^2 / n_c[filled]) / (length(y) - sum(filled))

    n_mat <- matrix(n_c, nrow = W, ncol = M, byrow = TRUE)
    mu <- matrix(s_c / n_c, nrow = W, ncol = M, byrow = TRUE)
    complete <- rowSums(n_mat > 0L) == M
    mu <- mu[complete, , drop = FALSE]
    n_mat <- n_mat[complete, , drop = FALSE]
    Wc <- nrow(mu)
    if (Wc < 2L || M < 2L) stop("moment_estimates: need at least 2 complete words and 2 models")

    grand <- mean(mu)
    ss_word <- M * sum((rowMeans(mu) - grand)^2)
    ss_model <- Wc * sum((colMeans(mu) - grand)^2)
    ss_inter <- sum((mu - grand)^2) - ss_word - ss_model
    ms_word <- ss_word / (Wc - 1)
    ms_model <- ss_model / (M - 1)
    ms_inter <- ss_inter / ((Wc - 1) * (M - 1))

    modal_n <- as.integer(names(which.max(table(n_mat))))
    structure(
        c(
            `word:model` = ms_inter - var_resid * mean(1 / n_mat),
            word = (ms_word - ms_inter) / M,
            model = (ms_model - ms_inter) / Wc,
            Residual = var_resid
        ),
        n_words = W, n_words_complete = Wc, n_models = M,
        modal_cell_n = modal_n, frac_cells_modal_n = mean(n_mat == modal_n)
    )
}

# ---------------------------------------------------------------------------
# Parabolic refinement and check of theta.
#
# For each parameter not on its lower bound, the criterion is evaluated at
# theta_k * exp(+/-h_k). h_k is set from a pilot second difference so that the
# criterion changes by ~`target`. The vertex of the parabola through the three
# points gives the remaining offset of theta_k from the minimum along that
# axis, in units of h_k. Offsets are applied (a diagonal Newton step in
# log theta) until all are within `tol` of zero.
#
# A parameter whose step would exceed `max_step`, or along which the
# criterion is flat within the noise, is "weak": no parabola is fitted to
# it. For it the check is that no pilot point (log-steps of 0.01 to 0.3 on
# either side) lowers the criterion by more than the noise. If one does,
# theta is moved to the best pilot point and the pilot is repeated, at most
# `max_weak_moves` times.
#
# Returns the refined theta and per-axis diagnostics. `ok` is FALSE if a
# pilot point is still better than theta along a weak axis after
# `max_weak_moves` moves, if an axis shows no positive curvature, or if the
# offsets do not settle. `weak_moves` counts the moves made.
# ---------------------------------------------------------------------------
refine_theta <- function(devfun, theta, lower, target = LMM_REFINE_TARGET,
                         noise = LMM_NOISE_FLOOR, tol = 0.1, max_pass = 8L,
                         max_step = LMM_REFINE_MAX_STEP, max_weak_moves = 20L) {
    n_eval <- 0L
    f <- function(th) {
        n_eval <<- n_eval + 1L
        devfun(th)
    }
    shifted <- function(th, k, h) {
        th[k] <- th[k] * exp(h)
        th
    }
    np <- length(theta)
    on_bound <- theta <= lower + 1e-8
    free <- which(!on_bound)
    msg <- character(0)
    f0 <- f(theta)

    # Pilot: widen the step until the second difference clears the noise,
    # then scale it so that the criterion changes by about `target`.
    #
    # If a pilot point along a weak parameter is better than theta by more
    # than the noise, theta is moved to the best such point and the pilot
    # starts again from there, until no pilot point is better. This happens in
    # the null simulation, where the word:model variance is close to zero and
    # BOBYQA can stop a few hundredths of a null standard deviation short. A
    # fit for which no pilot point is better takes exactly the same
    # evaluations as before this rule existed.
    step <- rep(NA_real_, np)
    weak <- rep(FALSE, np)
    weak_moves <- 0L
    repeat {
        step[] <- NA_real_
        weak[] <- FALSE
        moved <- FALSE
        for (k in free) {
            found <- FALSE
            gain <- 0
            th_best <- theta
            f_best <- f0
            for (hp in c(0.01, 0.03, 0.1, 0.3)) {
                th_p <- shifted(theta, k, hp)
                th_m <- shifted(theta, k, -hp)
                fp <- f(th_p)
                fm <- f(th_m)
                d2 <- fp + fm - 2 * f0
                if (is.finite(min(fp, fm)) && f0 - min(fp, fm) > gain) {
                    gain <- f0 - min(fp, fm)
                    th_best <- if (fp < fm) th_p else th_m
                    f_best <- min(fp, fm)
                }
                if (is.finite(d2) && d2 >= 2 * noise) {
                    found <- TRUE
                    break
                }
            }
            h <- if (found) hp * sqrt(2 * target / d2) else Inf
            if (h <= max_step) {
                step[k] <- h
            } else {
                weak[k] <- TRUE
                if (gain > noise) {
                    if (weak_moves < max_weak_moves) {
                        theta <- th_best
                        f0 <- f_best
                        weak_moves <- weak_moves + 1L
                        moved <- TRUE
                        break
                    }
                    msg <- c(msg, sprintf(
                        "parameter %d is not at a minimum after %d moves: a point within a log-step of %.2g lowers the criterion by %.3g",
                        k, weak_moves, hp, gain
                    ))
                }
            }
        }
        if (!moved) break
    }
    free <- setdiff(free, which(weak))

    d_minus <- d_plus <- offset_rel <- rep(NA_real_, np)
    settled <- length(msg) == 0L
    passes <- 0L
    if (length(msg) == 0L && length(free) > 0L) {
        settled <- FALSE
        for (pass in seq_len(max_pass)) {
            passes <- pass
            off <- numeric(np)
            concave <- FALSE
            for (k in free) {
                fp <- f(shifted(theta, k, step[k]))
                fm <- f(shifted(theta, k, -step[k]))
                d_plus[k] <- fp - f0
                d_minus[k] <- fm - f0
                d2 <- fp + fm - 2 * f0
                if (!(d2 > 0)) {
                    concave <- TRUE
                    msg <- c(msg, sprintf("no positive curvature along parameter %d at the refinement step", k))
                    next
                }
                off[k] <- -step[k] * (fp - fm) / (2 * d2)
                offset_rel[k] <- off[k] / step[k]
                # keep the step matched to the target as the point moves
                step[k] <- min(step[k] * sqrt(2 * target / d2), max_step)
            }
            if (concave) break
            done <- all(abs(offset_rel[free]) <= tol)
            # apply the offsets (bounded to a few steps), also on the last pass
            theta[free] <- theta[free] * exp(pmax(pmin(off[free], 3 * step[free]), -3 * step[free]))
            f_new <- f(theta)
            if (done) {
                settled <- TRUE
                if (f_new > f0 + noise) msg <- c(msg, sprintf("criterion rose by %.3g on the final refinement step", f_new - f0))
                f0 <- f_new
                break
            }
            f0 <- f_new
        }
        if (!settled && length(msg) == 0L) {
            worst <- which.max(abs(offset_rel))
            msg <- c(msg, sprintf(
                "refinement did not settle within %d passes: parameter %d is still %.3g steps from the vertex of its parabola (not at a minimum)",
                max_pass, worst, offset_rel[worst]
            ))
        }
    }

    # Parameters on the lower bound: a nearby interior point must not be better.
    bound_gain <- rep(NA_real_, np)
    for (k in which(on_bound)) {
        th <- theta
        gains <- sapply(c(1e-3, 1e-2), function(d) {
            th[k] <- lower[k] + d
            f0 - f(th)
        })
        bound_gain[k] <- max(gains)
        if (bound_gain[k] > noise) {
            msg <- c(msg, sprintf("parameter %d sits on its bound but an interior point lowers the criterion by %.3g", k, bound_gain[k]))
        }
    }
    f(theta) # leave devfun's environment at the returned theta

    list(
        theta = theta, crit = f0, ok = length(msg) == 0L, message = paste(msg, collapse = "; "),
        n_eval = n_eval, passes = passes, on_bound = on_bound, weak = weak, weak_moves = weak_moves, step = step,
        d_minus = d_minus, d_plus = d_plus, offset_rel = offset_rel, bound_gain = bound_gain
    )
}

# ---------------------------------------------------------------------------
# Fit the model by REML and return the fitted lmerMod plus a one-row table of
# convergence diagnostics. `data` needs the response named in `formula` and
# factor columns `word` and `model`.
#
# The steps are those of lme4::lmer() (lFormula -> mkLmerDevfun ->
# optimizeLmer -> mkMerMod), with the starting values supplied and the
# refinement inserted between optimisation and model construction.
# ---------------------------------------------------------------------------
fit_crossed_reml <- function(formula, data, data_name = "data", verbose = TRUE) {
    t_start <- proc.time()[["elapsed"]]
    say <- function(...) if (verbose) message("  [fit] ", ...)
    resp <- all.vars(formula)[1]

    mom <- moment_estimates(data[[resp]], data[["word"]], data[["model"]])
    if (!(mom[["Residual"]] > 0)) stop("fit_crossed_reml: residual variance estimate is not positive")

    ctrl <- lmerControl(optimizer = "bobyqa", calc.derivs = FALSE)
    lmod <- lFormula(formula, data = data, REML = TRUE, control = ctrl)
    terms <- names(lmod$reTrms$cnms)
    if (!setequal(terms, LMM_RE_TERMS) || length(lmod$reTrms$theta) != 3L) {
        stop("fit_crossed_reml: expected random intercepts for word, model and word:model")
    }
    devfun <- do.call(mkLmerDevfun, c(lmod, list(control = ctrl)))
    lower <- environment(devfun)$lower

    theta_start <- setNames(sqrt(pmax(mom[terms], 0) / mom[["Residual"]]), terms)
    crit_start <- devfun(theta_start)
    say(sprintf("moment start: theta = (%s), criterion = %.4f", paste(sprintf("%.6f", theta_start), collapse = ", "), crit_start))

    # BOBYQA as in lmer(), but with a small initial trust region: the start is
    # already close, and minqa's default radius (0.2 * max|theta|) would both
    # push small parameters away from their bound and take steps far larger
    # than the distance to the optimum.
    opt <- optimizeLmer(devfun,
        optimizer = "bobyqa",
        restart_edge = ctrl$restart_edge, boundary.tol = ctrl$boundary.tol,
        control = list(rhobeg = 2e-3, rhoend = 2e-7),
        start = unname(theta_start), calc.derivs = FALSE,
        use.last.params = ctrl$use.last.params
    )
    theta_bobyqa <- setNames(opt$par, terms)
    say(sprintf("BOBYQA: theta = (%s), criterion = %.4f, %d evaluations, code %s",
        paste(sprintf("%.6f", theta_bobyqa), collapse = ", "), opt$fval, opt$feval, opt$conv))

    ref <- refine_theta(devfun, opt$par, lower)
    theta_final <- setNames(ref$theta, terms)
    say(sprintf("refined: theta = (%s), criterion = %.4f, %d passes, %d evaluations%s",
        paste(sprintf("%.6f", theta_final), collapse = ", "), ref$crit, ref$passes, ref$n_eval,
        if (ref$ok) "" else paste0(" -- CHECK FAILED: ", ref$message)))

    crit_bobyqa <- opt$fval
    feval_bobyqa <- as.integer(opt$feval)
    conv_bobyqa <- as.integer(opt$conv)

    problems <- character(0)
    if (!identical(conv_bobyqa, 0L)) problems <- c(problems, paste0("BOBYQA returned code ", conv_bobyqa))
    if (!ref$ok) problems <- c(problems, ref$message)
    if (ref$crit > crit_start + LMM_NOISE_FLOOR) {
        problems <- c(problems, sprintf("final criterion is %.3g above the criterion at the moment estimates", ref$crit - crit_start))
    }

    opt$par <- ref$theta
    opt$fval <- devfun(ref$theta) # also sets the model state to the final theta
    opt$feval <- feval_bobyqa + ref$n_eval + 1L
    mc <- substitute(lmer(formula = F, data = D, REML = TRUE), list(F = formula, D = as.name(data_name)))
    model <- mkMerMod(environment(devfun), opt, lmod$reTrms, fr = lmod$fr, mc = mc)

    # one row of diagnostics; per-parameter columns in the fixed order inter, word, model
    ord <- match(LMM_RE_TERMS, terms)
    cols <- function(prefix, x) setNames(as.list(as.numeric(x[ord])), paste0(prefix, c("inter", "word", "model")))
    checks <- data.frame(c(
        list(
            n_obs = nrow(data), n_words = attr(mom, "n_words"), n_models = attr(mom, "n_models"),
            frac_cells_modal_n = attr(mom, "frac_cells_modal_n")
        ),
        cols("theta_start_", theta_start), list(crit_start = crit_start),
        cols("theta_bobyqa_", theta_bobyqa),
        list(crit_bobyqa = crit_bobyqa, bobyqa_conv = conv_bobyqa, bobyqa_feval = feval_bobyqa),
        cols("theta_final_", theta_final),
        list(crit_final = opt$fval, refine_passes = ref$passes, refine_feval = ref$n_eval),
        cols("step_", ref$step), cols("offset_rel_", ref$offset_rel),
        cols("d_minus_", ref$d_minus), cols("d_plus_", ref$d_plus),
        cols("on_bound_", ref$on_bound), cols("weak_", ref$weak),
        list(weak_moves = ref$weak_moves),
        list(
            converged = length(problems) == 0L, message = paste(problems, collapse = "; "),
            secs = round(proc.time()[["elapsed"]] - t_start, 1)
        )
    ), stringsAsFactors = FALSE)
    list(model = model, checks = checks, devfun = devfun, terms = terms)
}
