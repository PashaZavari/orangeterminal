#!/usr/bin/env Rscript

# =============================================================================
# CURRENT-CONDITIONED RDE REGIME PROBABILITY ENGINE
# =============================================================================
#
# PURPOSE
# -------
# Download an arbitrary asset with quantmod, construct a three-state market
# representation, estimate a deterministic current-conditioned trajectory
# ensemble, convert model evidence into scenario weights, cluster the paths,
# and build a daily RDE Regime Probability Engine dashboard using
# the Wiener polynomial-forcing expectation from Section 5.2 / Theorem 6:
#
#   m_i(t) = exp(-lambda_i t) x_i(0)
#            + (1 - exp(-lambda_i t)) mu_i
#            + sum_q b_(2q,i) J_q(t; lambda_i),
#
# where
#
#   J_q(t; lambda)
#     = integral_0^t exp[-lambda(t-u)] u^q du,
#
# and b_(2q,i) absorbs the polynomial coefficient, Wiener moment factor, and
# forcing variance scale.
#
# CRITICAL DIFFERENCE FROM THE EARLIER VERSION
# --------------------------------------------
# The earlier implementation fitted unrelated historical origins and applied
# those parameters to the present state. That can project a falling asset
# upward because the selected historical regimes may have positive long-run
# means or forcing coefficients.
#
# This implementation is CURRENT-CONDITIONED:
#
#   1. Every calibration window ends at the latest observation.
#   2. Recent observations receive the greatest regression weight.
#   3. The first state is log adjusted price itself, not a daily-return path
#      that is later cumulatively compounded.
#   4. The analytic forecast is conditioned to pass exactly through today's
#      observed state.
#   5. When the current price trend is strong, candidates whose initial
#      derivative has the opposite sign are rejected rather than displayed.
#   6. By default, the terminal displacement must also share that strong
#      current direction. Set require_terminal_trend_consistency = FALSE
#      to permit model-implied reversals within the forecast horizon.
#
# The three plotted state coordinates are:
#
#   x = exp(E[log adjusted price])       (central RDE-implied price)
#   y = E[causal Zeta-Mobius state]
#   z = exp(E[log EWMA volatility]) * sqrt(252)
#
# Time is shown in hover text rather than used as a geometric axis.
#
# RUN
# ---
#   Rscript rde_regime_probability_engine_current_conditioned.R
#   Rscript rde_regime_probability_engine_current_conditioned.R AAPL
#   Rscript rde_regime_probability_engine_current_conditioned.R MSFT ./reports
#
# Example weekday cron entry after the market close:
#   15 18 * * 1-5 /usr/bin/Rscript /path/rde_regime_probability_engine_current_conditioned.R AAPL /path/reports >> /path/reports/AAPL_daily.log 2>&1
#
# OUTPUTS
# -------
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_dashboard_manifold_fixed.html
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_summary.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_clusters.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_horizons.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_expected_path.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_candidate_weights.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_risk_controls.csv
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_summary.json
#   <OUTPUT_DIR>/<TICKER>_rde_current_regime_engine.rds
#
# NOTE
# ----
# exp(E[log P]) is a geometric central price, not E[P]. Recovering E[P]
# requires the conditional variance of log price as well as its mean.
# =============================================================================


# =============================================================================
# 0. Configuration
# =============================================================================

CONFIG <- list(
  ticker = "AAPL",
  from = as.Date("2010-01-01"),
  to = Sys.Date() + 1L,
  output_dir = "rde_regime_reports",

  # Arithmetic transform
  lag_depth = 100L,
  exponent_s = 1.5,

  # State construction
  volatility_half_life = 20,
  normalization_window = 1000L,

  # Forecast ensemble
  future_steps = 100L,
  n_display_trajectories = 100L,
  minimum_probability_candidates = 15L,
  trading_days_per_year = 252,

  # All windows terminate at the current observation.
  minimum_window = 126L,
  maximum_window = 756L,
  window_grid_size = 16L,

  # Deterministic calibration-grid uncertainty, not Monte Carlo randomness.
  ridge_grid = c(0.03, 0.12, 0.50, 1.50),
  recency_decay_grid = c(3.0, 6.0),

  # Section 5.2 model
  polynomial_degree = 2L,
  lambda_grid_min = 0.15,
  lambda_grid_max = 35.0,
  lambda_grid_size = 60L,
  mu_penalty_multiplier = 0.05,
  higher_order_penalty = 5.0,

  # Current-trend conditioning
  trend_windows = c(20L, 60L, 120L),
  trend_weights = c(0.50, 0.30, 0.20),
  strong_trend_threshold = 0.05,    # annualized log-price slope
  trend_mismatch_weight = 0.35,
  direction_tolerance = 0.0025,
  require_initial_trend_consistency = TRUE,
  require_terminal_trend_consistency = TRUE,

  # Stability
  max_standardized_state = 9.0,
  max_absolute_log_price_move = 1.00,

  # Probability weighting over the current-conditioned calibration grid.
  # These are model-evidence scenario weights, not risk-neutral probabilities.
  score_weight_power = 1.00,
  weight_temperature = 1.10,
  weak_window_prior = 0.05,
  weak_ridge_prior = 0.03,

  # Regime clustering and reporting
  n_clusters = 5L,
  forecast_horizons = c(5L, 10L, 20L, 60L, 100L),
  cluster_horizons = c(5L, 10L, 20L, 60L, 100L),
  downside_probability = 0.10,
  zeta_transition_horizon = 20L,

  # Volatility and Zeta-Mobius chart bands
  #
  # A single fixed set of complete trajectories is selected for the entire
  # forecast horizon. This produces a coherent pathwise credible tube and
  # prevents the ribbon from jumping when a pointwise shortest interval
  # switches between different trajectory groups.
  state_band_mass = 0.68,
  state_band_use_dominant_cluster = TRUE,
  state_band_minimum_candidates = 5L,
  state_band_volatility_weight = 1.0,
  state_band_zeta_weight = 1.0,
  state_band_probability_penalty = 0.15,

  # Data-driven control of implausible Zeta-Mobius and log-volatility
  # extrapolations. Historical h-day state changes define the envelope.
  transition_envelope_quantile = 0.975,
  transition_envelope_soft_multiplier = 1.00,
  transition_envelope_hard_multiplier = 2.50,
  transition_extrapolation_penalty_weight = 0.45,
  transition_envelope_floor = c(
    zeta_mobius = 0.20,
    log_volatility = 0.15
  ),

  # Historical market-manifold diagnostics
  feature_window = 2500L,
  manifold_exclusion_days = 20L,
  manifold_reference_size = 600L,
  manifold_neighbors = 10L,
  manifold_covariance_ridge = 0.10,
  manifold_minimum_features = 10L,
  manifold_minimum_observations = 50L,
  manifold_feature_coverage = 0.95,

  # Practical risk translation. These are configurable research controls.
  position_horizon = 20L,
  target_annualized_volatility = 0.15,
  maximum_position_multiplier = 1.50,

  # Runtime
  parallel_cores = {
    detected <- suppressWarnings(parallel::detectCores(logical = TRUE))
    if (!is.finite(detected)) 1L else max(1L, min(4L, as.integer(detected) - 1L))
  },

  # Output
  save_dashboard = TRUE,
  save_csv = TRUE,
  save_json = TRUE,
  save_rds = TRUE,
  save_full_path_distribution = FALSE,
  open_in_viewer = interactive()
)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) >= 1L && nzchar(args[1L])) {
  CONFIG$ticker <- args[1L]
}
if (length(args) >= 2L && nzchar(args[2L])) {
  CONFIG$output_dir <- args[2L]
}


# =============================================================================
# 1. Package setup
# =============================================================================

required_packages <- c("quantmod", "plotly", "htmlwidgets", "htmltools", "jsonlite")
missing_packages <- required_packages[
  !vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)
]

if (length(missing_packages) > 0L) {
  message("Installing missing package(s): ", paste(missing_packages, collapse = ", "))
  install.packages(
    missing_packages,
    repos = "https://cloud.r-project.org",
    dependencies = NA
  )
}


# =============================================================================
# 2. Data and state construction
# =============================================================================

fetch_market_prices <- function(ticker, from, to) {
  message("Downloading ", ticker, " from ", from, " through ", to, " ...")

  data <- tryCatch(
    quantmod::getSymbols(
      Symbols = ticker,
      src = "yahoo",
      from = from,
      to = to,
      auto.assign = FALSE,
      warnings = FALSE
    ),
    error = function(e) {
      stop("Unable to download '", ticker, "': ", conditionMessage(e))
    }
  )

  adjusted <- tryCatch(quantmod::Ad(data), error = function(e) NULL)

  if (is.null(adjusted) || NCOL(adjusted) == 0L ||
      all(!is.finite(as.numeric(adjusted)))) {
    warning("Adjusted prices unavailable; using close prices.")
    adjusted <- quantmod::Cl(data)
  }

  result <- data.frame(
    date = as.Date(zoo::index(adjusted)),
    price = as.numeric(adjusted),
    stringsAsFactors = FALSE
  )

  result <- result[
    !is.na(result$date) &
      is.finite(result$price) &
      result$price > 0,
    ,
    drop = FALSE
  ]

  result <- result[!duplicated(result$date), , drop = FALSE]
  result <- result[order(result$date), , drop = FALSE]
  rownames(result) <- NULL

  if (nrow(result) < 350L) {
    stop("At least 350 valid daily prices are required.")
  }

  result
}


mobius_sieve <- function(n_max) {
  n_max <- as.integer(n_max)

  if (length(n_max) != 1L || !is.finite(n_max) || n_max < 1L) {
    stop("n_max must be one positive integer.")
  }

  mu <- rep(1L, n_max)
  is_prime <- rep(TRUE, n_max)
  is_prime[1L] <- FALSE

  if (n_max >= 2L) {
    for (p in 2L:n_max) {
      if (is_prime[p]) {
        multiples <- seq.int(p, n_max, by = p)
        mu[multiples] <- -mu[multiples]

        if (p <= floor(sqrt(n_max))) {
          is_prime[seq.int(p * p, n_max, by = p)] <- FALSE
          mu[seq.int(p * p, n_max, by = p * p)] <- 0L
        }
      }
    }
  }

  mu[1L] <- 1L
  mu
}


make_zm_weights <- function(lag_depth, exponent_s) {
  lag_depth <- as.integer(lag_depth)

  if (lag_depth < 1L || !is.finite(exponent_s) || exponent_s <= 0) {
    stop("Invalid lag_depth or exponent_s.")
  }

  lag <- seq_len(lag_depth)
  mobius_sieve(lag_depth) / lag^exponent_s
}


rolling_zeta_mobius <- function(signal, weights) {
  signal <- as.numeric(signal)
  n <- length(signal)
  lag_depth <- length(weights)
  output <- rep(NA_real_, n)

  if (n < lag_depth) {
    return(output)
  }

  for (t in lag_depth:n) {
    newest_to_oldest <- rev(signal[seq.int(t - lag_depth + 1L, t)])
    output[t] <- sum(weights * newest_to_oldest)
  }

  output
}


ewma_volatility <- function(returns, half_life = 20) {
  returns <- as.numeric(returns)

  if (!is.finite(half_life) || half_life <= 0) {
    stop("half_life must be positive.")
  }

  decay <- exp(log(0.5) / half_life)
  variance <- numeric(length(returns))

  initial_variance <- stats::var(head(returns, min(30L, length(returns))))
  if (!is.finite(initial_variance) || initial_variance <= 0) {
    initial_variance <- mean(head(returns^2, min(30L, length(returns)))) + 1e-10
  }

  variance[1L] <- initial_variance

  if (length(returns) >= 2L) {
    for (i in 2L:length(returns)) {
      variance[i] <-
        decay * variance[i - 1L] +
        (1 - decay) * returns[i]^2
    }
  }

  sqrt(pmax(variance, 1e-16))
}


robust_center_scale <- function(x) {
  x <- as.numeric(x)
  x <- x[is.finite(x)]

  if (length(x) < 10L) {
    stop("Too few finite values for robust scaling.")
  }

  center <- stats::median(x)
  scale <- stats::mad(x, center = center, constant = 1.4826)

  if (!is.finite(scale) || scale < 1e-10) {
    scale <- stats::sd(x)
  }

  if (!is.finite(scale) || scale < 1e-10) {
    scale <- max(abs(x - center))
  }

  if (!is.finite(scale) || scale < 1e-10) {
    scale <- 1
  }

  c(center = center, scale = scale)
}


linear_slope <- function(y, trading_days_per_year = 252) {
  y <- as.numeric(y)
  valid <- is.finite(y)
  y <- y[valid]

  if (length(y) < 3L) {
    return(NA_real_)
  }

  x <- seq_along(y)
  fit <- stats::lm.fit(
    x = cbind(1, x),
    y = y
  )

  slope_per_day <- fit$coefficients[2L]

  if (!is.finite(slope_per_day)) {
    return(NA_real_)
  }

  slope_per_day * trading_days_per_year
}


estimate_current_trend <- function(
    series,
    windows,
    weights,
    trading_days_per_year = 252
) {
  windows <- as.integer(windows)
  weights <- as.numeric(weights)

  if (length(windows) != length(weights) || any(weights < 0) ||
      sum(weights) <= 0) {
    stop("trend_windows and trend_weights are inconsistent.")
  }

  slopes <- vapply(
    windows,
    function(window) {
      window <- min(as.integer(window), length(series))
      linear_slope(
        tail(series, window),
        trading_days_per_year = trading_days_per_year
      )
    },
    numeric(1)
  )

  valid <- is.finite(slopes) & is.finite(weights) & weights > 0

  if (!any(valid)) {
    return(NA_real_)
  }

  sum(slopes[valid] * weights[valid]) / sum(weights[valid])
}



build_state_transition_envelope <- function(
    normalized,
    future_steps,
    probability = 0.975,
    recent_window = 2500L
) {
  state_names <- c("zeta_mobius", "log_volatility")
  state <- normalized[, state_names, drop = FALSE]

  if (nrow(state) > recent_window) {
    state <- tail(state, as.integer(recent_window))
  }

  horizons <- 0:as.integer(future_steps)
  envelope <- matrix(
    0,
    nrow = length(horizons),
    ncol = length(state_names),
    dimnames = list(as.character(horizons), state_names)
  )

  probability <- min(max(as.numeric(probability), 0.50), 0.999)

  for (horizon in horizons[-1L]) {
    if (nrow(state) - horizon < 20L) {
      envelope[horizon + 1L, ] <- envelope[horizon, ]
      next
    }

    changes <-
      state[(horizon + 1L):nrow(state), , drop = FALSE] -
      state[1L:(nrow(state) - horizon), , drop = FALSE]

    envelope[horizon + 1L, ] <- apply(
      abs(changes),
      2L,
      stats::quantile,
      probs = probability,
      na.rm = TRUE,
      names = FALSE,
      type = 8
    )
  }

  # A longer forecast horizon should never receive a smaller admissible
  # historical transition envelope merely because of sampling noise.
  for (column in seq_len(ncol(envelope))) {
    envelope[, column] <- cummax(envelope[, column])
  }

  envelope
}


build_market_state <- function(prices, config) {
  log_price_all <- log(prices$price)
  returns <- diff(log_price_all)
  dates <- prices$date[-1L]
  log_price <- log_price_all[-1L]

  zm_weights <- make_zm_weights(
    lag_depth = config$lag_depth,
    exponent_s = config$exponent_s
  )

  zm <- rolling_zeta_mobius(returns, zm_weights)
  daily_vol <- ewma_volatility(
    returns = returns,
    half_life = config$volatility_half_life
  )

  raw <- cbind(
    log_price = log_price,
    zeta_mobius = zm,
    log_volatility = log(pmax(daily_vol, 1e-12))
  )

  valid <- apply(raw, 1L, function(row) all(is.finite(row)))
  raw <- raw[valid, , drop = FALSE]
  state_dates <- dates[valid]

  if (nrow(raw) < 250L) {
    stop("Too few complete state observations after the Zeta-Mobius transform.")
  }

  normalization_indices <- tail(
    seq_len(nrow(raw)),
    min(nrow(raw), as.integer(config$normalization_window))
  )

  scaling <- t(vapply(
    seq_len(ncol(raw)),
    function(column) {
      robust_center_scale(raw[normalization_indices, column])
    },
    numeric(2)
  ))

  rownames(scaling) <- colnames(raw)

  normalized <- raw

  for (column in seq_len(ncol(raw))) {
    normalized[, column] <-
      (raw[, column] - scaling[column, "center"]) /
      scaling[column, "scale"]
  }

  raw_price_trend <- estimate_current_trend(
    series = raw[, "log_price"],
    windows = config$trend_windows,
    weights = config$trend_weights,
    trading_days_per_year = config$trading_days_per_year
  )

  normalized_state_trends <- vapply(
    seq_len(ncol(normalized)),
    function(column) {
      estimate_current_trend(
        series = normalized[, column],
        windows = config$trend_windows,
        weights = config$trend_weights,
        trading_days_per_year = config$trading_days_per_year
      )
    },
    numeric(1)
  )

  names(normalized_state_trends) <- colnames(normalized)

  state_transition_envelope <- build_state_transition_envelope(
    normalized = normalized,
    future_steps = config$future_steps,
    probability = config$transition_envelope_quantile,
    recent_window = config$feature_window
  )

  list(
    dates = state_dates,
    raw = raw,
    normalized = normalized,
    scaling = scaling,
    zm_weights = zm_weights,
    current_price = tail(prices$price, 1L),
    current_raw_state = raw[nrow(raw), ],
    current_normalized_state = normalized[nrow(normalized), ],
    current_price_trend = raw_price_trend,
    current_normalized_trends = normalized_state_trends,
    state_transition_envelope = state_transition_envelope
  )
}


# =============================================================================
# 3. Section 5.2 Wiener polynomial-forcing expectation
# =============================================================================

make_even_degrees <- function(polynomial_degree) {
  polynomial_degree <- as.integer(polynomial_degree)

  if (polynomial_degree < 2L || polynomial_degree %% 2L != 0L) {
    stop("polynomial_degree must be an even integer of at least 2.")
  }

  seq.int(2L, polynomial_degree, by = 2L)
}


wiener_Jq <- function(time, lambda, q) {
  time <- as.numeric(time)
  q <- as.integer(q)

  if (any(!is.finite(time)) || any(time < 0)) {
    stop("time must be finite and non-negative.")
  }

  if (!is.finite(lambda) || lambda <= 0) {
    stop("lambda must be positive.")
  }

  if (q < 0L) {
    stop("q must be non-negative.")
  }

  # J_0(t) = (1 - exp(-lambda t))/lambda
  result <- -expm1(-lambda * time) / lambda

  # Recursion:
  # J_q(t) = t^q/lambda - q J_(q-1)(t)/lambda
  if (q >= 1L) {
    for (order in seq_len(q)) {
      result <- time^order / lambda -
        order * result / lambda
    }
  }

  result[abs(result) < 1e-14] <- 0
  result
}


section52_expected_path <- function(time, x0, mu, lambda, b_even) {
  time <- as.numeric(time)

  expected <-
    exp(-lambda * time) * x0 +
    (1 - exp(-lambda * time)) * mu

  if (length(b_even) > 0L) {
    for (degree_name in names(b_even)) {
      degree <- as.integer(degree_name)
      q <- degree / 2L

      expected <- expected +
        unname(b_even[[degree_name]]) *
        wiener_Jq(time, lambda, q)
    }
  }

  expected
}


section52_conditioned_path <- function(
    future_time,
    conditioning_time,
    observed_current,
    x0,
    mu,
    lambda,
    b_even
) {
  unconditional_future <- section52_expected_path(
    time = future_time,
    x0 = x0,
    mu = mu,
    lambda = lambda,
    b_even = b_even
  )

  unconditional_current <- section52_expected_path(
    time = conditioning_time,
    x0 = x0,
    mu = mu,
    lambda = lambda,
    b_even = b_even
  )

  # Exact endpoint conditioning for the linear resolvent:
  #
  # m_cond(t) = m(t) + exp[-lambda(t-T)] [x_T - m(T)].
  #
  # This passes exactly through the observed current state while preserving
  # the fitted polynomial forcing after T.
  unconditional_future +
    exp(-lambda * (future_time - conditioning_time)) *
    (observed_current - unconditional_current)
}


section52_conditioned_derivative <- function(
    conditioning_time,
    observed_current,
    mu,
    lambda,
    b_even
) {
  forcing_mean <- 0

  if (length(b_even) > 0L) {
    for (degree_name in names(b_even)) {
      degree <- as.integer(degree_name)
      q <- degree / 2L
      forcing_mean <- forcing_mean +
        unname(b_even[[degree_name]]) * conditioning_time^q
    }
  }

  # From m'(t) + lambda(m(t)-mu) = sum_q b_(2q) t^q.
  -lambda * (observed_current - mu) + forcing_mean
}


# =============================================================================
# 4. Current-ending weighted calibration
# =============================================================================

weighted_ridge <- function(X, y, weights, ridge, penalties) {
  X <- as.matrix(X)
  y <- as.numeric(y)
  weights <- as.numeric(weights)
  penalties <- as.numeric(penalties)

  if (nrow(X) != length(y) ||
      length(y) != length(weights) ||
      ncol(X) != length(penalties)) {
    return(NULL)
  }

  if (any(!is.finite(X)) ||
      any(!is.finite(y)) ||
      any(!is.finite(weights)) ||
      any(weights <= 0) ||
      any(!is.finite(penalties)) ||
      any(penalties < 0)) {
    return(NULL)
  }

  sqrt_weights <- sqrt(weights)
  weighted_X <- X * sqrt_weights
  weighted_y <- y * sqrt_weights

  column_scale <- sqrt(colSums(weighted_X^2) / sum(weights))
  column_scale[
    !is.finite(column_scale) |
      column_scale < 1e-12
  ] <- 1

  standardized_X <- sweep(
    weighted_X,
    2L,
    column_scale,
    "/"
  )

  lhs <-
    crossprod(standardized_X) +
    ridge * diag(penalties, ncol(standardized_X))

  rhs <- crossprod(standardized_X, weighted_y)

  beta_scaled <- tryCatch(
    solve(lhs, rhs),
    error = function(e) {
      tryCatch(
        qr.solve(lhs, rhs),
        error = function(e2) NULL
      )
    }
  )

  if (is.null(beta_scaled) || any(!is.finite(beta_scaled))) {
    return(NULL)
  }

  beta <- as.numeric(beta_scaled) / column_scale
  fitted <- as.numeric(X %*% beta)

  list(
    beta = beta,
    fitted = fitted,
    penalty = ridge * sum(
      penalties * as.numeric(beta_scaled)^2
    )
  )
}


fit_current_mode <- function(
    state_series,
    window_length,
    trading_days_per_year,
    even_degrees,
    lambda_grid,
    ridge,
    recency_decay,
    mu_penalty_multiplier,
    higher_order_penalty
) {
  end_index <- length(state_series)
  start_index <- end_index - window_length

  if (start_index < 1L) {
    return(NULL)
  }

  x0 <- state_series[start_index]
  observed <- state_series[
    seq.int(start_index + 1L, end_index)
  ]

  if (!is.finite(x0) || any(!is.finite(observed))) {
    return(NULL)
  }

  elapsed_time <- seq_len(window_length) / trading_days_per_year
  conditioning_time <- window_length / trading_days_per_year

  # Largest weight at the present. At the beginning of the calibration
  # window, weight = exp(-recency_decay); at today, weight = 1.
  relative_age <- (conditioning_time - elapsed_time) /
    max(conditioning_time, 1e-12)

  observation_weights <- exp(-recency_decay * relative_age)

  best <- NULL

  for (lambda in lambda_grid) {
    decay <- exp(-lambda * elapsed_time)
    deterministic <- decay * x0

    design <- matrix(
      NA_real_,
      nrow = window_length,
      ncol = 1L + length(even_degrees)
    )

    design[, 1L] <- 1 - decay

    if (length(even_degrees) > 0L) {
      for (column in seq_along(even_degrees)) {
        degree <- even_degrees[column]
        q <- degree / 2L

        design[, column + 1L] <-
          wiener_Jq(elapsed_time, lambda, q)
      }
    }

    penalties <- c(
      mu_penalty_multiplier,
      vapply(
        even_degrees,
        function(degree) {
          higher_order_penalty^(degree / 2L - 1L)
        },
        numeric(1)
      )
    )

    fit <- weighted_ridge(
      X = design,
      y = observed - deterministic,
      weights = observation_weights,
      ridge = ridge,
      penalties = penalties
    )

    if (is.null(fit)) {
      next
    }

    fitted_path <- deterministic + fit$fitted
    residual <- observed - fitted_path

    weighted_sse <- sum(
      observation_weights * residual^2
    )

    rmse <- sqrt(
      weighted_sse / sum(observation_weights)
    )

    objective <- weighted_sse + fit$penalty

    if (!is.finite(rmse) || !is.finite(objective)) {
      next
    }

    b_even <- fit$beta[-1L]
    names(b_even) <- as.character(even_degrees)

    current_state <- tail(observed, 1L)

    conditioned_derivative <- section52_conditioned_derivative(
      conditioning_time = conditioning_time,
      observed_current = current_state,
      mu = fit$beta[1L],
      lambda = lambda,
      b_even = b_even
    )

    if (!is.finite(conditioned_derivative)) {
      next
    }

    candidate <- list(
      x0 = x0,
      current_state = current_state,
      mu = fit$beta[1L],
      lambda = lambda,
      b_even = b_even,
      rmse = rmse,
      objective = objective,
      fitted_path = fitted_path,
      conditioning_time = conditioning_time,
      conditioned_derivative = conditioned_derivative
    )

    if (is.null(best) || candidate$objective < best$objective) {
      best <- candidate
    }
  }

  best
}


fit_current_model <- function(
    market_state,
    window_length,
    ridge,
    recency_decay,
    config,
    lambda_grid
) {
  state <- market_state$normalized
  even_degrees <- make_even_degrees(config$polynomial_degree)

  if (window_length >= nrow(state)) {
    return(NULL)
  }

  modes <- vector("list", ncol(state))

  for (mode in seq_len(ncol(state))) {
    modes[[mode]] <- fit_current_mode(
      state_series = state[, mode],
      window_length = window_length,
      trading_days_per_year = config$trading_days_per_year,
      even_degrees = even_degrees,
      lambda_grid = lambda_grid,
      ridge = ridge,
      recency_decay = recency_decay,
      mu_penalty_multiplier = config$mu_penalty_multiplier,
      higher_order_penalty = config$higher_order_penalty
    )

    if (is.null(modes[[mode]])) {
      return(NULL)
    }
  }

  target_derivatives <- market_state$current_normalized_trends
  fitted_derivatives <- vapply(
    modes,
    function(mode_fit) mode_fit$conditioned_derivative,
    numeric(1)
  )
  names(fitted_derivatives) <- colnames(state)

  derivative_scale <- pmax(
    abs(target_derivatives),
    c(0.20, 0.35, 0.20)
  )

  derivative_error <- abs(
    fitted_derivatives - target_derivatives
  ) / derivative_scale

  mode_weights <- c(
    log_price = 3.0,
    zeta_mobius = 1.5,
    log_volatility = 1.5
  )

  trend_mismatch <- weighted.mean(
    derivative_error,
    w = mode_weights
  )

  price_derivative_raw <-
    fitted_derivatives["log_price"] *
    market_state$scaling["log_price", "scale"]

  current_trend <- market_state$current_price_trend

  strong_trend <-
    is.finite(current_trend) &&
    abs(current_trend) >= config$strong_trend_threshold

  initial_trend_consistent <-
    !strong_trend ||
    !isTRUE(config$require_initial_trend_consistency) ||
    (
      is.finite(price_derivative_raw) &&
      sign(price_derivative_raw) == sign(current_trend)
    )

  fit_rmse <- weighted.mean(
    vapply(modes, function(mode_fit) mode_fit$rmse, numeric(1)),
    w = mode_weights
  )

  score <-
    fit_rmse +
    config$trend_mismatch_weight * trend_mismatch

  list(
    window_length = window_length,
    ridge = ridge,
    recency_decay = recency_decay,
    modes = modes,
    fit_rmse = fit_rmse,
    trend_mismatch = trend_mismatch,
    score = score,
    current_price_derivative = price_derivative_raw,
    current_trend = current_trend,
    strong_trend = strong_trend,
    initial_trend_consistent = initial_trend_consistent
  )
}


# =============================================================================
# 5. Projection, stability checks, and deterministic ensemble
# =============================================================================

project_current_model <- function(model, market_state, config) {
  horizons <- 0:config$future_steps
  future_offset <- horizons / config$trading_days_per_year

  state_path <- matrix(
    NA_real_,
    nrow = length(horizons),
    ncol = length(model$modes)
  )

  current_state <- market_state$current_normalized_state

  for (mode in seq_along(model$modes)) {
    fitted <- model$modes[[mode]]
    absolute_future_time <-
      fitted$conditioning_time + future_offset

    state_path[, mode] <- section52_conditioned_path(
      future_time = absolute_future_time,
      conditioning_time = fitted$conditioning_time,
      observed_current = current_state[mode],
      x0 = fitted$x0,
      mu = fitted$mu,
      lambda = fitted$lambda,
      b_even = fitted$b_even
    )
  }

  state_path[1L, ] <- current_state

  if (any(!is.finite(state_path)) ||
      max(abs(state_path)) > config$max_standardized_state) {
    return(NULL)
  }

  # Compare projected Zeta-Mobius and log-volatility changes with the
  # empirical distribution of historical h-day changes in the same
  # normalized coordinates.
  projected_state_change <- abs(
    sweep(
      state_path[, c(2L, 3L), drop = FALSE],
      2L,
      current_state[c(2L, 3L)],
      "-"
    )
  )

  transition_envelope <- market_state$state_transition_envelope
  transition_floor <- matrix(
    rep(
      as.numeric(config$transition_envelope_floor[
        c("zeta_mobius", "log_volatility")
      ]),
      each = nrow(transition_envelope)
    ),
    nrow = nrow(transition_envelope),
    ncol = 2L
  )

  effective_envelope <- pmax(transition_envelope, transition_floor)
  transition_ratio <- projected_state_change / effective_envelope
  transition_ratio[1L, ] <- 0

  maximum_transition_ratio <- max(transition_ratio, na.rm = TRUE)

  if (!is.finite(maximum_transition_ratio) ||
      maximum_transition_ratio >
      config$transition_envelope_hard_multiplier) {
    return(NULL)
  }

  excess_transition <- pmax(
    transition_ratio - config$transition_envelope_soft_multiplier,
    0
  )

  horizon_weights <- sqrt(horizons / max(config$future_steps, 1L))
  horizon_weights[1L] <- 0
  if (sum(horizon_weights) <= 0) horizon_weights[] <- 1

  state_transition_penalty <- weighted.mean(
    rowMeans(excess_transition^2),
    w = horizon_weights
  )

  scaling <- market_state$scaling

  raw_log_price <-
    scaling["log_price", "center"] +
    scaling["log_price", "scale"] *
    state_path[, 1L]

  raw_zm <-
    scaling["zeta_mobius", "center"] +
    scaling["zeta_mobius", "scale"] *
    state_path[, 2L]

  raw_log_volatility <-
    scaling["log_volatility", "center"] +
    scaling["log_volatility", "scale"] *
    state_path[, 3L]

  current_log_price <- market_state$current_raw_state["log_price"]
  log_price_move <- raw_log_price - current_log_price

  if (max(abs(log_price_move)) >
      config$max_absolute_log_price_move) {
    return(NULL)
  }

  price <- exp(raw_log_price)
  annualized_volatility <-
    exp(raw_log_volatility) *
    sqrt(config$trading_days_per_year)

  if (any(!is.finite(price)) ||
      any(price <= 0) ||
      any(!is.finite(raw_zm)) ||
      any(!is.finite(annualized_volatility)) ||
      any(annualized_volatility <= 0)) {
    return(NULL)
  }

  # Exact common observed origin.
  price[1L] <- market_state$current_price
  raw_zm[1L] <-
    market_state$current_raw_state["zeta_mobius"]
  annualized_volatility[1L] <-
    exp(market_state$current_raw_state["log_volatility"]) *
    sqrt(config$trading_days_per_year)

  terminal_log_move <- tail(log_price_move, 1L)

  terminal_direction <- if (
    terminal_log_move > config$direction_tolerance %||% 0.0025
  ) {
    "higher"
  } else if (
    terminal_log_move < -(config$direction_tolerance %||% 0.0025)
  ) {
    "lower"
  } else {
    "flat"
  }

  list(
    model = model,
    horizons = horizons,
    state_path = state_path,
    price = price,
    zeta_mobius = raw_zm,
    annualized_volatility = annualized_volatility,
    log_price_move = log_price_move,
    terminal_log_move = terminal_log_move,
    terminal_return = exp(terminal_log_move) - 1,
    terminal_direction = terminal_direction,
    state_transition_penalty = state_transition_penalty,
    maximum_transition_ratio = maximum_transition_ratio,
    score = model$score +
      config$transition_extrapolation_penalty_weight *
      state_transition_penalty
  )
}


`%||%` <- function(x, y) {
  if (is.null(x) || length(x) == 0L || !is.finite(x[1L])) {
    y
  } else {
    x
  }
}


candidate_descriptor <- function(candidate) {
  n <- nrow(candidate$state_path)
  locations <- unique(
    pmax(
      1L,
      pmin(
        n,
        round(c(0.20, 0.40, 0.60, 0.80, 1.00) * n)
      )
    )
  )

  c(
    as.numeric(
      t(candidate$state_path[locations, , drop = FALSE])
    ),
    candidate$terminal_log_move,
    candidate$model$current_price_derivative,
    candidate$model$window_length / 252
  )
}


select_diverse_current_candidates <- function(
    candidates,
    n_select,
    pool_multiple,
    score_tradeoff
) {
  if (length(candidates) < n_select) {
    stop(
      "Only ", length(candidates),
      " stable current-conditioned candidates are available; ",
      n_select, " are required."
    )
  }

  scores <- vapply(
    candidates,
    function(candidate) candidate$score,
    numeric(1)
  )

  score_order <- order(scores)
  pool_size <- min(
    length(candidates),
    max(
      n_select,
      ceiling(pool_multiple * n_select)
    )
  )

  pool <- candidates[score_order[seq_len(pool_size)]]
  pool_scores <- scores[score_order[seq_len(pool_size)]]

  descriptors <- do.call(
    rbind,
    lapply(pool, candidate_descriptor)
  )

  descriptor_center <- colMeans(descriptors)
  descriptor_scale <- apply(descriptors, 2L, stats::sd)

  descriptor_scale[
    !is.finite(descriptor_scale) |
      descriptor_scale < 1e-10
  ] <- 1

  descriptors <- sweep(
    descriptors,
    2L,
    descriptor_center,
    "-"
  )

  descriptors <- sweep(
    descriptors,
    2L,
    descriptor_scale,
    "/"
  )

  score_scale <- stats::mad(pool_scores)

  if (!is.finite(score_scale) || score_scale < 1e-12) {
    score_scale <- stats::sd(pool_scores)
  }

  if (!is.finite(score_scale) || score_scale < 1e-12) {
    score_scale <- 1
  }

  normalized_scores <-
    (pool_scores - min(pool_scores)) /
    score_scale

  selected <- 1L

  while (length(selected) < n_select) {
    eligible <- setdiff(seq_len(pool_size), selected)

    minimum_distance <- vapply(
      eligible,
      function(index) {
        delta <- sweep(
          descriptors[selected, , drop = FALSE],
          2L,
          descriptors[index, ],
          "-"
        )

        min(sqrt(rowSums(delta^2)))
      },
      numeric(1)
    )

    utility <-
      minimum_distance -
      score_tradeoff * normalized_scores[eligible]

    selected <- c(
      selected,
      eligible[which.max(utility)]
    )
  }

  pool[selected]
}



# =============================================================================
# 6. Current-conditioned probability ensemble
# =============================================================================

clamp <- function(x, lower = 0, upper = 1) {
  pmin(pmax(x, lower), upper)
}

safe_mad <- function(x, fallback = 1) {
  x <- as.numeric(x)
  x <- x[is.finite(x)]
  if (length(x) < 2L) return(fallback)
  value <- stats::mad(x, constant = 1.4826)
  if (!is.finite(value) || value < 1e-12) value <- stats::sd(x)
  if (!is.finite(value) || value < 1e-12) value <- fallback
  value
}

softmax_log_weights <- function(log_weight, temperature = 1) {
  log_weight <- as.numeric(log_weight)
  temperature <- max(as.numeric(temperature), 1e-8)
  finite <- is.finite(log_weight)
  if (!any(finite)) return(rep(1 / length(log_weight), length(log_weight)))
  floor_value <- min(log_weight[finite]) - 50
  log_weight[!finite] <- floor_value
  adjusted <- log_weight / temperature
  adjusted <- adjusted - max(adjusted)
  weight <- exp(adjusted)
  total <- sum(weight)
  if (!is.finite(total) || total <= 0) {
    return(rep(1 / length(weight), length(weight)))
  }
  weight / total
}

weighted_mean_safe <- function(x, weight) {
  x <- as.numeric(x)
  weight <- as.numeric(weight)
  valid <- is.finite(x) & is.finite(weight) & weight > 0
  if (!any(valid)) return(NA_real_)
  sum(x[valid] * weight[valid]) / sum(weight[valid])
}

weighted_variance <- function(x, weight) {
  mean_value <- weighted_mean_safe(x, weight)
  if (!is.finite(mean_value)) return(NA_real_)
  valid <- is.finite(x) & is.finite(weight) & weight > 0
  sum(weight[valid] * (x[valid] - mean_value)^2) / sum(weight[valid])
}

weighted_quantile <- function(x, weight, probabilities) {
  x <- as.numeric(x)
  weight <- as.numeric(weight)
  probabilities <- clamp(as.numeric(probabilities), 0, 1)
  valid <- is.finite(x) & is.finite(weight) & weight > 0
  if (!any(valid)) return(rep(NA_real_, length(probabilities)))
  x <- x[valid]
  weight <- weight[valid]
  ordering <- order(x)
  x <- x[ordering]
  weight <- weight[ordering]
  cumulative <- cumsum(weight) / sum(weight)
  vapply(
    probabilities,
    function(probability) {
      index <- which(cumulative >= probability)[1L]
      if (!is.finite(index)) tail(x, 1L) else x[index]
    },
    numeric(1)
  )
}

weighted_expected_shortfall <- function(x, weight, probability = 0.10) {
  threshold <- weighted_quantile(x, weight, probability)[1L]
  valid <- is.finite(x) & is.finite(weight) & weight > 0 & x <= threshold
  if (!any(valid)) return(threshold)
  weighted_mean_safe(x[valid], weight[valid])
}


weighted_path_center <- function(path_matrix, weights) {
  path_matrix <- as.matrix(path_matrix)
  weights <- as.numeric(weights)
  weights <- weights / sum(weights)

  as.numeric(crossprod(weights, path_matrix))
}


weighted_path_scale <- function(path_matrix, weights, floor_value = 1e-6) {
  path_matrix <- as.matrix(path_matrix)
  center <- weighted_path_center(path_matrix, weights)

  scale <- vapply(
    seq_len(ncol(path_matrix)),
    function(column) {
      value <- sqrt(weighted_variance(path_matrix[, column], weights))
      if (!is.finite(value) || value < floor_value) floor_value else value
    },
    numeric(1)
  )

  scale
}


select_coherent_state_band <- function(
    paths,
    weights,
    clustering,
    config
) {
  if (isTRUE(config$state_band_use_dominant_cluster)) {
    members <- which(clustering$cluster == 1L)
    cluster <- 1L
  } else {
    members <- seq_along(weights)
    cluster <- NA_integer_
  }

  if (length(members) == 0L) {
    members <- seq_along(weights)
    cluster <- NA_integer_
  }

  member_weights <- as.numeric(weights[members])
  member_weights <- member_weights / sum(member_weights)

  log_volatility_paths <- log(
    pmax(paths$volatility[members, , drop = FALSE], 1e-12)
  )
  zeta_paths <- paths$zeta_mobius[members, , drop = FALSE]

  center_log_volatility <- weighted_path_center(
    log_volatility_paths,
    member_weights
  )
  center_zeta <- weighted_path_center(
    zeta_paths,
    member_weights
  )

  scale_log_volatility <- weighted_path_scale(
    log_volatility_paths,
    member_weights,
    floor_value = 1e-4
  )
  scale_zeta <- weighted_path_scale(
    zeta_paths,
    member_weights,
    floor_value = 1e-5
  )

  standardized_log_volatility <- sweep(
    sweep(log_volatility_paths, 2L, center_log_volatility, "-"),
    2L,
    scale_log_volatility,
    "/"
  )

  standardized_zeta <- sweep(
    sweep(zeta_paths, 2L, center_zeta, "-"),
    2L,
    scale_zeta,
    "/"
  )

  n_horizons <- ncol(log_volatility_paths)
  horizon_weights <- sqrt(seq(0, 1, length.out = n_horizons))
  horizon_weights[1L] <- 0
  if (sum(horizon_weights) <= 0) horizon_weights[] <- 1
  horizon_weights <- horizon_weights / sum(horizon_weights)

  centrality_distance <- vapply(
    seq_along(members),
    function(row) {
      volatility_component <- sum(
        horizon_weights * standardized_log_volatility[row, ]^2
      )
      zeta_component <- sum(
        horizon_weights * standardized_zeta[row, ]^2
      )

      sqrt(
        config$state_band_volatility_weight * volatility_component +
          config$state_band_zeta_weight * zeta_component
      )
    },
    numeric(1)
  )

  # Greedy minimum-volume trajectory tube:
  # begin with the highest utility central path, then add the path that
  # contributes the most posterior mass per unit increase in the joint
  # volatility/Zeta-Mobius envelope.
  starting_utility <- centrality_distance +
    config$state_band_probability_penalty *
    (-log(pmax(member_weights, 1e-15)))

  selected_local <- which.min(starting_utility)
  selected_mass <- member_weights[selected_local]

  standardized_width <- function(selected) {
    volatility_width <- apply(
      standardized_log_volatility[selected, , drop = FALSE],
      2L,
      function(x) max(x) - min(x)
    )
    zeta_width <- apply(
      standardized_zeta[selected, , drop = FALSE],
      2L,
      function(x) max(x) - min(x)
    )

    sum(
      horizon_weights *
        (
          config$state_band_volatility_weight * volatility_width +
            config$state_band_zeta_weight * zeta_width
        )
    )
  }

  current_width <- standardized_width(selected_local)
  required_count <- min(
    as.integer(config$state_band_minimum_candidates),
    length(members)
  )

  while (
    (selected_mass < config$state_band_mass ||
       length(selected_local) < required_count) &&
      length(selected_local) < length(members)
  ) {
    available <- setdiff(seq_along(members), selected_local)

    addition_score <- vapply(
      available,
      function(candidate) {
        proposed <- c(selected_local, candidate)
        new_width <- standardized_width(proposed)
        width_increase <- max(new_width - current_width, 0)

        probability_cost <- member_weights[candidate]
        centrality_cost <- centrality_distance[candidate]

        width_increase / max(probability_cost, 1e-15) +
          config$state_band_probability_penalty * centrality_cost
      },
      numeric(1)
    )

    chosen <- available[which.min(addition_score)]
    selected_local <- c(selected_local, chosen)
    selected_mass <- sum(member_weights[selected_local])
    current_width <- standardized_width(selected_local)
  }

  selected_members <- members[selected_local]
  selected_weights <- member_weights[selected_local]
  selected_weights <- selected_weights / sum(selected_weights)

  list(
    members = selected_members,
    weights = selected_weights,
    cluster = cluster,
    target_mass = config$state_band_mass,
    achieved_mass = selected_mass,
    candidate_count = length(selected_members),
    selection_method = "fixed coherent minimum-volume trajectory tube"
  )
}

fit_all_current_conditioned_candidates <- function(market_state, config) {
  n_state <- nrow(market_state$normalized)
  minimum_window <- max(
    as.integer(config$minimum_window),
    as.integer(config$lag_depth) + 20L
  )
  maximum_window <- min(as.integer(config$maximum_window), n_state - 2L)

  if (maximum_window <= minimum_window) {
    stop(
      "Insufficient data for the requested current-conditioned calibration windows. ",
      "Available complete states: ", n_state, "."
    )
  }

  window_grid <- unique(as.integer(round(seq(
    minimum_window,
    maximum_window,
    length.out = config$window_grid_size
  ))))

  lambda_grid <- exp(seq(
    log(config$lambda_grid_min),
    log(config$lambda_grid_max),
    length.out = config$lambda_grid_size
  ))

  calibration_grid <- expand.grid(
    window_length = window_grid,
    ridge = config$ridge_grid,
    recency_decay = config$recency_decay_grid,
    KEEP.OUT.ATTRS = FALSE,
    stringsAsFactors = FALSE
  )

  message(
    "Fitting ", nrow(calibration_grid),
    " current-conditioned Section 5.2 specifications using ",
    config$parallel_cores, " core(s) ..."
  )

  fit_specification <- function(row_index) {
    specification <- calibration_grid[row_index, , drop = FALSE]
    model <- fit_current_model(
      market_state = market_state,
      window_length = as.integer(specification$window_length),
      ridge = as.numeric(specification$ridge),
      recency_decay = as.numeric(specification$recency_decay),
      config = config,
      lambda_grid = lambda_grid
    )

    if (is.null(model) || !isTRUE(model$initial_trend_consistent)) return(NULL)

    candidate <- project_current_model(
      model = model,
      market_state = market_state,
      config = config
    )
    if (is.null(candidate)) return(NULL)

    terminal_consistent <-
      !isTRUE(config$require_terminal_trend_consistency) ||
      !isTRUE(model$strong_trend) ||
      sign(candidate$terminal_log_move) == sign(model$current_trend)

    if (!terminal_consistent) return(NULL)

    candidate$specification_id <- row_index
    candidate
  }

  if (.Platform$OS.type != "windows" && config$parallel_cores > 1L) {
    candidates <- parallel::mclapply(
      seq_len(nrow(calibration_grid)),
      fit_specification,
      mc.cores = config$parallel_cores,
      mc.preschedule = TRUE
    )
  } else {
    candidates <- lapply(seq_len(nrow(calibration_grid)), fit_specification)
  }

  candidates <- Filter(Negate(is.null), candidates)

  if (length(candidates) < config$minimum_probability_candidates) {
    trend_text <- if (is.finite(market_state$current_price_trend)) {
      paste0(
        formatC(100 * market_state$current_price_trend, format = "f", digits = 2),
        "% annualized log-price slope"
      )
    } else {
      "unavailable trend estimate"
    }

    stop(
      "Only ", length(candidates),
      " stable current-conditioned candidates satisfied the configured direction constraints; ",
      config$minimum_probability_candidates, " are required. Current trend: ",
      trend_text,
      ". Increase the calibration grid or relax a documented constraint. ",
      "Opposite-direction historical regimes are not substituted silently."
    )
  }

  candidates
}

assemble_probability_paths <- function(candidates, config) {
  n_candidates <- length(candidates)
  n_steps <- config$future_steps + 1L
  price <- matrix(NA_real_, n_candidates, n_steps)
  zeta_mobius <- matrix(NA_real_, n_candidates, n_steps)
  volatility <- matrix(NA_real_, n_candidates, n_steps)
  normalized_state <- array(NA_real_, dim = c(n_candidates, n_steps, 3L))

  for (candidate in seq_len(n_candidates)) {
    price[candidate, ] <- candidates[[candidate]]$price
    zeta_mobius[candidate, ] <- candidates[[candidate]]$zeta_mobius
    volatility[candidate, ] <- candidates[[candidate]]$annualized_volatility
    normalized_state[candidate, , ] <- candidates[[candidate]]$state_path
  }

  list(
    horizons = 0:config$future_steps,
    price = price,
    zeta_mobius = zeta_mobius,
    volatility = volatility,
    normalized_state = normalized_state
  )
}

calculate_current_candidate_weights <- function(candidates, config) {
  score <- vapply(candidates, function(candidate) candidate$score, numeric(1))
  fit_rmse <- vapply(candidates, function(candidate) candidate$model$fit_rmse, numeric(1))
  trend_mismatch <- vapply(
    candidates,
    function(candidate) candidate$model$trend_mismatch,
    numeric(1)
  )
  window_length <- vapply(
    candidates,
    function(candidate) candidate$model$window_length,
    numeric(1)
  )
  ridge <- vapply(candidates, function(candidate) candidate$model$ridge, numeric(1))
  recency_decay <- vapply(
    candidates,
    function(candidate) candidate$model$recency_decay,
    numeric(1)
  )
  initial_derivative <- vapply(
    candidates,
    function(candidate) candidate$model$current_price_derivative,
    numeric(1)
  )
  terminal_return <- vapply(candidates, function(candidate) candidate$terminal_return, numeric(1))
  terminal_price <- vapply(
    candidates,
    function(candidate) tail(candidate$price, 1L),
    numeric(1)
  )
  state_transition_penalty <- vapply(
    candidates,
    function(candidate) candidate$state_transition_penalty,
    numeric(1)
  )
  maximum_transition_ratio <- vapply(
    candidates,
    function(candidate) candidate$maximum_transition_ratio,
    numeric(1)
  )

  score_scale <- safe_mad(score, fallback = max(stats::median(score), 1e-3))
  evidence_loss <- pmax((score - min(score)) / score_scale, 0)

  median_window <- stats::median(window_length)
  median_ridge <- stats::median(ridge)
  weak_prior_loss <-
    config$weak_window_prior * abs(log(window_length / median_window)) +
    config$weak_ridge_prior * abs(log(ridge / median_ridge))

  log_weight <-
    -config$score_weight_power * evidence_loss -
    weak_prior_loss

  probability_weight <- softmax_log_weights(
    log_weight,
    temperature = config$weight_temperature
  )

  diagnostics <- data.frame(
    candidate = seq_along(candidates),
    specification_id = vapply(
      candidates,
      function(candidate) candidate$specification_id,
      integer(1)
    ),
    window_length = window_length,
    ridge = ridge,
    recency_decay = recency_decay,
    score = score,
    fit_rmse = fit_rmse,
    trend_mismatch = trend_mismatch,
    state_transition_penalty = state_transition_penalty,
    maximum_transition_ratio = maximum_transition_ratio,
    evidence_loss = evidence_loss,
    weak_prior_loss = weak_prior_loss,
    log_weight = log_weight,
    probability_weight = probability_weight,
    initial_price_derivative = initial_derivative,
    terminal_return = terminal_return,
    terminal_price = terminal_price,
    terminal_direction = vapply(
      candidates,
      function(candidate) candidate$terminal_direction,
      character(1)
    ),
    stringsAsFactors = FALSE
  )

  list(
    weights = probability_weight,
    diagnostics = diagnostics,
    effective_candidate_count = 1 / sum(probability_weight^2)
  )
}

make_cluster_feature_matrix <- function(paths, current_price, current_zm, current_volatility, config) {
  horizons <- sort(unique(pmin(as.integer(config$cluster_horizons), config$future_steps)))
  horizons <- horizons[horizons > 0L]
  indices <- horizons + 1L
  features <- NULL
  feature_names <- character(0)

  for (column in seq_along(indices)) {
    index <- indices[column]
    horizon <- horizons[column]
    block <- cbind(
      log_price_move = log(paths$price[, index] / current_price),
      zeta_change = paths$zeta_mobius[, index] - current_zm,
      log_volatility_ratio = log(paths$volatility[, index] / current_volatility)
    )
    colnames(block) <- paste0(colnames(block), "_h", horizon)
    features <- cbind(features, block)
    feature_names <- c(feature_names, colnames(block))
  }

  features <- as.matrix(features)
  colnames(features) <- feature_names
  features
}

weighted_standardize_matrix <- function(X, weights) {
  X <- as.matrix(X)
  weights <- as.numeric(weights)
  center <- vapply(seq_len(ncol(X)), function(j) weighted_mean_safe(X[, j], weights), numeric(1))
  scale <- vapply(
    seq_len(ncol(X)),
    function(j) sqrt(max(weighted_variance(X[, j], weights), 1e-12)),
    numeric(1)
  )
  list(
    standardized = sweep(sweep(X, 2L, center, "-"), 2L, scale, "/"),
    center = center,
    scale = scale
  )
}

weighted_kmeans_deterministic <- function(X, weights, centers, max_iterations = 100L) {
  X <- as.matrix(X)
  weights <- as.numeric(weights)
  n <- nrow(X)
  k <- as.integer(centers)

  if (k < 1L || k > n) stop("Invalid number of clusters.")

  center_matrix <- matrix(NA_real_, k, ncol(X))
  first <- which.max(weights)
  selected <- first
  center_matrix[1L, ] <- X[first, ]

  if (k >= 2L) {
    for (cluster in 2L:k) {
      distance_to_selected <- vapply(
        seq_len(n),
        function(i) {
          delta <- sweep(center_matrix[seq_len(cluster - 1L), , drop = FALSE], 2L, X[i, ], "-")
          min(rowSums(delta^2))
        },
        numeric(1)
      )
      distance_to_selected[selected] <- -Inf
      utility <- distance_to_selected * (0.25 + sqrt(weights / max(weights)))
      next_index <- which.max(utility)
      selected <- c(selected, next_index)
      center_matrix[cluster, ] <- X[next_index, ]
    }
  }

  assignment <- rep(NA_integer_, n)

  for (iteration in seq_len(max_iterations)) {
    distance_matrix <- sapply(
      seq_len(k),
      function(cluster) rowSums((X - matrix(center_matrix[cluster, ], n, ncol(X), byrow = TRUE))^2)
    )
    if (k == 1L) distance_matrix <- matrix(distance_matrix, ncol = 1L)
    new_assignment <- max.col(-distance_matrix, ties.method = "first")

    if (identical(new_assignment, assignment)) break
    assignment <- new_assignment

    for (cluster in seq_len(k)) {
      members <- which(assignment == cluster)
      if (length(members) == 0L) {
        nearest_distance <- apply(distance_matrix, 1L, min)
        replacement <- which.max(nearest_distance * weights)
        assignment[replacement] <- cluster
        members <- replacement
      }
      cluster_weights <- weights[members]
      center_matrix[cluster, ] <- colSums(X[members, , drop = FALSE] * cluster_weights) /
        sum(cluster_weights)
    }
  }

  medoid <- vapply(
    seq_len(k),
    function(cluster) {
      members <- which(assignment == cluster)
      distance <- rowSums(
        (X[members, , drop = FALSE] -
           matrix(center_matrix[cluster, ], length(members), ncol(X), byrow = TRUE))^2
      )
      members[which.min(distance)]
    },
    integer(1)
  )

  list(cluster = assignment, centers = center_matrix, medoid = medoid)
}

classify_cluster_name <- function(terminal_return, volatility_change, zeta_change) {
  direction <- if (terminal_return <= -0.15) {
    "Severe downside"
  } else if (terminal_return <= -0.05) {
    "Bearish continuation"
  } else if (terminal_return < -0.01) {
    "Mild downside"
  } else if (terminal_return <= 0.01) {
    "Range-bound"
  } else if (terminal_return < 0.05) {
    "Mild recovery"
  } else if (terminal_return < 0.15) {
    "Bullish recovery"
  } else {
    "Strong upside"
  }

  volatility <- if (volatility_change >= 0.15) {
    "volatility expansion"
  } else if (volatility_change <= -0.15) {
    "volatility compression"
  } else {
    "stable volatility"
  }

  zeta <- if (zeta_change > 0) "ZM improving" else if (zeta_change < 0) "ZM weakening" else "ZM stable"
  paste(direction, volatility, zeta, sep = " · ")
}

cluster_current_trajectories <- function(paths, weights, current_values, config) {
  raw_features <- make_cluster_feature_matrix(
    paths,
    current_price = current_values$price,
    current_zm = current_values$zeta_mobius,
    current_volatility = current_values$volatility,
    config = config
  )
  standardized <- weighted_standardize_matrix(raw_features, weights)
  maximum_clusters <- max(2L, floor(nrow(raw_features) / 4L))
  k <- min(as.integer(config$n_clusters), maximum_clusters, nrow(raw_features))

  clustering <- weighted_kmeans_deterministic(
    X = standardized$standardized,
    weights = weights,
    centers = k
  )

  horizon_index <- config$future_steps + 1L
  cluster_rows <- vector("list", k)

  for (cluster in seq_len(k)) {
    members <- which(clustering$cluster == cluster)
    member_weights <- weights[members]
    member_weights <- member_weights / sum(member_weights)
    terminal_return <- paths$price[members, horizon_index] / current_values$price - 1
    volatility_change <- paths$volatility[members, horizon_index] / current_values$volatility - 1
    zeta_change <- paths$zeta_mobius[members, horizon_index] - current_values$zeta_mobius

    cluster_rows[[cluster]] <- data.frame(
      cluster = cluster,
      probability = sum(weights[members]),
      member_count = length(members),
      expected_terminal_return = weighted_mean_safe(terminal_return, member_weights),
      probability_positive = sum(member_weights[terminal_return > 0]),
      downside_q10 = weighted_quantile(terminal_return, member_weights, 0.10)[1L],
      expected_terminal_volatility = weighted_mean_safe(
        paths$volatility[members, horizon_index],
        member_weights
      ),
      expected_volatility_change = weighted_mean_safe(volatility_change, member_weights),
      expected_zeta_change = weighted_mean_safe(zeta_change, member_weights),
      medoid_candidate = clustering$medoid[cluster],
      stringsAsFactors = FALSE
    )
  }

  cluster_table <- do.call(rbind, cluster_rows)
  cluster_table$regime <- vapply(
    seq_len(nrow(cluster_table)),
    function(row) classify_cluster_name(
      cluster_table$expected_terminal_return[row],
      cluster_table$expected_volatility_change[row],
      cluster_table$expected_zeta_change[row]
    ),
    character(1)
  )

  probability_order <- order(cluster_table$probability, decreasing = TRUE)
  old_to_new <- integer(k)
  old_to_new[probability_order] <- seq_len(k)
  clustering$cluster <- old_to_new[clustering$cluster]
  cluster_table <- cluster_table[probability_order, , drop = FALSE]
  cluster_table$cluster <- seq_len(k)
  cluster_table$display_name <- paste0("Regime ", cluster_table$cluster, " — ", cluster_table$regime)
  rownames(cluster_table) <- NULL

  clustering$medoid <- cluster_table$medoid_candidate
  clustering$centers <- clustering$centers[probability_order, , drop = FALSE]

  list(
    cluster = clustering$cluster,
    centers = clustering$centers,
    medoid = clustering$medoid,
    table = cluster_table,
    raw_features = raw_features,
    feature_center = standardized$center,
    feature_scale = standardized$scale
  )
}

summarize_probability_paths <- function(
    paths,
    weights,
    current_price,
    config,
    state_band
) {
  horizons <- paths$horizons
  rows <- vector("list", length(horizons))

  # These members remain fixed for all horizons. Consequently, the displayed
  # lower and upper paths are envelopes of complete smooth trajectories rather
  # than unrelated pointwise intervals.
  band_members <- state_band$members
  band_weights <- state_band$weights

  for (index in seq_along(horizons)) {
    scenario_return <- paths$price[, index] / current_price - 1
    probability_positive <- sum(weights[scenario_return > 0])

    return_quantiles <- weighted_quantile(
      scenario_return,
      weights,
      c(0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)
    )

    volatility_quantiles <- weighted_quantile(
      paths$volatility[, index],
      weights,
      c(0.10, 0.50, 0.90)
    )

    zeta_quantiles <- weighted_quantile(
      paths$zeta_mobius[, index],
      weights,
      c(0.10, 0.50, 0.90)
    )

    band_volatility <- paths$volatility[band_members, index]
    band_zeta <- paths$zeta_mobius[band_members, index]

    rows[[index]] <- data.frame(
      horizon = horizons[index],
      expected_price = weighted_mean_safe(paths$price[, index], weights),
      expected_return = weighted_mean_safe(scenario_return, weights),
      probability_positive = probability_positive,
      return_q05 = return_quantiles[1L],
      return_q10 = return_quantiles[2L],
      return_q25 = return_quantiles[3L],
      return_q50 = return_quantiles[4L],
      return_q75 = return_quantiles[5L],
      return_q90 = return_quantiles[6L],
      return_q95 = return_quantiles[7L],
      expected_shortfall_10 = weighted_expected_shortfall(
        scenario_return,
        weights,
        config$downside_probability
      ),

      # Full all-regime values remain the inputs to conservative risk controls.
      expected_volatility = weighted_mean_safe(
        paths$volatility[, index],
        weights
      ),
      volatility_q10 = volatility_quantiles[1L],
      volatility_q50 = volatility_quantiles[2L],
      volatility_q90 = volatility_quantiles[3L],
      expected_zeta_mobius = weighted_mean_safe(
        paths$zeta_mobius[, index],
        weights
      ),
      zeta_q10 = zeta_quantiles[1L],
      zeta_q50 = zeta_quantiles[2L],
      zeta_q90 = zeta_quantiles[3L],

      # Coherent fixed-trajectory tube shown in the dashboard.
      dominant_expected_volatility = weighted_mean_safe(
        band_volatility,
        band_weights
      ),
      volatility_band_lower = min(band_volatility, na.rm = TRUE),
      volatility_band_upper = max(band_volatility, na.rm = TRUE),
      dominant_expected_zeta_mobius = weighted_mean_safe(
        band_zeta,
        band_weights
      ),
      zeta_band_lower = min(band_zeta, na.rm = TRUE),
      zeta_band_upper = max(band_zeta, na.rm = TRUE),
      stringsAsFactors = FALSE
    )
  }

  do.call(rbind, rows)
}

summarize_zeta_transition <- function(paths, path_summary, weights, current_zm, market_state, config) {
  horizon <- min(as.integer(config$zeta_transition_horizon), config$future_steps)
  index <- horizon + 1L
  expected_future <- path_summary$expected_zeta_mobius[index]
  change <- expected_future - current_zm
  scale <- market_state$scaling["zeta_mobius", "scale"]
  strength <- abs(change) / max(scale, 1e-12)
  probability_positive <- sum(weights[paths$zeta_mobius[, index] > 0])
  probability_improving <- sum(weights[paths$zeta_mobius[, index] > current_zm])

  label <- if (strength < 0.15) {
    "Structurally stable"
  } else if (current_zm <= 0 && change < 0) {
    "Negative and deteriorating"
  } else if (current_zm <= 0 && change > 0) {
    "Negative but improving"
  } else if (current_zm > 0 && change < 0) {
    "Positive but weakening"
  } else {
    "Positive and strengthening"
  }

  expected_path <- path_summary$expected_zeta_mobius
  crossing <- which(sign(expected_path[-1L]) != sign(current_zm))[1L]
  crossing_horizon <- if (length(crossing) == 0L || !is.finite(crossing)) NA_integer_ else crossing

  list(
    horizon = horizon,
    current = current_zm,
    expected_future = expected_future,
    change = change,
    standardized_strength = strength,
    probability_positive = probability_positive,
    probability_improving = probability_improving,
    crossing_horizon = crossing_horizon,
    label = label
  )
}

binary_entropy_normalized <- function(probability) {
  probability <- clamp(probability, 1e-12, 1 - 1e-12)
  -(probability * log(probability) + (1 - probability) * log(1 - probability)) / log(2)
}

summarize_disagreement <- function(cluster_table, path_summary, paths, weights, effective_candidate_count, config) {
  probabilities <- cluster_table$probability
  probabilities <- probabilities[probabilities > 0]
  entropy <- -sum(probabilities * log(probabilities))
  normalized_entropy <- if (length(probabilities) <= 1L) 0 else entropy / log(length(probabilities))

  terminal_return <- paths$price[, ncol(paths$price)] / paths$price[1L, 1L] - 1
  return_sd <- sqrt(max(weighted_variance(terminal_return, weights), 0))
  dispersion_component <- 1 - exp(-return_sd / 0.10)

  horizon <- min(20L, config$future_steps)
  probability_positive <- path_summary$probability_positive[horizon + 1L]
  direction_component <- binary_entropy_normalized(probability_positive)

  target_effective_count <- min(30, length(weights))
  effective_count_component <- 1 - clamp(effective_candidate_count / target_effective_count)

  score <- 100 * clamp(
    0.40 * normalized_entropy +
      0.30 * dispersion_component +
      0.20 * direction_component +
      0.10 * effective_count_component
  )

  confidence <- if (score < 30) {
    "High"
  } else if (score < 60) {
    "Moderate"
  } else {
    "Low"
  }

  list(
    score = score,
    confidence = confidence,
    cluster_entropy = normalized_entropy,
    terminal_return_sd = return_sd,
    probability_positive = probability_positive,
    effective_regime_count = exp(entropy),
    effective_candidate_count = effective_candidate_count
  )
}

# =============================================================================
# 7. Historical market-manifold diagnostics
# =============================================================================

lag_numeric <- function(x, lag) {
  lag <- as.integer(lag)
  if (lag <= 0L) return(as.numeric(x))
  c(rep(NA_real_, lag), head(as.numeric(x), -lag))
}

rolling_mean_fast <- function(x, window) {
  x <- as.numeric(x)
  window <- as.integer(window)
  out <- rep(NA_real_, length(x))

  if (length(x) < window || window < 1L) {
    return(out)
  }

  finite <- is.finite(x)
  x_clean <- ifelse(finite, x, 0)

  cumulative_sum <- c(0, cumsum(x_clean))
  cumulative_count <- c(0, cumsum(as.integer(finite)))

  indices <- window:length(x)
  window_sum <-
    cumulative_sum[indices + 1L] -
    cumulative_sum[indices - window + 1L]
  window_count <-
    cumulative_count[indices + 1L] -
    cumulative_count[indices - window + 1L]

  valid <- window_count == window
  out[indices[valid]] <- window_sum[valid] / window

  out
}

rolling_sd_fast <- function(x, window) {
  x <- as.numeric(x)
  window <- as.integer(window)
  out <- rep(NA_real_, length(x))

  if (length(x) < window || window < 2L) {
    return(out)
  }

  finite <- is.finite(x)
  x_clean <- ifelse(finite, x, 0)

  cumulative_1 <- c(0, cumsum(x_clean))
  cumulative_2 <- c(0, cumsum(x_clean^2))
  cumulative_count <- c(0, cumsum(as.integer(finite)))

  indices <- window:length(x)

  sum_x <-
    cumulative_1[indices + 1L] -
    cumulative_1[indices - window + 1L]
  sum_x2 <-
    cumulative_2[indices + 1L] -
    cumulative_2[indices - window + 1L]
  window_count <-
    cumulative_count[indices + 1L] -
    cumulative_count[indices - window + 1L]

  valid <- window_count == window
  variance <- rep(NA_real_, length(indices))
  variance[valid] <- pmax(
    (
      sum_x2[valid] -
        sum_x[valid]^2 / window
    ) / (window - 1L),
    0
  )

  out[indices[valid]] <- sqrt(variance[valid])
  out
}

rolling_max_fast <- function(x, window) {
  x <- as.numeric(x)
  window <- as.integer(window)
  out <- rep(NA_real_, length(x))

  if (length(x) < window || window < 1L) {
    return(out)
  }

  for (index in window:length(x)) {
    values <- x[seq.int(index - window + 1L, index)]
    if (all(is.finite(values))) {
      out[index] <- max(values)
    }
  }

  out
}

build_manifold_features <- function(market_state, config) {
  raw <- market_state$raw
  normalized <- market_state$normalized
  price <- exp(raw[, "log_price"])
  returns <- c(NA_real_, diff(log(price)))

  features <- cbind(
    log_price_state = normalized[, "log_price"],
    zeta_mobius_state = normalized[, "zeta_mobius"],
    log_volatility_state = normalized[, "log_volatility"],
    momentum_5 = log(price / lag_numeric(price, 5L)),
    momentum_20 = log(price / lag_numeric(price, 20L)),
    momentum_60 = log(price / lag_numeric(price, 60L)),
    drawdown_63 = price / rolling_max_fast(price, 63L) - 1,
    drawdown_252 = price / rolling_max_fast(price, 252L) - 1,
    mean_return_5 = rolling_mean_fast(returns, 5L),
    mean_return_20 = rolling_mean_fast(returns, 20L),
    realized_volatility_20 = sqrt(config$trading_days_per_year) * rolling_sd_fast(returns, 20L),
    zeta_change_5 = raw[, "zeta_mobius"] - lag_numeric(raw[, "zeta_mobius"], 5L),
    zeta_change_20 = raw[, "zeta_mobius"] - lag_numeric(raw[, "zeta_mobius"], 20L),
    log_vol_change_5 = raw[, "log_volatility"] - lag_numeric(raw[, "log_volatility"], 5L),
    log_vol_change_20 = raw[, "log_volatility"] - lag_numeric(raw[, "log_volatility"], 20L)
  )

  complete <- rowSums(is.finite(features)) == ncol(features)

  current_values <- features[nrow(features), , drop = TRUE]
  current_missing <- names(current_values)[!is.finite(current_values)]

  list(
    features = features,
    complete = complete,
    dates = market_state$dates,
    current_missing = current_missing
  )
}

calculate_manifold_status <- function(market_state, config) {
  feature_info <- build_manifold_features(market_state, config)
  features <- feature_info$features
  current_index <- nrow(features)

  historical_indices <- seq_len(
    max(
      0L,
      current_index - as.integer(config$manifold_exclusion_days)
    )
  )

  historical_indices <- tail(
    historical_indices,
    min(length(historical_indices), as.integer(config$feature_window))
  )
  historical_indices <- tail(
    historical_indices,
    min(length(historical_indices), as.integer(config$manifold_reference_size))
  )

  if (length(historical_indices) <
      as.integer(config$manifold_minimum_observations)) {
    return(list(
      distance = NA_real_,
      percentile = NA_real_,
      status = "Unavailable",
      warning = "Too few historical manifold observations",
      nearest_date = as.Date(NA),
      neighbors = data.frame(),
      feature_count = 0L,
      features_used = character(0),
      dropped_features = colnames(features)
    ))
  }

  current_raw_all <- features[current_index, , drop = TRUE]

  historical_coverage <- vapply(
    seq_len(ncol(features)),
    function(column) {
      mean(is.finite(features[historical_indices, column]))
    },
    numeric(1)
  )
  names(historical_coverage) <- colnames(features)

  usable <- is.finite(current_raw_all) &
    historical_coverage >= config$manifold_feature_coverage

  features_used <- names(current_raw_all)[usable]
  dropped_features <- setdiff(colnames(features), features_used)

  if (length(features_used) <
      as.integer(config$manifold_minimum_features)) {
    missing_text <- if (length(dropped_features) > 0L) {
      paste(dropped_features, collapse = ", ")
    } else {
      "none identified"
    }

    return(list(
      distance = NA_real_,
      percentile = NA_real_,
      status = "Unavailable",
      warning = paste0(
        "Only ",
        length(features_used),
        " usable manifold features; dropped: ",
        missing_text
      ),
      nearest_date = as.Date(NA),
      neighbors = data.frame(),
      feature_count = length(features_used),
      features_used = features_used,
      dropped_features = dropped_features
    ))
  }

  selected_features <- features[, features_used, drop = FALSE]

  eligible <- historical_indices[
    rowSums(is.finite(selected_features[historical_indices, , drop = FALSE])) ==
      length(features_used)
  ]

  if (length(eligible) <
      as.integer(config$manifold_minimum_observations)) {
    return(list(
      distance = NA_real_,
      percentile = NA_real_,
      status = "Unavailable",
      warning = paste0(
        "Only ",
        length(eligible),
        " complete historical rows across ",
        length(features_used),
        " usable features"
      ),
      nearest_date = as.Date(NA),
      neighbors = data.frame(),
      feature_count = length(features_used),
      features_used = features_used,
      dropped_features = dropped_features
    ))
  }

  reference_raw <- selected_features[eligible, , drop = FALSE]
  current_raw <- selected_features[current_index, , drop = FALSE]

  center <- apply(reference_raw, 2L, stats::median)
  scale <- apply(
    reference_raw,
    2L,
    function(column) safe_mad(column, fallback = 1)
  )
  scale[!is.finite(scale) | scale <= 1e-12] <- 1

  reference <- sweep(
    sweep(reference_raw, 2L, center, "-"),
    2L,
    scale,
    "/"
  )
  current <- sweep(
    sweep(current_raw, 2L, center, "-"),
    2L,
    scale,
    "/"
  )

  covariance <- stats::cov(reference)
  covariance[!is.finite(covariance)] <- 0

  diagonal_scale <- mean(diag(covariance))
  if (!is.finite(diagonal_scale) || diagonal_scale <= 0) {
    diagonal_scale <- 1
  }

  covariance <- covariance +
    config$manifold_covariance_ridge *
    diagonal_scale *
    diag(ncol(covariance))

  eigen_result <- eigen(covariance, symmetric = TRUE)
  values <- pmax(eigen_result$values, 1e-8)

  whitening <- eigen_result$vectors %*%
    diag(1 / sqrt(values))

  reference_white <- reference %*% whitening
  current_white <- current %*% whitening

  current_matrix <- matrix(
    as.numeric(current_white),
    nrow = nrow(reference_white),
    ncol = ncol(reference_white),
    byrow = TRUE
  )

  current_distance_vector <- sqrt(
    rowSums((reference_white - current_matrix)^2)
  )

  k <- min(
    as.integer(config$manifold_neighbors),
    nrow(reference_white) - 1L
  )

  if (k < 1L) {
    return(list(
      distance = NA_real_,
      percentile = NA_real_,
      status = "Unavailable",
      warning = "Too few observations for nearest-neighbor distance",
      nearest_date = as.Date(NA),
      neighbors = data.frame(),
      feature_count = length(features_used),
      features_used = features_used,
      dropped_features = dropped_features
    ))
  }

  current_distance <- mean(
    sort(current_distance_vector)[seq_len(k)]
  )

  pairwise <- as.matrix(stats::dist(reference_white))
  diag(pairwise) <- Inf

  historical_knn <- apply(
    pairwise,
    1L,
    function(row) {
      mean(sort(row)[seq_len(k)])
    }
  )

  percentile <- mean(
    historical_knn <= current_distance,
    na.rm = TRUE
  )

  nearest_order <- order(current_distance_vector)[
    seq_len(min(5L, length(current_distance_vector)))
  ]

  neighbors <- data.frame(
    date = feature_info$dates[eligible[nearest_order]],
    distance = current_distance_vector[nearest_order],
    stringsAsFactors = FALSE
  )

  status <- if (percentile >= 0.95) {
    "Outside historical manifold"
  } else if (percentile >= 0.80) {
    "Elevated manifold distance"
  } else {
    "On historical manifold"
  }

  warning <- if (percentile >= 0.95) {
    "Regime-change or anomaly warning"
  } else if (percentile >= 0.80) {
    "Monitor for structural transition"
  } else {
    "No manifold anomaly detected"
  }

  list(
    distance = current_distance,
    percentile = percentile,
    status = status,
    warning = warning,
    nearest_date = neighbors$date[1L],
    neighbors = neighbors,
    feature_count = length(features_used),
    features_used = features_used,
    dropped_features = dropped_features
  )
}


# =============================================================================
# 8. Practical risk translation
# =============================================================================

build_risk_controls <- function(path_summary, disagreement, zeta_transition, config) {
  horizon <- min(as.integer(config$position_horizon), config$future_steps)
  row <- path_summary[path_summary$horizon == horizon, , drop = FALSE]
  if (nrow(row) == 0L) row <- path_summary[nrow(path_summary), , drop = FALSE]

  confidence_factor <- clamp(1 - disagreement$score / 100)
  directional_conviction <- abs(2 * row$probability_positive - 1)
  volatility_multiplier <- config$target_annualized_volatility /
    max(row$expected_volatility, 1e-8)
  gross_multiplier <- min(
    config$maximum_position_multiplier,
    volatility_multiplier * confidence_factor * (0.25 + 0.75 * directional_conviction)
  )
  signed_multiplier <- sign(row$expected_return) * gross_multiplier
  expected_move <- row$expected_volatility * sqrt(horizon / config$trading_days_per_year)

  option_posture <- if (disagreement$score >= 70) {
    "Defined-risk volatility structures only"
  } else if (row$probability_positive <= 0.35) {
    "Put-biased or protective put-spread posture"
  } else if (row$probability_positive >= 0.65) {
    "Call-biased or call-spread posture"
  } else if (row$expected_volatility > path_summary$expected_volatility[1L] * 1.10) {
    "Direction-neutral long-volatility posture"
  } else {
    "Neutral or reduced option exposure"
  }

  data.frame(
    horizon = horizon,
    target_annualized_volatility = config$target_annualized_volatility,
    expected_annualized_volatility = row$expected_volatility,
    expected_move = expected_move,
    directional_conviction = directional_conviction,
    confidence_factor = confidence_factor,
    gross_position_multiplier = gross_multiplier,
    signed_position_multiplier = signed_multiplier,
    downside_q10 = row$return_q10,
    expected_shortfall_10 = row$expected_shortfall_10,
    option_posture = option_posture,
    zeta_signal = zeta_transition$label,
    stringsAsFactors = FALSE
  )
}

select_display_indices <- function(weights, clustering, maximum_display) {
  medoids <- unique(as.integer(clustering$medoid))
  ranked <- order(weights, decreasing = TRUE)
  unique(c(medoids, ranked))[seq_len(min(maximum_display, length(unique(c(medoids, ranked)))))]
}

build_probability_engine <- function(market_state, config) {
  candidates <- fit_all_current_conditioned_candidates(market_state, config)
  paths <- assemble_probability_paths(candidates, config)
  weighting <- calculate_current_candidate_weights(candidates, config)
  current_values <- list(
    price = market_state$current_price,
    zeta_mobius = market_state$current_raw_state["zeta_mobius"],
    volatility = exp(market_state$current_raw_state["log_volatility"]) *
      sqrt(config$trading_days_per_year)
  )

  clustering <- cluster_current_trajectories(
    paths,
    weighting$weights,
    current_values,
    config
  )

  weighting$diagnostics$cluster <- clustering$cluster
  weighting$diagnostics$regime <- clustering$table$display_name[clustering$cluster]

  state_band <- select_coherent_state_band(
    paths = paths,
    weights = weighting$weights,
    clustering = clustering,
    config = config
  )

  path_summary <- summarize_probability_paths(
    paths = paths,
    weights = weighting$weights,
    current_price = current_values$price,
    config = config,
    state_band = state_band
  )

  zeta_transition <- summarize_zeta_transition(
    paths,
    path_summary,
    weighting$weights,
    current_values$zeta_mobius,
    market_state,
    config
  )

  disagreement <- summarize_disagreement(
    clustering$table,
    path_summary,
    paths,
    weighting$weights,
    weighting$effective_candidate_count,
    config
  )

  manifold <- calculate_manifold_status(market_state, config)
  risk_controls <- build_risk_controls(
    path_summary,
    disagreement,
    zeta_transition,
    config
  )

  display_indices <- select_display_indices(
    weighting$weights,
    clustering,
    config$n_display_trajectories
  )

  list(
    generated_at = Sys.time(),
    candidates = candidates,
    paths = paths,
    weights = weighting$weights,
    weight_table = weighting$diagnostics,
    effective_candidate_count = weighting$effective_candidate_count,
    clustering = clustering,
    cluster_table = clustering$table,
    state_band = state_band,
    path_summary = path_summary,
    expected_price = path_summary$expected_price,
    expected_zeta_mobius = path_summary$expected_zeta_mobius,
    expected_volatility = path_summary$expected_volatility,
    zeta_transition = zeta_transition,
    disagreement = disagreement,
    manifold = manifold,
    risk_controls = risk_controls,
    display_indices = display_indices,
    current = current_values,
    current_trend = market_state$current_price_trend,
    stable_candidate_count = length(candidates)
  )
}

# =============================================================================
# 9. Dashboard plots
# =============================================================================

REGIME_COLOURS <- c("#3056d3", "#13a88a", "#e39a24", "#9b59b6", "#d64b4b", "#4f6b7a")

plotly_layout_common <- function(figure, title, x_title = NULL, y_title = NULL) {
  plotly::layout(
    figure,
    title = list(text = title, x = 0.02, xanchor = "left", font = list(size = 16)),
    xaxis = list(title = x_title, gridcolor = "#e8ebf0", zerolinecolor = "#cfd5df"),
    yaxis = list(title = y_title, gridcolor = "#e8ebf0", zerolinecolor = "#cfd5df"),
    paper_bgcolor = "#ffffff",
    plot_bgcolor = "#ffffff",
    margin = list(l = 60, r = 25, t = 55, b = 55),
    font = list(family = "Inter, Segoe UI, sans-serif", color = "#263043"),
    legend = list(orientation = "h", x = 0, y = 1.10)
  )
}

make_probability_state_space_plot <- function(engine, config) {
  figure <- plotly::plot_ly()
  display <- engine$display_indices
  maximum_weight <- max(engine$weights[display])

  for (candidate in display) {
    cluster <- engine$clustering$cluster[candidate]
    opacity <- 0.10 + 0.50 * sqrt(engine$weights[candidate] / maximum_weight)
    hover <- paste0(
      "Regime: ", engine$cluster_table$display_name[cluster],
      "<br>Model probability: ", formatC(100 * engine$weights[candidate], format = "f", digits = 3), "%",
      "<br>Window: ", engine$weight_table$window_length[candidate], " days",
      "<br>Ridge: ", formatC(engine$weight_table$ridge[candidate], format = "g", digits = 3)
    )

    figure <- plotly::add_trace(
      figure,
      x = engine$paths$price[candidate, ],
      y = engine$paths$zeta_mobius[candidate, ],
      z = engine$paths$volatility[candidate, ],
      type = "scatter3d",
      mode = "lines",
      line = list(width = 2, color = REGIME_COLOURS[cluster]),
      opacity = opacity,
      showlegend = FALSE,
      text = rep(hover, length(engine$paths$horizons)),
      customdata = engine$paths$horizons,
      hovertemplate = paste0(
        "%{text}",
        "<br>Horizon: %{customdata} trading days",
        "<br>RDE-implied price: %{x:.3f}",
        "<br>Zeta-Mobius state: %{y:.8f}",
        "<br>Annualized volatility: %{z:.3f}",
        "<extra></extra>"
      )
    )
  }

  for (cluster in seq_len(nrow(engine$cluster_table))) {
    medoid <- engine$clustering$medoid[cluster]
    figure <- plotly::add_trace(
      figure,
      x = engine$paths$price[medoid, ],
      y = engine$paths$zeta_mobius[medoid, ],
      z = engine$paths$volatility[medoid, ],
      type = "scatter3d",
      mode = "lines",
      line = list(width = 6, color = REGIME_COLOURS[cluster]),
      opacity = 0.98,
      name = paste0(
        "Regime ", cluster, " — ",
        formatC(100 * engine$cluster_table$probability[cluster], format = "f", digits = 1), "%"
      ),
      customdata = engine$paths$horizons,
      hovertemplate = paste0(
        engine$cluster_table$regime[cluster],
        "<br>Representative trajectory",
        "<br>Horizon: %{customdata} trading days",
        "<br>RDE-implied price: %{x:.3f}",
        "<br>Zeta-Mobius state: %{y:.8f}",
        "<br>Annualized volatility: %{z:.3f}",
        "<extra></extra>"
      )
    )
  }

  figure <- plotly::add_trace(
    figure,
    x = engine$expected_price,
    y = engine$expected_zeta_mobius,
    z = engine$expected_volatility,
    type = "scatter3d",
    mode = "lines",
    line = list(width = 8, color = "#111827"),
    name = "Probability-weighted path",
    customdata = engine$paths$horizons,
    hovertemplate = paste0(
      "Probability-weighted path",
      "<br>Horizon: %{customdata} trading days",
      "<br>Price: %{x:.3f}",
      "<br>Zeta-Mobius: %{y:.8f}",
      "<br>Volatility: %{z:.3f}",
      "<extra></extra>"
    )
  )

  figure <- plotly::add_trace(
    figure,
    x = engine$current$price,
    y = engine$current$zeta_mobius,
    z = engine$current$volatility,
    type = "scatter3d",
    mode = "markers",
    marker = list(size = 7, color = "#111111"),
    name = "Current observed state",
    hovertemplate = paste0(
      "Current observed state",
      "<br>Price: %{x:.3f}",
      "<br>Zeta-Mobius: %{y:.8f}",
      "<br>Volatility: %{z:.3f}",
      "<extra></extra>"
    )
  )

  plotly::config(
    plotly::layout(
      figure,
      title = list(
        text = "Probability-weighted current-conditioned RDE state space",
        x = 0.02,
        xanchor = "left"
      ),
      scene = list(
        xaxis = list(title = "RDE-implied adjusted price"),
        yaxis = list(title = "Expected Zeta-Mobius state"),
        zaxis = list(title = "Expected annualized volatility"),
        aspectmode = "cube"
      ),
      paper_bgcolor = "#ffffff",
      margin = list(l = 0, r = 0, t = 65, b = 0),
      legend = list(orientation = "h", x = 0, y = 1.08),
      font = list(family = "Inter, Segoe UI, sans-serif", color = "#263043")
    ),
    displayModeBar = FALSE,
    responsive = TRUE
  )
}

make_cluster_probability_plot <- function(engine) {
  data <- engine$cluster_table[nrow(engine$cluster_table):1L, , drop = FALSE]
  figure <- plotly::plot_ly(
    data,
    x = ~probability,
    y = ~display_name,
    type = "bar",
    orientation = "h",
    marker = list(color = rev(REGIME_COLOURS[seq_len(nrow(data))])),
    text = ~paste0(formatC(100 * probability, format = "f", digits = 1), "%"),
    textposition = "auto",
    hovertemplate = paste0(
      "%{y}",
      "<br>Probability: %{x:.1%}",
      "<extra></extra>"
    )
  )
  figure <- plotly_layout_common(figure, "Cluster probabilities", "Model probability", NULL)
  plotly::config(figure, displayModeBar = FALSE, responsive = TRUE)
}

make_return_fan_plot <- function(engine) {
  data <- engine$path_summary
  figure <- plotly::plot_ly(data, x = ~horizon)
  figure <- plotly::add_ribbons(
    figure,
    ymin = ~return_q10,
    ymax = ~return_q90,
    name = "10–90% scenario band",
    fillcolor = "rgba(48,86,211,0.12)",
    line = list(color = "rgba(48,86,211,0)"),
    hoverinfo = "skip"
  )
  figure <- plotly::add_ribbons(
    figure,
    ymin = ~return_q25,
    ymax = ~return_q75,
    name = "25–75% scenario band",
    fillcolor = "rgba(48,86,211,0.24)",
    line = list(color = "rgba(48,86,211,0)"),
    hoverinfo = "skip"
  )
  figure <- plotly::add_lines(
    figure,
    y = ~expected_return,
    name = "Expected return",
    line = list(color = "#3056d3", width = 4),
    hovertemplate = "Horizon: %{x}<br>Expected return: %{y:.2%}<extra></extra>"
  )
  figure <- plotly::add_lines(
    figure,
    y = ~return_q10,
    name = "Downside q10",
    line = list(color = "#d64b4b", width = 2, dash = "dash"),
    hovertemplate = "Horizon: %{x}<br>Downside q10: %{y:.2%}<extra></extra>"
  )
  figure <- plotly_layout_common(figure, "Expected return and downside distribution", "Trading-day horizon", "Return")
  figure <- plotly::layout(figure, yaxis = list(tickformat = ".1%", gridcolor = "#e8ebf0"))
  plotly::config(figure, displayModeBar = FALSE, responsive = TRUE)
}

make_volatility_path_plot <- function(engine) {
  data <- engine$path_summary
  band_percent <- round(100 * engine$state_band$achieved_mass)

  figure <- plotly::plot_ly(data, x = ~horizon)

  figure <- plotly::add_ribbons(
    figure,
    ymin = ~volatility_band_lower,
    ymax = ~volatility_band_upper,
    name = paste0(band_percent, "% coherent regime tube"),
    fillcolor = "rgba(19,168,138,0.18)",
    line = list(color = "rgba(19,168,138,0)"),
    hovertemplate = paste0(
      "Horizon: %{x}",
      "<br>Core lower: %{y:.1%}",
      "<extra></extra>"
    )
  )

  figure <- plotly::add_lines(
    figure,
    y = ~dominant_expected_volatility,
    name = "Core-regime expected",
    line = list(color = "#13a88a", width = 4),
    hovertemplate = paste0(
      "Horizon: %{x}",
      "<br>Core-regime volatility: %{y:.1%}",
      "<extra></extra>"
    )
  )

  figure <- plotly::add_lines(
    figure,
    y = ~expected_volatility,
    name = "All-regime expected",
    line = list(color = "#697386", width = 2, dash = "dot"),
    hovertemplate = paste0(
      "Horizon: %{x}",
      "<br>All-regime volatility: %{y:.1%}",
      "<extra></extra>"
    )
  )

  figure <- plotly_layout_common(
    figure,
    "Expected volatility path",
    "Trading-day horizon",
    "Annualized volatility"
  )

  figure <- plotly::layout(
    figure,
    yaxis = list(tickformat = ".0%", gridcolor = "#e8ebf0")
  )

  plotly::config(
    figure,
    displayModeBar = FALSE,
    responsive = TRUE
  )
}

make_zeta_path_plot <- function(engine) {
  data <- engine$path_summary
  band_percent <- round(100 * engine$state_band$achieved_mass)

  figure <- plotly::plot_ly(data, x = ~horizon)

  figure <- plotly::add_ribbons(
    figure,
    ymin = ~zeta_band_lower,
    ymax = ~zeta_band_upper,
    name = paste0(band_percent, "% coherent regime tube"),
    fillcolor = "rgba(227,154,36,0.18)",
    line = list(color = "rgba(227,154,36,0)"),
    hoverinfo = "skip"
  )

  figure <- plotly::add_lines(
    figure,
    y = ~dominant_expected_zeta_mobius,
    name = "Core-regime expected",
    line = list(color = "#e39a24", width = 4),
    hovertemplate = paste0(
      "Horizon: %{x}",
      "<br>Core-regime Zeta-Mobius: %{y:.8f}",
      "<extra></extra>"
    )
  )

  figure <- plotly::add_lines(
    figure,
    y = ~expected_zeta_mobius,
    name = "All-regime expected",
    line = list(color = "#697386", width = 2, dash = "dot"),
    hovertemplate = paste0(
      "Horizon: %{x}",
      "<br>All-regime Zeta-Mobius: %{y:.8f}",
      "<extra></extra>"
    )
  )

  figure <- plotly_layout_common(
    figure,
    "Zeta-Mobius transition path",
    "Trading-day horizon",
    "Zeta-Mobius state"
  )

  figure <- plotly::layout(
    figure,
    shapes = list(
      list(
        type = "line",
        x0 = 0,
        x1 = max(data$horizon),
        y0 = 0,
        y1 = 0,
        line = list(
          color = "#697386",
          width = 1,
          dash = "dot"
        )
      )
    )
  )

  plotly::config(
    figure,
    displayModeBar = FALSE,
    responsive = TRUE
  )
}

make_cluster_medoid_price_plot <- function(engine) {
  figure <- plotly::plot_ly()
  for (cluster in seq_len(nrow(engine$cluster_table))) {
    medoid <- engine$clustering$medoid[cluster]
    figure <- plotly::add_lines(
      figure,
      x = engine$paths$horizons,
      y = engine$paths$price[medoid, ],
      name = paste0("Regime ", cluster, " — ", formatC(100 * engine$cluster_table$probability[cluster], format = "f", digits = 1), "%"),
      line = list(color = REGIME_COLOURS[cluster], width = 3),
      hovertemplate = "Horizon: %{x}<br>Representative price: %{y:.3f}<extra></extra>"
    )
  }
  figure <- plotly::add_lines(
    figure,
    x = engine$paths$horizons,
    y = engine$expected_price,
    name = "Probability-weighted price",
    line = list(color = "#111827", width = 5),
    hovertemplate = "Horizon: %{x}<br>Weighted price: %{y:.3f}<extra></extra>"
  )
  figure <- plotly_layout_common(figure, "Representative price paths by regime", "Trading-day horizon", "Adjusted price")
  plotly::config(figure, displayModeBar = FALSE, responsive = TRUE)
}

# =============================================================================
# 10. Dashboard HTML
# =============================================================================

format_percent <- function(value, digits = 1) {
  if (!is.finite(value)) return("N/A")
  paste0(formatC(100 * value, format = "f", digits = digits), "%")
}

format_number <- function(value, digits = 2) {
  if (!is.finite(value)) return("N/A")
  formatC(value, format = "f", digits = digits, big.mark = ",")
}

metric_card <- function(label, value, detail) {
  htmltools::tags$div(
    class = "metric-card",
    htmltools::tags$div(class = "metric-label", label),
    htmltools::tags$div(class = "metric-value", value),
    htmltools::tags$div(class = "metric-detail", detail)
  )
}

panel <- function(title, content, class = "half") {
  htmltools::tags$section(
    class = paste("panel", class),
    htmltools::tags$div(class = "panel-title", title),
    content
  )
}

html_table <- function(data, class = "data-table") {
  data <- as.data.frame(data, stringsAsFactors = FALSE)
  htmltools::tags$table(
    class = class,
    htmltools::tags$thead(
      htmltools::tags$tr(
        lapply(names(data), function(name) htmltools::tags$th(name))
      )
    ),
    htmltools::tags$tbody(
      lapply(seq_len(nrow(data)), function(row) {
        htmltools::tags$tr(
          lapply(seq_len(ncol(data)), function(column) {
            htmltools::tags$td(as.character(data[row, column]))
          })
        )
      })
    )
  )
}

build_dashboard <- function(engine, market_state, prices, config) {
  most_likely <- engine$cluster_table[1L, , drop = FALSE]
  horizon_20 <- min(20L, config$future_steps)
  horizon_row <- engine$path_summary[
    engine$path_summary$horizon == horizon_20,
    ,
    drop = FALSE
  ]
  terminal <- engine$path_summary[nrow(engine$path_summary), , drop = FALSE]
  risk <- engine$risk_controls[1L, , drop = FALSE]

  cluster_display <- engine$cluster_table[, c(
    "display_name", "probability", "member_count", "expected_terminal_return",
    "probability_positive", "downside_q10", "expected_terminal_volatility"
  )]
  names(cluster_display) <- c(
    "Regime", "Probability", "Models", "Terminal return",
    "P(return > 0)", "Downside q10", "Terminal volatility"
  )
  cluster_display$Probability <- vapply(cluster_display$Probability, format_percent, character(1), digits = 1)
  cluster_display$`Terminal return` <- vapply(cluster_display$`Terminal return`, format_percent, character(1), digits = 2)
  cluster_display$`P(return > 0)` <- vapply(cluster_display$`P(return > 0)`, format_percent, character(1), digits = 1)
  cluster_display$`Downside q10` <- vapply(cluster_display$`Downside q10`, format_percent, character(1), digits = 2)
  cluster_display$`Terminal volatility` <- vapply(cluster_display$`Terminal volatility`, format_percent, character(1), digits = 1)

  requested_horizons <- sort(unique(pmin(config$forecast_horizons, config$future_steps)))
  horizon_display <- engine$path_summary[
    engine$path_summary$horizon %in% requested_horizons,
    c(
      "horizon", "expected_return", "probability_positive", "return_q10",
      "expected_shortfall_10", "expected_volatility", "expected_zeta_mobius"
    ),
    drop = FALSE
  ]
  names(horizon_display) <- c(
    "Horizon", "Expected return", "P(return > 0)", "Downside q10",
    "Expected shortfall", "Expected volatility", "Expected Zeta-Mobius"
  )
  horizon_display$`Expected return` <- vapply(horizon_display$`Expected return`, format_percent, character(1), digits = 2)
  horizon_display$`P(return > 0)` <- vapply(horizon_display$`P(return > 0)`, format_percent, character(1), digits = 1)
  horizon_display$`Downside q10` <- vapply(horizon_display$`Downside q10`, format_percent, character(1), digits = 2)
  horizon_display$`Expected shortfall` <- vapply(horizon_display$`Expected shortfall`, format_percent, character(1), digits = 2)
  horizon_display$`Expected volatility` <- vapply(horizon_display$`Expected volatility`, format_percent, character(1), digits = 1)
  horizon_display$`Expected Zeta-Mobius` <- formatC(horizon_display$`Expected Zeta-Mobius`, format = "g", digits = 5)
  horizon_display$Horizon <- paste0(horizon_display$Horizon, " days")

  practical_use <- data.frame(
    Output = c(
      "Most likely trajectory cluster", "Cluster probabilities", "Expected return by horizon",
      "Downside quantiles", "Expected volatility path", "Zeta-Mobius transition",
      "Trajectory disagreement", "Distance from manifold"
    ),
    `Practical use` = c(
      "Current regime classification", "Scenario likelihoods", "Directional forecast",
      "Risk limits", "Position and option sizing", "Early structural signal",
      "Forecast confidence", "Anomaly or regime-change warning"
    ),
    check.names = FALSE,
    stringsAsFactors = FALSE
  )

  risk_display <- data.frame(
    Control = c(
      "Target-vol gross position multiplier", "Signed position multiplier",
      paste0(risk$horizon, "-day expected move"), "Downside q10 risk limit",
      "Expected shortfall", "Option posture"
    ),
    Value = c(
      paste0(format_number(risk$gross_position_multiplier, 2), "×"),
      paste0(format_number(risk$signed_position_multiplier, 2), "×"),
      format_percent(risk$expected_move, 2),
      format_percent(risk$downside_q10, 2),
      format_percent(risk$expected_shortfall_10, 2),
      risk$option_posture
    ),
    stringsAsFactors = FALSE
  )

  anomaly_detail <- if (is.finite(engine$manifold$percentile)) {
    paste0(
      formatC(100 * engine$manifold$percentile, format = "f", digits = 1),
      "th percentile · nearest analogue ",
      engine$manifold$nearest_date,
      " · ",
      engine$manifold$feature_count,
      " features"
    )
  } else {
    engine$manifold$warning
  }

  css <- "
    :root { --bg:#f4f6f9; --panel:#ffffff; --text:#1f2937; --muted:#687386;
      --border:#dfe4ec; --accent:#3056d3; --danger:#c83e4d; --good:#108b72; }
    * { box-sizing:border-box; }
    body { margin:0; background:var(--bg); color:var(--text);
      font-family:Inter,Segoe UI,Arial,sans-serif; }
    .shell { max-width:1500px; margin:0 auto; padding:24px; }
    .header { display:flex; justify-content:space-between; gap:24px; align-items:flex-start;
      margin-bottom:18px; }
    .eyebrow { color:var(--accent); font-size:13px; font-weight:700; letter-spacing:.08em;
      text-transform:uppercase; margin-bottom:8px; }
    h1 { margin:0; font-size:30px; line-height:1.15; }
    .subtitle { color:var(--muted); margin-top:8px; max-width:900px; line-height:1.5; }
    .updated { color:var(--muted); font-size:13px; text-align:right; line-height:1.6; }
    .metrics { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin:18px 0; }
    .metric-card { background:var(--panel); border:1px solid var(--border); border-radius:14px;
      padding:16px; min-height:122px; }
    .metric-label { color:var(--muted); font-size:13px; font-weight:650; }
    .metric-value { margin-top:10px; font-size:24px; font-weight:760; line-height:1.15; }
    .metric-detail { margin-top:8px; color:var(--muted); font-size:13px; line-height:1.4; }
    .callout { background:#edf2ff; border:1px solid #cfd9ff; border-radius:14px; padding:16px 18px;
      line-height:1.55; margin-bottom:16px; }
    .dashboard-grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:16px; }
    .panel { background:var(--panel); border:1px solid var(--border); border-radius:14px;
      padding:14px; overflow:hidden; }
    .panel.wide { grid-column:span 12; }
    .panel.half { grid-column:span 6; }
    .panel-title { font-size:15px; font-weight:720; margin:2px 4px 10px; }
    .data-table { width:100%; border-collapse:collapse; font-size:13px; }
    .data-table th { text-align:left; color:var(--muted); font-weight:700; padding:10px 9px;
      border-bottom:1px solid var(--border); white-space:nowrap; }
    .data-table td { padding:10px 9px; border-bottom:1px solid #edf0f4; vertical-align:top; }
    .data-table tr:last-child td { border-bottom:none; }
    .footnote { color:var(--muted); font-size:12px; line-height:1.55; margin-top:18px; }
    @media(max-width:1050px) { .metrics { grid-template-columns:repeat(2,minmax(0,1fr)); }
      .panel.half { grid-column:span 12; } }
    @media(max-width:650px) { .shell { padding:14px; } .header { display:block; }
      .updated { text-align:left; margin-top:10px; } .metrics { grid-template-columns:1fr; }
      h1 { font-size:24px; } }
  "

  htmltools::tagList(
    htmltools::tags$html(
      htmltools::tags$head(
        htmltools::tags$meta(charset = "utf-8"),
        htmltools::tags$meta(name = "viewport", content = "width=device-width, initial-scale=1"),
        htmltools::tags$title(paste(config$ticker, "RDE Regime Probability Engine")),
        htmltools::tags$style(htmltools::HTML(css))
      ),
      htmltools::tags$body(
        htmltools::tags$main(
          class = "shell",
          htmltools::tags$header(
            class = "header",
            htmltools::tags$div(
              htmltools::tags$div(class = "eyebrow", "Current-conditioned Section 5.2 engine"),
              htmltools::tags$h1(paste(config$ticker, "RDE Regime Probability Engine")),
              htmltools::tags$div(
                class = "subtitle",
                paste0(
                  "Daily deterministic scenario probabilities from current-conditioned log-price, ",
                  "Zeta-Mobius, and volatility trajectories. All calibration windows terminate at ",
                  "the latest observation; recent observations receive the greatest weight."
                )
              )
            ),
            htmltools::tags$div(
              class = "updated",
              htmltools::tags$div(paste("Latest market date:", tail(prices$date, 1L))),
              htmltools::tags$div(paste("Generated:", format(engine$generated_at, "%Y-%m-%d %H:%M:%S %Z"))),
              htmltools::tags$div(paste("Stable model specifications:", engine$stable_candidate_count))
            )
          ),
          htmltools::tags$div(
            class = "metrics",
            metric_card(
              "Most likely trajectory cluster",
              most_likely$regime,
              paste0(format_percent(most_likely$probability, 1), " model probability")
            ),
            metric_card(
              paste0(horizon_20, "-day expected return"),
              format_percent(horizon_row$expected_return, 2),
              paste0("P(positive) ", format_percent(horizon_row$probability_positive, 1))
            ),
            metric_card(
              paste0(horizon_20, "-day downside quantile"),
              format_percent(horizon_row$return_q10, 2),
              paste0("Expected shortfall ", format_percent(horizon_row$expected_shortfall_10, 2))
            ),
            metric_card(
              "Expected terminal volatility",
              format_percent(terminal$expected_volatility, 1),
              paste0(config$future_steps, "-day model horizon")
            ),
            metric_card(
              "Zeta-Mobius transition",
              engine$zeta_transition$label,
              paste0(
                horizon_20, "d P(improving) ",
                format_percent(engine$zeta_transition$probability_improving, 1)
              )
            ),
            metric_card(
              "Trajectory disagreement",
              paste0(formatC(engine$disagreement$score, format = "f", digits = 0), "/100"),
              paste("Forecast confidence:", engine$disagreement$confidence)
            ),
            metric_card(
              "Distance from manifold",
              engine$manifold$status,
              anomaly_detail
            ),
            metric_card(
              "Position / option sizing",
              paste0(format_number(risk$signed_position_multiplier, 2), "×"),
              risk$option_posture
            )
          ),
          htmltools::tags$div(
            class = "callout",
            htmltools::tags$strong("Operational interpretation: "),
            paste0(
              "The highest-probability regime is ", most_likely$regime,
              " at ", format_percent(most_likely$probability, 1),
              ". The ", horizon_20, "-day expected return is ",
              format_percent(horizon_row$expected_return, 2),
              " with a ", format_percent(horizon_row$probability_positive, 1),
              " probability of a positive outcome. Forecast confidence is ",
              tolower(engine$disagreement$confidence),
              "; the current state is ", tolower(engine$manifold$status), "."
            )
          ),
          htmltools::tags$div(
            class = "dashboard-grid",
            panel("RDE probability state space", make_probability_state_space_plot(engine, config), "wide"),
            panel("Scenario likelihoods", make_cluster_probability_plot(engine), "half"),
            panel("Representative directional paths", make_cluster_medoid_price_plot(engine), "half"),
            panel("Directional forecast and downside risk", make_return_fan_plot(engine), "half"),
            panel("Position and option sizing input", make_volatility_path_plot(engine), "half"),
            panel("Early structural signal", make_zeta_path_plot(engine), "wide"),
            panel("Trajectory clusters", html_table(cluster_display), "wide"),
            panel("Forecasts by horizon", html_table(horizon_display), "wide"),
            panel("Risk implementation", html_table(risk_display), "half"),
            panel("Output to practical use", html_table(practical_use), "half")
          ),
          htmltools::tags$div(
            class = "footnote",
            htmltools::tags$p(
              htmltools::tags$strong("Probability interpretation: "),
              "Cluster probabilities are normalized model-evidence weights across stable, current-conditioned Section 5.2 specifications. They are physical-measure scenario weights, not risk-neutral option probabilities, and require out-of-sample calibration before capital allocation."
            ),
            htmltools::tags$p(
              htmltools::tags$strong("Price interpretation: "),
              "Each path is exp(E[log price]) under one deterministic specification. The probability-weighted price is an ensemble of geometric central paths rather than a complete conditional expectation of price. Volatility and Zeta-Mobius ribbons are coherent pathwise credible tubes: one fixed set of complete dominant-regime trajectories is selected for the entire horizon using a minimum-volume posterior rule. Dotted lines show the full all-regime expectation."
            )
          )
        )
      )
    )
  )
}

# =============================================================================
# 11. Output files
# =============================================================================

safe_ticker_name <- function(ticker) {
  gsub("[^A-Za-z0-9_-]+", "_", ticker)
}

make_summary_row <- function(engine, market_state, prices, config) {
  most_likely <- engine$cluster_table[1L, , drop = FALSE]
  horizon <- min(20L, config$future_steps)
  horizon_row <- engine$path_summary[engine$path_summary$horizon == horizon, , drop = FALSE]
  terminal <- engine$path_summary[nrow(engine$path_summary), , drop = FALSE]
  risk <- engine$risk_controls[1L, , drop = FALSE]

  data.frame(
    ticker = config$ticker,
    latest_market_date = as.character(tail(prices$date, 1L)),
    generated_at = format(engine$generated_at, "%Y-%m-%d %H:%M:%S %Z"),
    current_price = engine$current$price,
    current_annualized_log_trend = engine$current_trend,
    stable_candidate_count = engine$stable_candidate_count,
    effective_candidate_count = engine$effective_candidate_count,
    most_likely_regime = most_likely$regime,
    most_likely_probability = most_likely$probability,
    expected_return_20 = horizon_row$expected_return,
    probability_positive_20 = horizon_row$probability_positive,
    downside_q10_20 = horizon_row$return_q10,
    expected_shortfall_10_20 = horizon_row$expected_shortfall_10,
    expected_terminal_return = terminal$expected_return,
    expected_terminal_volatility = terminal$expected_volatility,
    zeta_transition = engine$zeta_transition$label,
    zeta_expected_change = engine$zeta_transition$change,
    disagreement_score = engine$disagreement$score,
    forecast_confidence = engine$disagreement$confidence,
    manifold_distance = engine$manifold$distance,
    manifold_percentile = engine$manifold$percentile,
    manifold_status = engine$manifold$status,
    nearest_historical_analogue = as.character(engine$manifold$nearest_date),
    signed_position_multiplier = risk$signed_position_multiplier,
    option_posture = risk$option_posture,
    stringsAsFactors = FALSE
  )
}

write_engine_outputs <- function(engine, market_state, prices, config) {
  dir.create(config$output_dir, recursive = TRUE, showWarnings = FALSE)
  safe_ticker <- safe_ticker_name(config$ticker)
  prefix <- file.path(config$output_dir, paste0(safe_ticker, "_rde_current_regime"))
  output_paths <- list()
  summary_row <- make_summary_row(engine, market_state, prices, config)
  requested_horizons <- sort(unique(pmin(config$forecast_horizons, config$future_steps)))
  horizon_report <- engine$path_summary[
    engine$path_summary$horizon %in% requested_horizons,
    ,
    drop = FALSE
  ]
  expected_path <- engine$path_summary[, c(
    "horizon", "expected_price", "expected_return", "return_q10", "return_q50", "return_q90",
    "expected_volatility", "volatility_q10", "volatility_q90",
    "dominant_expected_volatility",
    "volatility_band_lower", "volatility_band_upper",
    "expected_zeta_mobius", "zeta_q10", "zeta_q90",
    "dominant_expected_zeta_mobius",
    "zeta_band_lower", "zeta_band_upper"
  )]

  if (isTRUE(config$save_dashboard)) {
    dashboard_file <- paste0(prefix, "_dashboard_manifold_fixed.html")
    library_directory <- paste0(
      safe_ticker,
      "_rde_current_regime_dashboard_manifold_fixed_files"
    )
    full_library_directory <- file.path(config$output_dir, library_directory)
    if (dir.exists(full_library_directory)) unlink(full_library_directory, recursive = TRUE, force = TRUE)
    dashboard <- build_dashboard(engine, market_state, prices, config)
    htmltools::save_html(
      htmltools::browsable(dashboard),
      file = dashboard_file,
      libdir = library_directory
    )
    output_paths$dashboard <- normalizePath(dashboard_file)
  }

  if (isTRUE(config$save_csv)) {
    csv_files <- list(
      summary = paste0(prefix, "_summary.csv"),
      clusters = paste0(prefix, "_clusters.csv"),
      horizons = paste0(prefix, "_horizons.csv"),
      expected_path = paste0(prefix, "_expected_path.csv"),
      candidate_weights = paste0(prefix, "_candidate_weights.csv"),
      risk_controls = paste0(prefix, "_risk_controls.csv"),
      manifold_neighbors = paste0(prefix, "_manifold_neighbors.csv")
    )
    utils::write.csv(summary_row, csv_files$summary, row.names = FALSE)
    utils::write.csv(engine$cluster_table, csv_files$clusters, row.names = FALSE)
    utils::write.csv(horizon_report, csv_files$horizons, row.names = FALSE)
    utils::write.csv(expected_path, csv_files$expected_path, row.names = FALSE)
    utils::write.csv(engine$weight_table, csv_files$candidate_weights, row.names = FALSE)
    utils::write.csv(engine$risk_controls, csv_files$risk_controls, row.names = FALSE)
    utils::write.csv(engine$manifold$neighbors, csv_files$manifold_neighbors, row.names = FALSE)
    output_paths <- c(output_paths, lapply(csv_files, normalizePath))
  }

  if (isTRUE(config$save_full_path_distribution)) {
    path_file <- paste0(prefix, "_full_path_distribution.csv")
    rows <- vector("list", nrow(engine$paths$price))
    for (candidate in seq_len(nrow(engine$paths$price))) {
      rows[[candidate]] <- data.frame(
        candidate = candidate,
        cluster = engine$clustering$cluster[candidate],
        probability_weight = engine$weights[candidate],
        horizon = engine$paths$horizons,
        price = engine$paths$price[candidate, ],
        zeta_mobius = engine$paths$zeta_mobius[candidate, ],
        annualized_volatility = engine$paths$volatility[candidate, ],
        stringsAsFactors = FALSE
      )
    }
    utils::write.csv(do.call(rbind, rows), path_file, row.names = FALSE)
    output_paths$full_path_distribution <- normalizePath(path_file)
  }

  if (isTRUE(config$save_json)) {
    json_file <- paste0(prefix, "_summary.json")
    jsonlite::write_json(
      list(
        summary = summary_row,
        clusters = engine$cluster_table,
        horizons = horizon_report,
        zeta_transition = engine$zeta_transition,
        disagreement = engine$disagreement,
        manifold = engine$manifold[
          c(
            "distance", "percentile", "status", "warning", "nearest_date",
            "feature_count", "features_used", "dropped_features"
          )
        ],
        risk_controls = engine$risk_controls
      ),
      path = json_file,
      pretty = TRUE,
      auto_unbox = TRUE,
      na = "null"
    )
    output_paths$json <- normalizePath(json_file)
  }

  if (isTRUE(config$save_rds)) {
    rds_file <- paste0(prefix, "_engine.rds")
    saveRDS(
      list(config = config, market_state = market_state, engine = engine),
      file = rds_file
    )
    output_paths$rds <- normalizePath(rds_file)
  }

  list(paths = output_paths, summary = summary_row)
}

# =============================================================================
# 12. Main
# =============================================================================

main <- function(config = CONFIG) {
  config$future_steps <- as.integer(config$future_steps)
  config$forecast_horizons <- sort(unique(as.integer(config$forecast_horizons)))
  config$forecast_horizons <- config$forecast_horizons[
    config$forecast_horizons >= 0L & config$forecast_horizons <= config$future_steps
  ]
  config$cluster_horizons <- sort(unique(as.integer(config$cluster_horizons)))
  config$cluster_horizons <- config$cluster_horizons[
    config$cluster_horizons > 0L & config$cluster_horizons <= config$future_steps
  ]

  config$state_band_mass <- min(max(config$state_band_mass, 0.10), 0.95)
  config$state_band_minimum_candidates <- max(
    1L,
    as.integer(config$state_band_minimum_candidates)
  )
  config$state_band_volatility_weight <- max(
    as.numeric(config$state_band_volatility_weight),
    0
  )
  config$state_band_zeta_weight <- max(
    as.numeric(config$state_band_zeta_weight),
    0
  )

  prices <- fetch_market_prices(config$ticker, config$from, config$to)
  market_state <- build_market_state(prices, config)
  engine <- build_probability_engine(market_state, config)
  outputs <- write_engine_outputs(engine, market_state, prices, config)

  most_likely <- engine$cluster_table[1L, , drop = FALSE]
  horizon <- min(20L, config$future_steps)
  horizon_row <- engine$path_summary[engine$path_summary$horizon == horizon, , drop = FALSE]

  cat("\n")
  cat("===============================================================================\n")
  cat("CURRENT-CONDITIONED RDE REGIME PROBABILITY ENGINE\n")
  cat("===============================================================================\n")
  cat("Ticker:                         ", config$ticker, "\n", sep = "")
  cat("Latest market date:             ", tail(prices$date, 1L), "\n", sep = "")
  cat("Current adjusted price:         ", format_number(engine$current$price, 4), "\n", sep = "")
  cat("Current annualized log trend:   ", format_percent(engine$current_trend, 2), "\n", sep = "")
  cat("Stable current-conditioned models: ", engine$stable_candidate_count, "\n", sep = "")
  cat("Effective candidate count:      ", format_number(engine$effective_candidate_count, 1), "\n", sep = "")
  cat(
    "Coherent state-band paths:       ",
    engine$state_band$candidate_count,
    " (",
    format_percent(engine$state_band$achieved_mass, 1),
    " dominant-regime mass)\n",
    sep = ""
  )
  cat("Most likely regime:             ", most_likely$regime, "\n", sep = "")
  cat("Most likely probability:        ", format_percent(most_likely$probability, 2), "\n", sep = "")
  cat(horizon, "-day expected return:         ", format_percent(horizon_row$expected_return, 2), "\n", sep = "")
  cat(horizon, "-day P(return > 0):           ", format_percent(horizon_row$probability_positive, 2), "\n", sep = "")
  cat(horizon, "-day downside q10:            ", format_percent(horizon_row$return_q10, 2), "\n", sep = "")
  cat("Zeta-Mobius transition:         ", engine$zeta_transition$label, "\n", sep = "")
  cat("Trajectory disagreement:        ", format_number(engine$disagreement$score, 1), "/100\n", sep = "")
  cat("Forecast confidence:            ", engine$disagreement$confidence, "\n", sep = "")
  cat("Manifold status:                ", engine$manifold$status, "\n", sep = "")
  cat(
    "Manifold features used:         ",
    engine$manifold$feature_count,
    " / 15\n",
    sep = ""
  )
  if (length(engine$manifold$dropped_features) > 0L) {
    cat(
      "Dropped manifold features:      ",
      paste(engine$manifold$dropped_features, collapse = ", "),
      "\n",
      sep = ""
    )
  }
  if (is.finite(engine$manifold$percentile)) {
    cat("Manifold anomaly percentile:    ", format_percent(engine$manifold$percentile, 1), "\n", sep = "")
  }
  cat("Position multiplier:            ", format_number(engine$risk_controls$signed_position_multiplier, 2), "x\n", sep = "")
  cat("Option posture:                 ", engine$risk_controls$option_posture, "\n", sep = "")
  cat("===============================================================================\n")

  if (length(outputs$paths) > 0L) {
    cat("\nOutput files:\n")
    for (name in names(outputs$paths)) {
      cat("  ", name, ": ", outputs$paths[[name]], "\n", sep = "")
    }
  }

  if (isTRUE(config$open_in_viewer) && !is.null(outputs$paths$dashboard)) {
    utils::browseURL(outputs$paths$dashboard)
  }

  invisible(list(
    config = config,
    prices = prices,
    market_state = market_state,
    engine = engine,
    outputs = outputs
  ))
}

results <- main(CONFIG)
