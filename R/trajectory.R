# Trajectory utilities for Statcast 9-parameter (constant acceleration) fits.
#
# Statcast reports vx0, vy0, vz0 (ft/s) and ax, ay, az (ft/s^2) at the
# reference plane y = 50 ft from the back of home plate. tau = 0 at y = 50.
#   x(tau) = x50 + vx0 * tau + 0.5 * ax * tau^2   (same for y, z)
# Coordinates are from the catcher's perspective, same as plate_x and pfx_x.
# x50, z50 are not reported, so we recover them from plate_x / plate_z.

Y_REF   <- 50        # ft, reference plane of the 9-parameter fit
Y_PLATE <- 17 / 12   # ft, front of home plate (where plate_x / plate_z are measured)

# Time (s) from the y = 50 plane until the ball reaches distance y.
# Solves 0.5 * ay * tau^2 + vy0 * tau + (Y_REF - y) = 0 and keeps the first
# positive root (vy0 < 0 because the ball moves toward the plate).
time_to_y <- function(y, vy0, ay, y_ref = Y_REF) {
  c0   <- y_ref - y
  disc <- vy0^2 - 2 * ay * c0
  disc[disc < 0] <- NA_real_
  out  <- (-vy0 - sqrt(disc)) / ay
  # ay is about 0: fall back to the linear solution
  small <- !is.na(ay) & abs(ay) < 1e-8
  out[small] <- -c0[small] / vy0[small]
  out
}

# Position and velocity at time tau (vectorised over pitches).
traj_at <- function(tau, x50, z50, vx0, vy0, vz0, ax, ay, az, y_ref = Y_REF) {
  list(
    x  = x50   + vx0 * tau + 0.5 * ax * tau^2,
    y  = y_ref + vy0 * tau + 0.5 * ay * tau^2,
    z  = z50   + vz0 * tau + 0.5 * az * tau^2,
    vx = vx0 + ax * tau,
    vy = vy0 + ay * tau,
    vz = vz0 + az * tau
  )
}

# Adds trajectory features to a data.table in place.
#   tau_decision: seconds BEFORE plate arrival at which the batter must decide.
#   This is an assumption to be estimated later (profile likelihood), so it is
#   an argument here, not a constant.
add_trajectory_features <- function(dt, tau_decision = 0.175) {
  stopifnot(data.table::is.data.table(dt))

  dt[, t_plate := time_to_y(Y_PLATE, vy0, ay)]

  # Recover the position at the y = 50 plane from the measured plate location.
  dt[, x50 := plate_x - vx0 * t_plate - 0.5 * ax * t_plate^2]
  dt[, z50 := plate_z - vz0 * t_plate - 0.5 * az * t_plate^2]

  # Release: time and back-computed position (used as a sanity check below).
  dt[, y_release := 60.5 - release_extension]
  dt[, t_release := time_to_y(y_release, vy0, ay)]          # negative: before y = 50
  dt[, `:=`(
    x_release_calc = x50 + vx0 * t_release + 0.5 * ax * t_release^2,
    z_release_calc = z50 + vz0 * t_release + 0.5 * az * t_release^2
  )]
  dt[, flight_time := t_plate - t_release]

  # Decision point, defined in time before plate arrival.
  dt[, t_decision := t_plate - tau_decision]
  dt[, `:=`(
    x_decision = x50 + vx0 * t_decision + 0.5 * ax * t_decision^2,
    y_decision = Y_REF + vy0 * t_decision + 0.5 * ay * t_decision^2,
    z_decision = z50 + vz0 * t_decision + 0.5 * az * t_decision^2,
    vx_decision = vx0 + ax * t_decision,
    vy_decision = vy0 + ay * t_decision,
    vz_decision = vz0 + az * t_decision
  )]

  # Approach angles at the plate, in degrees (negative VAA = descending).
  dt[, `:=`(
    vaa = atan2(vz0 + az * t_plate, -(vy0 + ay * t_plate)) * 180 / pi,
    haa = atan2(vx0 + ax * t_plate, -(vy0 + ay * t_plate)) * 180 / pi
  )]

  invisible(dt)
}

# Where the pitch looked headed at the decision point.
# Takes the position and velocity tau seconds before plate arrival and carries
# them to the plate with gravity only, i.e. as if the pitch had no further
# spin-induced movement after the batter decided. Needs x50, z50, t_plate
# from add_trajectory_features().
#   late_x, late_z: actual plate location minus the projection = the break the
#   batter could not see before deciding.
G_FT <- 32.174  # ft/s^2

add_projected_location <- function(dt, tau) {
  dt[, `:=`(
    .t_d = t_plate - tau
  )]
  dt[, `:=`(
    proj_x = (x50 + vx0 * .t_d + 0.5 * ax * .t_d^2) + (vx0 + ax * .t_d) * tau,
    proj_z = (z50 + vz0 * .t_d + 0.5 * az * .t_d^2) + (vz0 + az * .t_d) * tau - 0.5 * G_FT * tau^2
  )]
  dt[, `:=`(
    late_x = plate_x - proj_x,
    late_z = plate_z - proj_z,
    proj_z_norm = (proj_z - sz_bot) / (sz_top - sz_bot),
    .t_d = NULL
  )]
  invisible(dt)
}

# Prints how well the back-computed release point matches Statcast's
# release_pos_x / release_pos_z. Large errors mean a unit or sign problem.
check_release_fit <- function(dt) {
  err_x <- dt$x_release_calc - dt$release_pos_x
  err_z <- dt$z_release_calc - dt$release_pos_z
  cat("Release point check (ft): calculated minus reported\n")
  print(rbind(
    x = quantile(err_x, c(.01, .25, .5, .75, .99), na.rm = TRUE),
    z = quantile(err_z, c(.01, .25, .5, .75, .99), na.rm = TRUE)
  ))
  invisible(NULL)
}

# Where were plate_x / plate_z measured? Savant changed this for 2026: before,
# at the front of home plate (y = 17/12 ft); from 2026, at the middle of the
# plate (y = 8.5/12 ft) to match ABS. For each candidate plane, back-computes
# the release point from the 9-parameter fit and compares it with the reported
# release_pos_x / release_pos_z. The right plane gives the smaller error.
PLATE_PLANES <- c(front = 17 / 12, middle = 8.5 / 12)
plate_plane_check <- function(dt) {
  rbindlist(lapply(names(PLATE_PLANES), function(p) {
    t_m <- time_to_y(PLATE_PLANES[[p]], dt$vy0, dt$ay)
    x50 <- dt$plate_x - dt$vx0 * t_m - 0.5 * dt$ax * t_m^2
    z50 <- dt$plate_z - dt$vz0 * t_m - 0.5 * dt$az * t_m^2
    t_r <- time_to_y(60.5 - dt$release_extension, dt$vy0, dt$ay)
    ex  <- 12 * (x50 + dt$vx0 * t_r + 0.5 * dt$ax * t_r^2 - dt$release_pos_x)
    ez  <- 12 * (z50 + dt$vz0 * t_r + 0.5 * dt$az * t_r^2 - dt$release_pos_z)
    data.table(plane = p, median_abs_err_in = median(sqrt(ex^2 + ez^2), na.rm = TRUE),
               p99_abs_err_in = quantile(sqrt(ex^2 + ez^2), .99, na.rm = TRUE))
  }))
}
