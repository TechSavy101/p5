# P5 system identification: Crazyflie velocity response (2026-12-09)

These numbers come from step and random-command flights of the real drone in the lab, flown through the
same `ros_node` runtime as the race. They are meant to replace the instant and no-delay dynamics in
training (`hover_dynamics.py`, `rl_race_env.py`). Valid for commanded speeds up to about 0.6 m/s.

## 1. Setup

- **Drone:** g1 (`/vicon/crazyfly_g1/crazyfly_g1`), with `fly.py --yaw-sign -1 --hold-altitude-m 0.7`.
  - `--yaw-sign -1` is confirmed for this drone and firmware. With +1, the yaw loop was unstable and the
    drone turned about 180°.
- **Runtime:** 15 Hz (dt = 1/15 s), action `Action("velocity","body_flu",[vx,vy,vz], yaw_rate)`.
  `vz` is integrated into an absolute altitude setpoint, as in race flights.
- **Probe:** `Code/sysid_probe.py`, run as a policy.
  - Step tests: ±A doublets of length T on body x, y, z and yaw rate.
  - Random test: 40 s of random smooth velocity and yaw-rate commands around the takeoff point.
- **Measured velocity:** `state.velocity_ms`, the runtime's finite difference of Vicon position.
  This is the same signal the policy sees, so the delay below includes that measurement lag.
- **Fitting:** `tools/fit_steps.py` (step tests) and `tools/validate_rand.py` (random runs).

## 2. Model

A first-order lag plus a pure delay, applied separately to each axis, at the 15 Hz tick:

```
v[k+1] = v[k] + (dt / tau) * (K * u[k - d] - v[k])        dt = 1/15 s
```

- `u` is the command, after the runtime's clipping and scaling.
- **x and y:** apply the model in the world frame. Rotate the body command by the yaw at tick k−d.
- **z:** `u` is the commanded `vz`.
- **yaw:** `u` is the commanded yaw rate.

Fitted by output-error least squares, testing d = 0..6 ticks and keeping the best. Data spoiled by Vicon
glitches (yaw flips and spikes, frozen poses) or crashes was masked or cut before fitting (section 6).

## 3. Results

### Recommended nominal values

| Axis | tau (s) | K | d (ticks) | d (ms) | Fit R² |
|---|---|---|---|---|---|
| vx, vy (body) | **0.153** | **0.886** | **3** | 200 | 0.95 (random runs) |
| vz | **0.33** | **1.11** | **4** | 267 | 0.92–0.97 |
| yaw rate | **0.24** (0.17–0.24) | **1.07** | **1** (1–2) | 67–133 | 0.71–0.94 |

### Step tests (18 tests, all passed the validity checks)

| Axis | Tests | Pooled tau | Pooled K | Pooled d | Pooled R² |
|---|---|---|---|---|---|
| bx | 6 (A = 0.15–0.60 m/s, T = 2 s) | 0.217 | 0.964 | 3 | 0.94 |
| by | 2 (A = 0.15, 0.30 m/s, T = 2 s) | 0.156 | 0.887 | 3 | 0.93 |
| bz | 4 (A = 0.30, 0.50 m/s) | 0.329 | 1.114 | 4 | 0.96 |
| yaw rate | 6 (A = 0.5, 1.0, 1.5 rad/s) | 0.242 | 1.069 | 1 | 0.91 |

Per test:

| Test | tau | K | d | R² |
|---|---|---|---|---|
| bx 0.15 (run 1) | 0.306 | 0.910 | 2 | 0.85 |
| bx 0.30 (run 1) | 0.261 | 0.942 | 2 | 0.96 |
| bx 0.15 (run 2) | 0.285 | 0.894 | 1 | 0.79 |
| bx 0.30 (run 2) | 0.220 | 0.934 | 3 | 0.95 |
| bx 0.50 (run 2) | 0.219 | 0.941 | 2 | 0.86 |
| bx 0.60 (run 2) | 0.232 | 1.004 | 3 | 0.96 |
| by 0.15 | 0.273 | 0.941 | 3 | 0.91 |
| by 0.30 | 0.137 | 0.880 | 3 | 0.94 |
| bz 0.30 ×2 | 0.316, 0.330 | 1.110, 1.096 | 4, 4 | 0.98, 0.98 |
| bz 0.50 ×2 | 0.332, 0.333 | 1.123, 1.119 | 4, 4 | 0.93, 0.97 |
| w 0.50 ×2 | 0.145, 0.096 | 0.902, 0.972 | 2, 3 | 0.76, 0.81 |
| w 1.00 ×2 | 0.233, 0.246 | 1.083, 1.056 | 1, 1 | 0.92, 0.92 |
| w 1.50 ×2 | 0.261, 0.233 | 1.132, 1.060 | 1, 1 | 0.93, 0.94 |

The small steps (0.15 m/s, 0.5 rad/s) are close to the hover noise floor, so their fits are the least reliable.

### Validation on random-command flights (data not used in the step fits)

Two flights: `rand_logs` (40 s complete) and `rand_logs_s3` (first 30.5 s; the end was cut off because of
a 54° Vicon flip). R² of the predicted velocity against the measured velocity:

| Model | vx | vy | vz | yaw rate |
|---|---|---|---|---|
| Step fit, y values (tau 0.156, K 0.887, d 3) | **0.951 / 0.946** | **0.965 / 0.952** | – | – |
| Step fit, x values (tau 0.217, K 0.964, d 3) | 0.929 / 0.921 | 0.937 / 0.914 | – | – |
| Step fit, z and yaw | – | – | **0.974 / 0.923** | **0.849 / 0.714** |
| Same tau and K, **no delay** (d = 0) | 0.73 / 0.66 | 0.78 / 0.74 | 0.70 / 0.58 | 0.82 / 0.70 |
| **Instant** (v = u, Wrapper's SimDrone) | 0.07 / −0.15 | 0.18 / 0.03 | −0.25 / −0.61 | 0.45 / 0.44 |
| Refit on the random run itself | 0.951 / 0.946 | 0.965 / 0.952 | 0.974 / 0.923 | 0.850 / 0.718 |

Refit on the random runs: x/y tau 0.154 / 0.152, K 0.883 / 0.889, d 3 in both flights. z tau 0.327 / 0.331,
K 1.12 / 1.09, d 4. Yaw tau 0.177 / 0.172, K 1.04 / 1.02, d 2.

Velocity RMSE with the nominal model: about 0.045–0.055 m/s (x, y), 0.022–0.029 m/s (z), 0.19–0.22 rad/s (yaw).

### Hover noise and timing

| Quantity | Value |
|---|---|
| Position std in hover (x, y, z) | 3.7, 2.8, 2.3 mm |
| Velocity std in hover (x, y, z) | 0.015, 0.010, 0.011 m/s |
| Yaw std in hover | 0.96° |
| Runtime work per tick (median / p95 / max) | 15.7 / 19.9 / 25.1 ms |
| Render (median / p95 / max) | 8.7 / 12.0 / 15.8 ms |
| `act()` of the probe (median / p95 / max) | 4.4 / 5.2 / 7.5 ms |
| Vicon pose latency (median / p95 / max) | 6.9 / 7.4 / 23.6 ms |

The tick period is 66.7 ms, so the budget left for a real policy is about 50 ms.

## 4. What this means

1. **The delay matters most.** x and y respond about 200 ms (3 ticks) after the command, z about 267 ms
   (4 ticks). Without the delay, R² falls from about 0.95 to 0.66–0.78. With an instant model it is about 0.
   A policy trained on instant or no-delay dynamics will overshoot and oscillate on the real drone.
2. **x and y are the same.** The random runs give the same values for both: tau 0.153 s, K 0.886. The pooled
   x-step value (tau 0.217, K 0.964) predicts the random runs worse. The x steps have a slow tail, mostly in
   the small, noisy 0.15 m/s steps. Use the y and random-run values as nominal, and cover 0.22 in the
   randomization range.
3. **x/y gain is under 1** (about 0.89): the drone settles at about 89% of the commanded speed.
4. **z gain is over 1** (about 1.11): the drone climbs and descends about 11% faster than commanded. This is
   real, not a fitting artefact. With K = 1 the fit is slightly worse (R² 0.962 vs 0.974).
5. **Yaw is fast** (delay 1–2 ticks), with gain close to 1. Small yaw-rate commands (0.5 rad/s) fit poorly
   because of Vicon yaw jitter.
6. **Speed range:** validated up to 0.6 m/s horizontal and 0.5 m/s vertical. Above about 0.65 m/s the
   firmware's 20° tilt cap and acceleration limits may make the response non-linear, which this model does
   not include.

## 5. Comparison with Alec's model (`fd982a8`)

### What it has

| Item | How |
|---|---|
| Physical drone model | crazyflow physics (Mellinger attitude, rotor dynamics) with `HoverModeController` copying the firmware's 100 Hz hover loop |
| Tilt, overshoot, sag in turns | yes, from that physics |
| Command path | the runtime's own functions (clip, ×1.5, norm limit, vz integrated into an altitude setpoint) |
| Measured velocity | finite difference of position, as the runtime does |
| Layout randomization | windows moved and turned, random holes in the unknown window |
| Perception noise | `LayoutNoise`: one offset per board, plus jitter that grows with range |
| Other | random starts, start-heading jitter, acceleration and action-rate penalties |

### What it doesn't have

| Missing | Why it matters |
|---|---|
| **Command delay** (radio, firmware, Vicon) | measured 3–4 ticks (200–267 ms); the biggest gap |
| **Dynamics randomization** (gains, mass, tau, K, delay) | trains on one drone only, so the policy overfits to it |
| **State noise** on position, velocity, yaw | real hover noise: 3 mm, 0.015 m/s, 1° |
| **Yaw glitches** | real flights had 8–54° Vicon flips |
| **Battery sag** | the real drone sank on low batteries |
| **The right drone** | the model is crazyflow `cf21B_500` (43.4 g); ours is a Crazyflie 2.1+ |

### Assumed vs measured

Alec's values are firmware defaults. The tau values in his column are our estimates from those gains, not
numbers his code states.

| Parameter | Alec (assumed) | Measured | Effect |
|---|---|---|---|
| x/y tau | ≈ 0.23 s (from kp 25°/(m/s): tau ≈ 1/(g·kp)) | **0.153 s** | his drone responds about 50% slower |
| x/y K | ≈ 1 (the integral term removes steady-state error) | **0.886** | ours settles at about 89% of the command |
| x/y delay | ≈ 0, apart from attitude lag and the half-tick finite-difference lag | **3 ticks / 200 ms** | not modelled; the main cause of oscillation on the real drone |
| z tau | position loop kp 2 (≈ 0.5 s), reduced by ki 0.5 | **0.33 s** | roughly similar |
| z K | ≈ 1 | **1.11** | ours climbs and descends about 11% more than commanded |
| z delay | ≈ 0 | **4 ticks / 267 ms** | not modelled |
| yaw | near instant, K = 1 | **tau 0.17–0.24, K 1.07, d 1–2** | small difference, low risk |
| Hover thrust | 36000 PWM base, 43.4 g | not measured | unknown error |
| `ACTION_HISTORY` | 2 (its comment says the loop lags about 0.25 s, about 4 frames) | delay alone is 3–4 ticks | 2 past actions can't hold the commands still in flight; use at least 4 |
| `ACTION_SCALE` | 1.5 m/s | validated only up to 0.6 m/s | the response above about 0.65 m/s is unmeasured |

**Bottom line:** the firmware-based structure is sound, but its numbers are assumptions. Compared with that
model, the real drone responds **faster** on x/y, **settles short** of the commanded x/y speed, **overshoots**
the commanded climb rate, and reacts after a **200–267 ms delay** that the model doesn't include.

**Two options:**
1. **Simplest:** replace `HoverModeController` with the measured first-order + delay model (section 2) and
   randomize its values. It is fast and validated at R² 0.95.
2. **Keep the physics:** put a delay buffer of 3–4 ticks in front of it, raise `kp_vxy` to about 38°/(m/s)
   (tau ≈ 0.15 s), and randomize the gains and the delay.

## 6. Changes suggested for training (Alec's branch, `fd982a8`)

| Item | Now | Suggested |
|---|---|---|
| Plant | `HoverModeController` (firmware gains, x/y tau ≈ 0.23 s) or SimDrone (instant) | Add the first-order + delay model above as a plant option |
| Command delay | none | d = 3 (x/y), 4 (z), 1–2 (yaw) ticks |
| Dynamics randomization | none | per episode, table below |
| `ACTION_SCALE` | 1.5 m/s | **0.6 m/s** (the range we have data for) |
| `ACTION_HISTORY` | 2 | **at least 4** (more than the 3–4 tick delay, so the policy knows what is still pending) |
| Observation noise | ? | velocity about 0.015 m/s, position about 3 mm, yaw about 1° |
| Yaw glitches | – | occasional yaw spikes of 8–20° for 1–3 ticks (see section 7) |

Randomization ranges, sampled once per episode:

| Axis | tau (s) | K | d (ticks) |
|---|---|---|---|
| x, y | 0.12–0.25 | 0.83–0.97 | 2–4 |
| z | 0.28–0.38 | 1.00–1.15 | 3–5 |
| yaw | 0.12–0.28 | 0.95–1.10 | 1–2 |

Sample x and y separately or together; the data shows them equal. Keep `MAX_YAW_RATE` = 90°/s; we tested up to
1.5 rad/s (86°/s).

Reference implementation, per axis:

```python
class LagDelay:
    def __init__(self, tau, K, d, dt=1/15):
        self.a, self.K = dt / tau, K
        self.buf = [0.0] * (d + 1)          # past commands, oldest first
        self.v = 0.0
    def step(self, u):
        self.buf.append(u); u_d = self.buf.pop(0)   # u[k - d]
        self.v += self.a * (self.K * u_d - self.v)
        return self.v
```

For x and y, keep the delay buffer in the body frame and rotate the delayed command by the yaw at that tick
(or buffer the world-frame command). The random-run validation did the latter.

## 7. Lab issues to know about

- **Vicon glitches are the main risk.** The g1 rigid body is rotationally ambiguous, so yaw sometimes jumps.
  It happens anywhere, and most often at x ≈ 0.8–1.9 m.
  - `ros_node` rejects only flips over 45° (`MIN_FLIP_DEG`). Smaller jumps reach both the policy and the
    onboard estimator and can make the drone lurch.
  - Several runs ended with mocap loss or a 20–54° flip.
  - Fix: make the marker layout asymmetric and recreate the rigid body. Also make the policy tolerant to
    short yaw spikes.
- **Battery sag:** low batteries made the drone sink right after takeoff. Use a fresh battery for each
  real attempt.
- **Data excluded from the fit:** runs on drone g3, all runs with yaw sign +1, runs that lost mocap before the
  first test, and the dry run. In the runs that were kept, glitches were handled as follows:
  - spikes of 20° or less, lasting at most 3 ticks: masked for ±2 ticks;
  - frozen yaw: masked;
  - severe glitches: the test was cut before the glitch.

  At most 25% of a test was masked.

## 8. Files (branch `vish`, P5 repo)

- `Code/sysid_probe.py`: the probe policy (v3.3).
- `tools/fit_steps.py`: step fits. Output: `lab_data/fit/fit_summary.json`, `lab_data/fit/fits.png`.
- `tools/validate_rand.py`: random-run validation. Output:
  `lab_data/fit/rand_validation_{rand_logs,rand_logs_s3}.{json,png}`.
- `tools/probe_offline.py`: offline test of the probe on the same plant model.
- Raw logs: `lab_logs/`, `logs1/`.
