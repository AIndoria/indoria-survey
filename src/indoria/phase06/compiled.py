"""Compiled (Numba) production kernels for the Phase 06 physical refit.

Authorized boundary (implementation specification, "Compiled production path"):

* A1: fixed-step batched DOP853 bucket kernel (stages, state/sensitivity RHS, packed-DE440
  Clenshaw evaluation, embedded error/control norms, dense-output polynomial).
* A2: the scalar-oracle physical RHS, in the bitwise-compatible BLAS-routed variant only. The
  rejected non-bitwise variant is intentionally absent.
* A3: ``_physical_derivative`` for the batched path.
* A4: the observation-model kernel (dense sampling, retarded light-time fixed point, final
  equation check, retarded-sensitivity correction, direction Jacobian, gnomonic residual/Jacobian).

Constraints: ``numba.njit(cache=True)``, nopython, float64, ``fastmath=False``, no ``parallel``, no
``prange``, one thread, contiguous arrays, integer status codes. Nothing here evaluates physical or
scientific gates, LM control, damping or batch formation. Kernel failures are never translated by
this module: callers reproduce the original typed exception through the retained reference
implementation, so failure types and messages are those of the validated NumPy code.

Provenance: ported from the reviewer-retained prototype in planning
``reports/evidence/phase06/stage1-observation-kernel-prototype-2026-11-18`` (planning commit
c916ae67b6174e1d28f650bd7474df036f49cc7d, manifest SHA-256
525f534fd0814f50b6135ed2b6fd48ec279dacce3274a7454e41aeef703857a9). Source SHA-256:
  nb_kernel.py 82bb14ee9f7962a6a7eced72cb976cd7e99badc9185d3b5b954f6f5bcfca18b4
  nb_scalar.py 4f628c6b79b1f2e1b9b7177785c975c440b6456342c3fd902c6af46f851e33cd
  nb_obs_kernel.py 2cd0eeb11886907f217cde88159f73c617c849002dd4dd37a4fae49686dab6cf
  nb_integrate.py 7a47c8c5f48176e377bd6aec64acf4e1d76fef010ceef3625c835db33f78c104
  nb_obs.py a47460374e73b3bbeb4be1e51f4cfc80ef48334fe5245c62a8a06d46ba9ea2d4
"""

from __future__ import annotations

import math
import os

# One-thread contract. These must be set before Numba/NumPy start any thread pools; they are
# defaults only, and ``require_single_thread`` verifies the effective configuration.
for _name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_name, "1")

import numpy as np

try:
    from numba import njit
    from numba.typed import List
except ImportError as error:  # fail closed: never silently use the slow NumPy production path
    raise RuntimeError(
        "numba is required for the Phase 06 physical path (compiled production kernels)"
    ) from error
from scipy.integrate._ivp import dop853_coefficients as _dop

AU_KM = 149597870.7
C_KM_S = 299_792.458
SECONDS_PER_DAY = 86400.0
A = np.ascontiguousarray(_dop.A, dtype=np.float64)
B = np.ascontiguousarray(_dop.B, dtype=np.float64)
C = np.ascontiguousarray(_dop.C, dtype=np.float64)
D = np.ascontiguousarray(_dop.D, dtype=np.float64)
E3 = np.ascontiguousarray(_dop.E3, dtype=np.float64)
E5 = np.ascontiguousarray(_dop.E5, dtype=np.float64)
BODY_FORCE_ORDER = (10, 1, 2, 399, 301, 4, 5, 6, 7, 8)
SEGMENT_KEYS = (
    (0, 10),
    (0, 1),
    (0, 2),
    (0, 3),
    (3, 399),
    (3, 301),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (0, 8),
)
# body column -> (segment a, segment b or -1)
BODY_SEGMENTS = np.asarray(
    [[0, -1], [1, -1], [2, -1], [3, 4], [3, 5], [6, -1], [7, -1], [8, -1], [9, -1], [10, -1]],
    dtype=np.int64,
)

OBSERVATION_MESSAGES = {
    1: "batched_propagation_sample_shape_invalid",
    2: "physical_propagation_extrapolation_forbidden",
    3: "physical_propagation_direction_not_available",
    4: "light_time_failed_to_converge_in_batched_fit",
    5: "light_time_final_equation_not_converged",
    6: "light_time_jacobian_denominator_invalid",
    7: "light_time_range_invalid",
    8: "predicted_direction_outside_observation_chart",
}

_PACKED: dict[int, tuple] = {}


def pack_assets(assets) -> tuple:
    """Return contiguous packed-DE440 segment arrays and the GM vector (cached per assets object)."""
    hit = _PACKED.get(id(assets))
    if hit is not None and hit[0] is assets:
        return hit[1]
    coefs = List()
    meta = np.empty((len(SEGMENT_KEYS), 3), dtype=np.float64)  # initial_jd, interval, span
    for index, key in enumerate(SEGMENT_KEYS):
        segment = assets.segments[key]
        coefs.append(np.ascontiguousarray(segment.coefficients_km, dtype=np.float64))
        meta[index] = (
            segment.initial_jd,
            segment.interval_days,
            segment.end_jd - segment.initial_jd,
        )
    gm = np.asarray([assets.gm_km3_s2[body] for body in BODY_FORCE_ORDER], dtype=np.float64)
    packed = (coefs, meta, gm)
    _PACKED[id(assets)] = (assets, packed)
    return packed


# ---------------------------------------------------------------- A1: dynamics kernel


@njit(cache=True)
def _segment_position(coef, initial, interval, span, jd1, jd2, out):
    delta = (jd1 - initial) + jd2
    if delta < -1e-10 or delta > span + 1e-10:
        return 1
    if delta < 0.0:
        delta = 0.0
    elif delta > span:
        delta = span
    raw = delta / interval
    index = math.floor(raw)
    nrec = coef.shape[0]
    if index == nrec:
        index -= 1
        fraction = 1.0
    else:
        fraction = raw - index
    if index < 0 or index >= nrec:
        return 2
    x = 2.0 * fraction - 1.0
    ncoef = coef.shape[2]
    for axis in range(3):
        b1 = 0.0
        b2 = 0.0
        for order in range(ncoef - 1, 0, -1):
            b0 = coef[index, axis, order] + 2.0 * x * b1 - b2
            b2 = b1
            b1 = b0
        out[axis] = coef[index, axis, 0] + x * b1 - b2
    return 0


@njit(cache=True)
def _rhs_one(
    seconds, values, jd1, jd2e, coefs, meta, gm, body_segments, p, out, scratch_body, seg_buf
):
    jd2 = jd2e + seconds / SECONDS_PER_DAY
    # segment evaluation, each needed segment once (matches the per-call cache)
    for k in range(meta.shape[0]):
        status = _segment_position(
            coefs[k], meta[k, 0], meta[k, 1], meta[k, 2], jd1, jd2, seg_buf[k]
        )
        if status != 0:
            return 10 + status
    px = values[0] * AU_KM
    py = values[1] * AU_KM
    pz = values[2] * AU_KM
    ax = 0.0
    ay = 0.0
    az = 0.0
    t00 = 0.0
    t01 = 0.0
    t02 = 0.0
    t11 = 0.0
    t12 = 0.0
    t22 = 0.0
    nb = body_segments.shape[0]
    for b in range(nb):
        sa = body_segments[b, 0]
        sb = body_segments[b, 1]
        if sb < 0:
            bx = seg_buf[sa, 0]
            by = seg_buf[sa, 1]
            bz = seg_buf[sa, 2]
        else:
            bx = seg_buf[sa, 0] + seg_buf[sb, 0]
            by = seg_buf[sa, 1] + seg_buf[sb, 1]
            bz = seg_buf[sa, 2] + seg_buf[sb, 2]
        dx = bx - px
        dy = by - py
        dz = bz - pz
        d2 = dx * dx + dy * dy + dz * dz
        if not math.isfinite(d2) or d2 < 1e-6:
            return 1
        ir3 = d2**-1.5
        g = gm[b]
        ax += g * ir3 * dx
        ay += g * ir3 * dy
        az += g * ir3 * dz
        if p:
            ir5 = ir3 / d2
            t00 += g * (3.0 * dx * dx * ir5 - ir3)
            t01 += g * (3.0 * dx * dy * ir5)
            t02 += g * (3.0 * dx * dz * ir5)
            t11 += g * (3.0 * dy * dy * ir5 - ir3)
            t12 += g * (3.0 * dy * dz * ir5)
            t22 += g * (3.0 * dz * dz * ir5 - ir3)
    vscale = 30.0 / AU_KM
    out[0] = values[3] * vscale
    out[1] = values[4] * vscale
    out[2] = values[5] * vscale
    out[3] = ax / 30.0
    out[4] = ay / 30.0
    out[5] = az / 30.0
    if p:
        tscale = AU_KM / 30.0
        s00 = t00 * tscale
        s01 = t01 * tscale
        s02 = t02 * tscale
        s11 = t11 * tscale
        s12 = t12 * tscale
        s22 = t22 * tscale
        for k in range(p):
            r0 = values[6 + 0 * p + k]
            r1 = values[6 + 1 * p + k]
            r2 = values[6 + 2 * p + k]
            out[6 + 0 * p + k] = vscale * values[6 + 3 * p + k]
            out[6 + 1 * p + k] = vscale * values[6 + 4 * p + k]
            out[6 + 2 * p + k] = vscale * values[6 + 5 * p + k]
            out[6 + 3 * p + k] = s00 * r0 + s01 * r1 + s02 * r2
            out[6 + 4 * p + k] = s01 * r0 + s11 * r1 + s12 * r2
            out[6 + 5 * p + k] = s02 * r0 + s12 * r1 + s22 * r2
    return 0


@njit(cache=True)
def _control_norm(err, start, end, lo, hi, atol_vec, atol_const, use_vec):
    acc = 0.0
    mx = 0.0
    n = hi - lo
    for d in range(lo, hi):
        a = atol_vec[d] if use_vec else atol_const
        s = a + 1e-11 * max(abs(start[d]), abs(end[d]))
        z = err[d] / s
        acc += z * z
        mx = max(mx, abs(z))
    rms = math.sqrt(acc / n)
    return max(rms, mx / 3.0)


@njit(cache=True)
def integrate_bucket(
    y0, jd1, jd2, h, step_count, p, coefs, meta, gm, body_segments, state_atol, A, B, C, D, E3, E5
):
    m, w = y0.shape
    steps_y0 = np.empty((step_count, m, w))
    poly = np.empty((step_count, 7, m, w))
    failing = np.zeros(m, dtype=np.bool_)
    max_state = np.zeros(m)
    max_sens = np.zeros(m)
    status = np.zeros(m, dtype=np.int64)
    K = np.empty((16, w))
    cur = np.empty(w)
    trial = np.empty(w)
    nxt = np.empty(w)
    err = np.empty(w)
    scratch = np.empty((10, 3))
    seg_buf = np.empty((meta.shape[0], 3))
    for c in range(m):
        for d in range(w):
            cur[d] = y0[c, d]
        for s_i in range(step_count):
            t0 = s_i * h
            for d in range(w):
                steps_y0[s_i, c, d] = cur[d]
            st = _rhs_one(
                t0, cur, jd1[c], jd2[c], coefs, meta, gm, body_segments, p, K[0], scratch, seg_buf
            )
            if st:
                status[c] = st
                break
            for stage in range(1, 12):
                for d in range(w):
                    inc = 0.0
                    for j in range(stage):
                        inc += A[stage, j] * K[j, d]
                    trial[d] = cur[d] + h * inc
                st = _rhs_one(
                    t0 + C[stage] * h,
                    trial,
                    jd1[c],
                    jd2[c],
                    coefs,
                    meta,
                    gm,
                    body_segments,
                    p,
                    K[stage],
                    scratch,
                    seg_buf,
                )
                if st:
                    break
            if st:
                status[c] = st
                break
            for d in range(w):
                inc = 0.0
                for j in range(12):
                    inc += B[j] * K[j, d]
                nxt[d] = cur[d] + h * inc
            st = _rhs_one(
                t0 + h,
                nxt,
                jd1[c],
                jd2[c],
                coefs,
                meta,
                gm,
                body_segments,
                p,
                K[12],
                scratch,
                seg_buf,
            )
            if st:
                status[c] = st
                break
            for d in range(w):
                e5 = 0.0
                e3 = 0.0
                for j in range(13):
                    e5 += E5[j] * K[j, d]
                    e3 += E3[j] * K[j, d]
                e5 *= h
                e3 *= h
                den = math.hypot(abs(e5), 0.1 * abs(e3))
                corr = abs(e5) / den if den > 0 else 0.0
                err[d] = e5 * corr
            se = _control_norm(err, cur, nxt, 0, 6, state_atol, 0.0, True)
            max_state[c] = max(max_state[c], se)
            ok = se <= 1.0
            if p:
                ze = _control_norm(err, cur, nxt, 6, w, state_atol, 1e-12, False)
                max_sens[c] = max(max_sens[c], ze)
                ok = ok and ze <= 1.0
            if not ok:
                failing[c] = True
            for stage in range(13, 16):
                for d in range(w):
                    inc = 0.0
                    for j in range(stage):
                        inc += A[stage, j] * K[j, d]
                    trial[d] = cur[d] + h * inc
                st = _rhs_one(
                    t0 + C[stage] * h,
                    trial,
                    jd1[c],
                    jd2[c],
                    coefs,
                    meta,
                    gm,
                    body_segments,
                    p,
                    K[stage],
                    scratch,
                    seg_buf,
                )
                if st:
                    break
            if st:
                status[c] = st
                break
            for d in range(w):
                delta = nxt[d] - cur[d]
                poly[s_i, 0, c, d] = delta
                poly[s_i, 1, c, d] = h * K[0, d] - delta
                poly[s_i, 2, c, d] = 2.0 * delta - h * (K[12, d] + K[0, d])
                for i in range(4):
                    acc = 0.0
                    for j in range(16):
                        acc += D[i, j] * K[j, d]
                    poly[s_i, 3 + i, c, d] = h * acc
            for d in range(w):
                cur[d] = nxt[d]
    return steps_y0, poly, failing, max_state, max_sens, status


# ---------------------------------------------------------------- A2/A3: scalar oracle


@njit(cache=True)
def _chebval(x, c):
    n = c.shape[0]
    if n == 1:
        return c[0]
    if n == 2:
        return c[0] + c[1] * x
    x2 = 2 * x
    c0 = c[n - 2]
    c1 = c[n - 1]
    for i in range(3, n + 1):
        tmp = c0
        c0 = c[n - i] - c1
        c1 = tmp + c1 * x2
    return c0 + c1 * x


@njit(cache=True)
def _segment_scalar(coef, initial, interval, span, jd1, jd2, out):
    delta = (jd1 - initial) + jd2
    if delta < -1e-10 or delta > span + 1e-10:
        return 1
    raw = delta / interval
    index = math.floor(raw)
    nrec = coef.shape[0]
    if index == nrec:
        index -= 1
        fraction = 1.0
    else:
        fraction = raw - index
    if index < 0 or index >= nrec:
        return 2
    x = 2.0 * fraction - 1.0
    for axis in range(3):
        out[axis] = _chebval(x, coef[index, axis])
    return 0


@njit(cache=True)
def body_positions(jd1, jd2, coefs, meta, body_segments, out):
    seg = np.empty((meta.shape[0], 3))
    for k in range(meta.shape[0]):
        st = _segment_scalar(coefs[k], meta[k, 0], meta[k, 1], meta[k, 2], jd1, jd2, seg[k])
        if st:
            return st
    for b in range(body_segments.shape[0]):
        sa = body_segments[b, 0]
        sb = body_segments[b, 1]
        for i in range(3):
            out[b, i] = seg[sa, i] if sb < 0 else seg[sa, i] + seg[sb, i]
    return 0


@njit(cache=True)
def physical_derivative(jd1, jd2, pos, vel, coefs, meta, gm, body_segments, out):
    bp = np.empty((10, 3))
    st = body_positions(jd1, jd2, coefs, meta, body_segments, bp)
    if st:
        return 10 + st
    acc = np.zeros(3)
    for b in range(10):
        d0 = bp[b, 0] - pos[0]
        d1 = bp[b, 1] - pos[1]
        d2 = bp[b, 2] - pos[2]
        r2 = d0 * d0 + d1 * d1 + d2 * d2
        if not math.isfinite(r2) or r2 < 1e-6:
            return 1
        den = r2**1.5
        acc[0] += gm[b] * d0 / den
        acc[1] += gm[b] * d1 / den
        acc[2] += gm[b] * d2 / den
    out[0] = vel[0]
    out[1] = vel[1]
    out[2] = vel[2]
    out[3] = acc[0]
    out[4] = acc[1]
    out[5] = acc[2]
    return 0


@njit(cache=True)
def scalar_rhs_blas(seconds, y, jd1, jd2e, coefs, meta, gm, body_segments, with_sens, result):
    """Variant routing the dot product and 6x6 product through BLAS (as NumPy does)
    and using libm pow for r**5, r**3 (as CPython float.__pow__ does)."""
    bp = np.empty((10, 3))
    st = body_positions(jd1, jd2e + seconds / SECONDS_PER_DAY, coefs, meta, body_segments, bp)
    if st:
        return 10 + st
    position = np.empty(3)
    position[0] = y[0] * AU_KM
    position[1] = y[1] * AU_KM
    position[2] = y[2] * AU_KM
    acc = np.zeros(3)
    tidal = np.zeros((3, 3))
    disp = np.empty(3)
    for b in range(10):
        for i in range(3):
            disp[i] = bp[b, i] - position[i]
        r2 = np.dot(disp, disp)
        if not math.isfinite(r2) or r2 < 1e-6:
            return 1
        r = math.sqrt(r2)
        g = gm[b]
        den = r2 * r
        for i in range(3):
            acc[i] += g * disp[i] / den
        if with_sens:
            r5 = math.pow(r, 5.0)
            r3 = math.pow(r, 3.0)
            for i in range(3):
                for j in range(3):
                    t = 3.0 * (disp[i] * disp[j]) / r5
                    t = t - (1.0 if i == j else 0.0) / r3
                    tidal[i, j] += g * t
    vs = 30.0 / AU_KM
    for i in range(3):
        result[i] = vs * y[3 + i]
        result[3 + i] = acc[i] / 30.0
    if with_sens:
        a = np.zeros((6, 6))
        for i in range(3):
            a[i, 3 + i] = 1.0 * vs
            for j in range(3):
                a[3 + i, j] = tidal[i, j] * AU_KM / 30.0
        phi = np.ascontiguousarray(y[6:]).reshape((6, 6))
        prod = np.dot(a, phi)
        for i in range(6):
            for k in range(6):
                result[6 + i * 6 + k] = prod[i, k]
    return 0


# ---------------------------------------------------------------- A4: observation kernel


@njit(cache=True)
def _sample_all(seconds, init, fb, frow, fcov, bb, brow, bcov, Y0s, Ps, hs, nsteps, fallback, out):
    """Sample every trajectory at its own time (allow_fallback=True semantics).
    Returns 0, or the error code the NumPy sample() would raise for this call."""
    n = seconds.shape[0]
    w = out.shape[1]
    for i in range(n):
        if not math.isfinite(seconds[i]):
            return 1
    extrap = False
    for i in range(n):
        t = seconds[i]
        for d in range(w):
            out[i, d] = np.nan
        if t == 0.0:
            for d in range(w):
                out[i, d] = init[i, d]
            continue
        if t > 0.0:
            b = fb[i]
            row = frow[i]
            cov = fcov[i]
        else:
            b = bb[i]
            row = brow[i]
            cov = bcov[i]
        if b < 0:
            continue
        if abs(t) > cov + 1e-9:
            extrap = True
            continue
        h = hs[b]
        interval = int(math.floor(abs(t) / abs(h)))  # noqa: RUF046
        interval = max(interval, 0)
        interval = min(interval, nsteps[b] - 1)
        t0 = interval * h
        x = (t - t0) / h
        y0 = Y0s[b]
        P = Ps[b]
        for d in range(w):
            value = 0.0
            for k in range(7):
                value += P[interval, 6 - k, row, d]
                if k % 2 == 0:
                    value *= x
                else:
                    value *= 1.0 - x
            out[i, d] = y0[interval, row, d] + value
    if extrap:
        return 2
    for i in range(n):
        t = seconds[i]
        used = t == 0.0 or (t > 0.0 and fb[i] >= 0) or (t < 0.0 and bb[i] >= 0)
        if used:
            for d in range(w):
                if not math.isfinite(out[i, d]):
                    return 3
        elif not fallback[i]:
            return 3
    return 0


@njit(cache=True)
def _norm3(a0, a1, a2):
    return math.sqrt(a0 * a0 + a1 * a1 + a2 * a2)


@njit(cache=True)
def predict_observations(
    offsets,
    successful,
    fallback,
    observer_pos,
    directions,
    east,
    north,
    init,
    fb,
    frow,
    fcov,
    bb,
    brow,
    bcov,
    Y0s,
    Ps,
    hs,
    nsteps,
    p,
    raw_residual,
    raw_jacobian,
):
    """Fill raw_residual (n, 2E) and raw_jacobian (n, 2E, p) for successful rows.
    Returns (code, observation_index, light_iterations)."""
    n = offsets.shape[0]
    E = offsets.shape[1]
    w = init.shape[1]
    vals = np.empty((n, w))
    emission = np.empty(n)
    converged = np.zeros(n, dtype=np.bool_)
    iterations = np.zeros(n, dtype=np.int64)
    distance = np.empty(n)
    updated = np.empty(n)
    valid = np.zeros(n, dtype=np.bool_)
    n_success = 0
    for i in range(n):
        if successful[i]:
            n_success += 1
    light = 0
    unit = np.empty((n, 3))
    dist_f = np.empty(n)
    djac = np.empty((n, 3, p))
    retarded = np.empty((3, p))
    demis = np.empty(p)
    jrow = np.empty(3)
    jcol = np.empty(3)
    for e in range(E):
        ox = observer_pos[e, 0]
        oy = observer_pos[e, 1]
        oz = observer_pos[e, 2]
        # reception sample (fallback rows sampled at 0.0)
        rst = np.empty(n)
        for i in range(n):
            rst[i] = offsets[i, e] if successful[i] else 0.0
        code = _sample_all(
            rst, init, fb, frow, fcov, bb, brow, bcov, Y0s, Ps, hs, nsteps, fallback, vals
        )
        if code:
            return code, e, light
        for i in range(n):
            if successful[i]:
                r0 = vals[i, 0] * AU_KM - ox
                r1 = vals[i, 1] * AU_KM - oy
                r2 = vals[i, 2] * AU_KM - oz
                emission[i] = offsets[i, e] - _norm3(r0, r1, r2) / C_KM_S
            else:
                emission[i] = offsets[i, e]
            converged[i] = False
            iterations[i] = 0
        for iteration in range(1, 13):
            code = _sample_all(
                emission, init, fb, frow, fcov, bb, brow, bcov, Y0s, Ps, hs, nsteps, fallback, vals
            )
            if code:
                return code, e, light
            for i in range(n):
                r0 = vals[i, 0] * AU_KM - ox
                r1 = vals[i, 1] * AU_KM - oy
                r2 = vals[i, 2] * AU_KM - oz
                dd = _norm3(r0, r1, r2)
                distance[i] = dd
                valid[i] = math.isfinite(dd) and dd > 0.0
                updated[i] = offsets[i, e] - dd / C_KM_S
            for i in range(n):
                newly = (
                    valid[i]
                    and (not converged[i])
                    and abs(updated[i] - emission[i]) <= 1e-6
                    and not fallback[i]
                )
                if (not converged[i]) and valid[i]:
                    iterations[i] = iteration
                if newly:
                    emission[i] = updated[i]
                    converged[i] = True
                elif (not converged[i]) and valid[i]:
                    emission[i] = updated[i]
            done = True
            for i in range(n):
                if not (converged[i] or fallback[i]):
                    done = False
                    break
            if done:
                break
        for i in range(n):
            if (not converged[i]) and (not fallback[i]):
                return 4, e, light
        if n_success:
            code = _sample_all(
                emission, init, fb, frow, fcov, bb, brow, bcov, Y0s, Ps, hs, nsteps, fallback, vals
            )
            if code:
                return code, e, light
            # pass 1: final retarded-equation check over successful rows
            for i in range(n):
                if not successful[i]:
                    continue
                r0 = vals[i, 0] * AU_KM - ox
                r1 = vals[i, 1] * AU_KM - oy
                r2 = vals[i, 2] * AU_KM - oz
                dd = _norm3(r0, r1, r2)
                dist_f[i] = dd
                unit[i, 0] = r0 / dd
                unit[i, 1] = r1 / dd
                unit[i, 2] = r2 / dd
                final_update = offsets[i, e] - dd / C_KM_S
                if abs(final_update - emission[i]) > 1e-6:
                    return 5, e, light
            # pass 2: Jacobian denominator over successful rows
            for i in range(n):
                if not successful[i]:
                    continue
                v0 = vals[i, 3] * 30.0
                v1 = vals[i, 4] * 30.0
                v2 = vals[i, 5] * 30.0
                den = C_KM_S + (unit[i, 0] * v0 + unit[i, 1] * v1 + unit[i, 2] * v2)
                if den <= 0.0 or not math.isfinite(den):
                    return 6, e, light
            # retarded sensitivity and direction Jacobian (computed before the per-row loop, as in NumPy)
            for i in range(n):
                if not successful[i]:
                    continue
                v = (vals[i, 3] * 30.0, vals[i, 4] * 30.0, vals[i, 5] * 30.0)
                u0 = unit[i, 0]
                u1 = unit[i, 1]
                u2 = unit[i, 2]
                den = C_KM_S + (u0 * v[0] + u1 * v[1] + u2 * v[2])
                for q in range(p):
                    s0 = vals[i, 6 + 0 * p + q] * AU_KM
                    s1 = vals[i, 6 + 1 * p + q] * AU_KM
                    s2 = vals[i, 6 + 2 * p + q] * AU_KM
                    demis[q] = -(u0 * s0 + u1 * s1 + u2 * s2) / den
                    retarded[0, q] = s0 + v[0] * demis[q]
                    retarded[1, q] = s1 + v[1] * demis[q]
                    retarded[2, q] = s2 + v[2] * demis[q]
                for a in range(3):
                    ua = unit[i, a]
                    for q in range(p):
                        acc = 0.0
                        for b in range(3):
                            pab = (1.0 if a == b else 0.0) - ua * unit[i, b]
                            if b == 0:
                                acc = pab * retarded[b, q]
                            else:
                                acc = acc + pab * retarded[b, q]
                        djac[i, a, q] = acc / dist_f[i]
            # pass 3: per successful row, in index order
            obs = directions[e]
            ea = east[e]
            no = north[e]
            for i in range(n):
                if not successful[i]:
                    continue
                if not (
                    math.isfinite(unit[i, 0])
                    and math.isfinite(unit[i, 1])
                    and math.isfinite(unit[i, 2])
                ):
                    return 7, e, light
                jrow[0] = unit[i, 0]
                jrow[1] = unit[i, 1]
                jrow[2] = unit[i, 2]
                den = np.dot(jrow, obs)
                if den <= 0.0:
                    return 8, e, light
                num0 = np.dot(jrow, ea)
                num1 = np.dot(jrow, no)
                raw_residual[i, 2 * e] = num0 / den
                raw_residual[i, 2 * e + 1] = num1 / den
                den2 = math.pow(den, 2.0)
                for q in range(p):
                    jcol[0] = djac[i, 0, q]
                    jcol[1] = djac[i, 1, q]
                    jcol[2] = djac[i, 2, q]
                    dden = np.dot(obs, jcol)
                    dn0 = np.dot(ea, jcol)
                    dn1 = np.dot(no, jcol)
                    raw_jacobian[i, 2 * e, q] = (dn0 * den - num0 * dden) / den2
                    raw_jacobian[i, 2 * e + 1, q] = (dn1 * den - num1 * dden) / den2
        for i in range(n):
            if successful[i]:
                light += iterations[i]
    return 0, -1, light


# ---------------------------------------------------------------- runtime governance


_REFERENCE_MODE = False


def reference_mode() -> bool:
    """True only inside ``reference_implementation()`` (self-tests and typed-failure replay)."""
    return _REFERENCE_MODE


class reference_implementation:
    """Route A1-A4 call sites to the retained NumPy/scalar reference implementation."""

    def __enter__(self) -> None:
        global _REFERENCE_MODE
        self._previous = _REFERENCE_MODE
        _REFERENCE_MODE = True

    def __exit__(self, *exc_info) -> None:
        global _REFERENCE_MODE
        _REFERENCE_MODE = self._previous


def require_single_thread() -> dict[str, str]:
    """Fail closed unless every numerical thread pool is configured for one thread."""
    import numba

    names = (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "NUMBA_NUM_THREADS",
    )
    observed = {name: os.environ.get(name, "") for name in names}
    bad = {name: value for name, value in observed.items() if value != "1"}
    if bad or numba.config.NUMBA_NUM_THREADS != 1:
        raise RuntimeError(f"phase06_single_thread_contract_violated:{bad}")
    return observed


def environment_identity() -> dict[str, object]:
    """Record the runtime identity the compiled numerical contract was validated against."""
    import platform
    import sys

    import astropy
    import jplephem
    import llvmlite
    import llvmlite.binding as llvm
    import numba
    import scipy

    try:
        cpu_flags = ""
        model = ""
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as handle:
            for line in handle:
                if line.startswith("model name") and not model:
                    model = line.split(":", 1)[1].strip()
                if line.startswith("flags") and not cpu_flags:
                    cpu_flags = line.split(":", 1)[1].strip()
                if model and cpu_flags:
                    break
    except OSError:
        model, cpu_flags = "", ""
    blas = np.show_config(mode="dicts").get("Build Dependencies", {}).get("blas", {})
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "llvmlite": llvmlite.__version__,
        "llvm": ".".join(str(part) for part in llvm.llvm_version_info),
        "astropy": astropy.__version__,
        "jplephem": getattr(jplephem, "__version__", ""),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": model,
        "cpu_isa_flags_sha256": __import__("hashlib").sha256(cpu_flags.encode()).hexdigest(),
        "cpu_isa_flags": cpu_flags.split(),
        "llvm_host_cpu_name": llvm.get_host_cpu_name(),
        "numpy_blas": dict(blas) if isinstance(blas, dict) else str(blas),
        "numba_threading_layer_threads": numba.config.NUMBA_NUM_THREADS,
        "numba_cache_dir": os.environ.get("NUMBA_CACHE_DIR", ""),
        "thread_environment": {
            name: os.environ.get(name, "")
            for name in (
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },
        "kernel_flags": {"cache": True, "fastmath": False, "parallel": False, "nopython": True},
    }


def physical_derivative_vector(
    state_epoch_jd1: float, state_epoch_jd2: float, position_km, velocity_km_s, assets
):
    """Return the compiled unscaled Cartesian flow derivative, or ``None`` on a kernel failure."""
    coefs, meta, gm = pack_assets(assets)
    out = np.empty(6, dtype=np.float64)
    status = physical_derivative(
        float(state_epoch_jd1),
        float(state_epoch_jd2),
        np.ascontiguousarray(position_km, dtype=np.float64),
        np.ascontiguousarray(velocity_km_s, dtype=np.float64),
        coefs,
        meta,
        gm,
        BODY_SEGMENTS,
        out,
    )
    return None if status else out
