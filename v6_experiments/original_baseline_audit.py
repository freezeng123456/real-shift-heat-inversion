"""Original-problem & baseline audit for real-shift-heat-inversion."""
from __future__ import annotations
import importlib.util, inspect, json, math, sys, time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.fft import dstn, idstn
from scipy.optimize import linprog
from scipy.sparse.linalg import splu

CASES = [("d7.5e-4_m9", 9, 7.5e-4, 0.009635), ("d3.0e-6_m22", 22, 3.0e-6, 0.0004685), ("d2.0e-8_m35", 35, 2.0e-8, 0.00003269)]
_now, _norm, _arr = time.perf_counter, np.linalg.norm, lambda x: np.asarray(x, float)

def _load(p: Path, name: str):
  if not p.is_file():
    return None, f"missing:{p.name}"
  try:
    sp = importlib.util.spec_from_file_location(name, str(p))
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m, None
  except Exception as e:
    return None, f"{type(e).__name__}:{e}"

def _call(fn, pos=(), kw=None):
  kw = dict(kw or {})
  try:
    ps = list(inspect.signature(fn).parameters.values())
  except (TypeError, ValueError):
    return fn(*pos, **kw)
  if not any(p.kind == 4 for p in ps):
    kw = {k: v for k, v in kw.items() if k in {p.name for p in ps}}
  if not any(p.kind == 2 for p in ps):
    pos = pos[:sum(p.kind in (0, 1) for p in ps)]
  return fn(*pos, **kw)

def _chk(name, cat, thr, act, ok, detail):
  return {"name": name, "category": cat, "threshold": thr, "actual": act, "passed": bool(ok), "detail": detail}

def _zgrid(n, zmax):
  return np.unique(np.concatenate([[0.0], np.geomspace(1e-6, zmax, n - 1)]))

def _eval_forms(p, w, z, d):
  p, w, c0 = _arr(p).ravel(), _arr(w).ravel(), 0.0
  if w.size == p.size + 1:
    c0, w = float(w[0]), w[1:]
  if w.size != p.size or not p.size or np.any(p <= 0):
    return {"ok": False, "error": f"bad shape {p.size}/{w.size}"}
  ez, best = np.exp(-z), None
  for tag, val, wc in [
    ("1/(1+p*z)", c0 + (1.0 / (1.0 + np.outer(z, p))) @ w, w),
    ("1/(z+p)", c0 + (1.0 / (z[:, None] + p[None, :])) @ w, w / p),
    ("1/(1+z/p)", c0 + (1.0 / (1.0 + np.outer(z, 1.0 / p))) @ w, w),
  ]:
    se, l1 = float(np.max(np.abs(ez - val))), float(abs(c0) + np.sum(np.abs(wc)))
    r = {"ok": True, "form": tag, "sup_err": se, "l1_norm": l1, "total_bound": se + d * l1}
    if best is None or se < best["sup_err"]:
      best = r
  return best

def _lp_minimax(shifts, d, zf, ze):
  t0, s = _now(), _arr(shifts).ravel()
  m, n = s.size, zf.size
  B, ez = 1.0 / (1.0 + np.outer(zf, s)), np.exp(-zf)
  c = np.concatenate([np.full(2 * m, d), [1.0]])
  Aub = np.vstack([np.hstack([B, -B, -np.ones((n, 1))]), np.hstack([-B, B, -np.ones((n, 1))])])
  bub, res = np.concatenate([ez, -ez]), None
  for meth in ("highs-ds", "highs-ipm", "highs"):
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=(0, None), method=meth)
    if res.success and res.x is not None:
      break
  dt = _now() - t0
  if not res or not res.success or res.x is None:
    return {"ok": False, "error": getattr(res, "message", "LP failed"), "time_s": dt}
  w = res.x[:m] - res.x[m:2 * m]
  se = float(np.max(np.abs(np.exp(-ze) - (1.0 / (1.0 + np.outer(ze, s))) @ w)))
  l1 = float(np.sum(np.abs(w)))
  return {"ok": True, "sup_err": se, "l1_norm": l1, "total_bound": se + d * l1, "time_s": dt}

def _audit_scalar(v6):
  zf, ze, out, chks = _zgrid(500, 1e4), _zgrid(1800, 1e5), {}, []
  for cid, m, d, rb in CASES:
    L = math.log(1.0 / d)
    lp = _lp_minimax(np.geomspace(1.0 / (3 * L), 3 * L, m), d, zf, ze)
    v6r = {"ok": False, "error": "v6 unavailable"}
    if v6 and hasattr(v6, "default_real_poles") and hasattr(v6, "fit_weighted_real_weights"):
      try:
        t0 = _now()
        p = _arr(v6.default_real_poles(m=m))
        w = v6.fit_weighted_real_weights(poles=p, z_grid=zf, reg=d)
        v6r = _eval_forms(w[0] if isinstance(w, tuple) else p, _arr(w[1] if isinstance(w, tuple) else w), ze, d)
        v6r["time_s"] = _now() - t0
      except Exception as e:
        v6r = {"ok": False, "error": f"{type(e).__name__}:{e}"}
    out[cid] = {"m": m, "delta": d, "readme_bound": rb, "lp_baseline": lp, "v6_1": v6r}
    lpb = lp.get("total_bound") if lp.get("ok") else None
    chks.append(_chk(f"orig_lp_{cid}", "original_problem", f"<={2*rb:.6g}", lpb, lpb is not None and lpb <= 2 * rb,
      f"LP={lpb} vs {rb}" if lp.get("ok") else str(lp.get("error"))))
    v6b = v6r.get("total_bound") if v6r.get("ok") else None
    det = f"v6={v6b:.6g}(sup={v6r['sup_err']:.3g},l1={v6r['l1_norm']:.3g},{v6r['form']}) vs {rb}" if v6r.get("ok") else str(v6r.get("error"))
    chks.append(_chk(f"orig_v6_{cid}", "original_problem", f"<={1.5*rb:.6g}", v6b, v6b is not None and v6b <= 1.5 * rb, det))
  return out, chks

def _dst2(u, t, sc):
  n = u.shape[0]
  e1 = 4.0 * np.sin(0.5 * math.pi * np.arange(1, n + 1) / (n + 1)) ** 2
  return idstn(dstn(u, type=1, norm="ortho") * np.exp(-t * sc * (e1[:, None] + e1[None, :])), type=1, norm="ortho")

def _lap2d(n, sc):
  L1 = sparse.diags([-np.ones(n - 1), np.full(n, 2.0), -np.ones(n - 1)], [-1, 0, 1], format="csc")
  I = sparse.eye(n, format="csc")
  return (sc * (sparse.kron(I, L1, format="csc") + sparse.kron(L1, I, format="csc"))).tocsc()

def _cn(A, u0, t, steps=40):
  t0, dt, I = _now(), t / steps, sparse.eye(A.shape[0], format="csc")
  lu, R, u = splu((I + 0.5 * dt * A).tocsc()), (I - 0.5 * dt * A).tocsc(), u0.ravel().copy()
  for _ in range(steps):
    u = lu.solve(R @ u)
  return u.reshape(u0.shape), _now() - t0

def _scale(v6, n):
  if v6 and hasattr(v6, "exact_heat_dst2d"):
    try:
      s = np.sin(math.pi * np.arange(1, n + 1) / (n + 1))
      phi = np.outer(s, s)
      r = float(np.sum(_arr(v6.exact_heat_dst2d(phi, 0.05)) * phi) / np.sum(phi * phi))
      if 0.0 < r < 1.0:
        return float(-math.log(r) / (0.05 * 8.0 * math.sin(0.5 * math.pi / (n + 1)) ** 2)), "v6.exact_heat_dst2d"
    except Exception:
      pass
  return float((n + 1) ** 2), "fallback"

def _run_v6(v6, A, u, t, lmax):
  if not v6 or not hasattr(v6, "HeatSemigroupV6"):
    return None, 0.0, "v6 unavailable"
  try:
    t0 = _now()
    op = v6.HeatSemigroupV6(n=u.shape[0], t=t)
    r = _arr(op.apply_forward(u))
    return r.reshape(u.shape), _now() - t0, None
  except Exception as e:
    return None, 0.0, f"{type(e).__name__}:{e}"

def _run_v5(v5, n, u, t, lmax):
  req = ("build_2d_laplacian", "build_dense_rg_pole_table", "lookup_poles_with_fallback", "single_pass_shifted_cg_v51")
  if not v5 or not all(hasattr(v5, k) for k in req):
    return None, 0.0, "v5.1 unavailable"
  try:
    t0 = _now()
    A5 = _call(v5.build_2d_laplacian, (n, lmax), {"n": n, "lmax_target": lmax})
    tbl = _call(v5.build_dense_rg_pole_table, (1e-5, 20), {"delta_eval": 1e-5, "m_base": 20})
    lu = _call(v5.lookup_poles_with_fallback, (tbl, t * lmax, t), {"table": tbl, "t_lmax": t * lmax, "t": t})
    s, w = lu[0], lu[1]
    tols = lu[2] if isinstance(lu, tuple) and len(lu) > 2 else np.full(len(s), 1e-6)
    r = _call(v5.single_pass_shifted_cg_v51, (A5, u.ravel(), s, w, tols), {"A": A5, "b": u.ravel(), "shifts": s, "weights": w, "tols": tols})
    return _arr(r[0] if isinstance(r, tuple) else r).reshape(u.shape), _now() - t0, None
  except Exception as e:
    return None, 0.0, f"{type(e).__name__}:{e}"

def _audit_2d(v6, v5):
  n = 64
  sc, src = _scale(v6, n)
  lmax = sc * 8.0 * math.sin(0.5 * math.pi * n / (n + 1)) ** 2
  t_eval, A = 50.0 / lmax, _lap2d(n, sc)
  g = np.linspace(0.0, 1.0, n + 2)[1:-1]
  X, Y = np.meshgrid(g, g, indexing="ij")
  cases = {"smooth": np.sin(math.pi * X) * np.sin(math.pi * Y) + 0.3 * np.sin(3 * math.pi * X) * np.sin(2 * math.pi * Y),
           "white_noise": np.random.default_rng(42).standard_normal((n, n))}
  comp, chks = {"grid": f"{n}x{n}", "scale": sc, "scale_source": src, "lmax": lmax, "t_eval": t_eval, "cases": {}}, []
  for cn, u0 in cases.items():
    t0 = _now()
    ref = _arr(v6.exact_heat_dst2d(u0, t_eval)) if (v6 and hasattr(v6, "exact_heat_dst2d")) else _dst2(u0, t_eval, sc)
    dt_dst, rn = _now() - t0, float(_norm(ref)) + 1e-30
    u_cn, dt_cn = _cn(A, u0, t_eval, 40)
    e_cn = float(_norm(u_cn - ref) / rn)
    u6, dt6, er6 = _run_v6(v6, A, u0, t_eval, lmax)
    e6 = None if u6 is None else float(_norm(u6 - ref) / rn)
    u5, dt5, er5 = _run_v5(v5, n, u0, t_eval, lmax)
    e5 = None if u5 is None else float(_norm(u5 - ref) / rn)
    comp["cases"][cn] = {
      "dst_exact": {"rel_err": 0.0, "time_s": dt_dst}, "crank_nicolson_40": {"rel_err": e_cn, "time_s": dt_cn},
      "v6_1": {"rel_err": e6, "time_s": dt6, "error": er6}, "v5_1": {"rel_err": e5, "time_s": dt5, "error": er5},
    }
    chks.append(_chk(f"heat2d_cn_{cn}", "baseline_2d", "<=1e-2", e_cn, e_cn <= 1e-2, f"CN40={e_cn:.3e},{dt_cn*1e3:.1f}ms"))
    chks.append(_chk(f"heat2d_v6_{cn}", "head_to_head_2d", "<=1e-3", e6, e6 is not None and e6 <= 1e-3, f"v6={e6}" if not er6 else er6))
    if e6 is not None and e5 is not None:
      chks.append(_chk(f"heat2d_v6_vs_v5_{cn}", "head_to_head_2d", "v6<=1.2*v5", e6, e6 <= 1.2 * max(e5, 1e-12), f"v6={e6:.3e} vs v5={e5:.3e}"))
  return comp, chks

def _sdirk2_2d(A, u0, t, steps):
  gam = 1.0 - math.sqrt(2.0) / 2.0
  dt = t / steps
  I = sparse.eye(A.shape[0], format="csc")
  t0 = _now()
  lu = splu((I + gam * dt * A).tocsc())
  t_setup = _now() - t0
  t1 = _now()
  u = u0.ravel().copy()
  for _ in range(steps):
    k1 = lu.solve(-(A @ u))
    k2 = lu.solve(-(A @ (u + (1.0 - gam) * dt * k1)))
    u = u + dt * ((1.0 - gam) * k1 + gam * k2)
  t_apply = _now() - t1
  return u.reshape(u0.shape), {
    "steps": int(steps), "lu_factors": 1, "linear_solves": int(2 * steps), "matvecs": int(2 * steps),
    "setup_ms": t_setup * 1e3, "apply_ms": t_apply * 1e3, "total_ms": (t_setup + t_apply) * 1e3,
  }

def _rannacher_cn_2d(A, u0, t, steps):
  dt = t / steps
  I = sparse.eye(A.shape[0], format="csc")
  t0 = _now()
  lu_be = splu((I + 0.5 * dt * A).tocsc())
  R_cn = (I - 0.5 * dt * A).tocsc()
  t_setup = _now() - t0
  t1 = _now()
  u = u0.ravel().copy()
  u = lu_be.solve(u)
  u = lu_be.solve(u)
  for _ in range(steps - 1):
    u = lu_be.solve(R_cn @ u)
  t_apply = _now() - t1
  return u.reshape(u0.shape), {
    "steps": int(steps), "lu_factors": 1, "linear_solves": int(steps + 1), "matvecs": int(max(steps - 1, 0)),
    "setup_ms": t_setup * 1e3, "apply_ms": t_apply * 1e3, "total_ms": (t_setup + t_apply) * 1e3,
  }

def _lanczos_expmv_2d(A, u0, t, k):
  from scipy.linalg import expm
  t0 = _now()
  v = u0.ravel()
  beta0 = float(_norm(v))
  if beta0 == 0.0:
    return np.zeros_like(u0), {"k": 0, "lu_factors": 0, "linear_solves": 0, "matvecs": 0, "total_ms": 0.0}
  V = np.empty((v.size, k), dtype=np.float64)
  alpha = np.zeros(k, dtype=np.float64)
  beta = np.zeros(max(k - 1, 0), dtype=np.float64)
  q_prev = np.zeros_like(v)
  q = v / beta0
  ak = k
  for j in range(k):
    V[:, j] = q
    w = A @ q
    if j > 0:
      w -= beta[j - 1] * q_prev
    a = float(np.dot(q, w))
    alpha[j] = a
    w -= a * q
    if j < k - 1:
      b = float(_norm(w))
      if b < 1e-14:
        ak = j + 1
        break
      beta[j] = b
      q_prev = q
      q = w / b
  T = np.diag(alpha[:ak])
  if ak > 1:
    T += np.diag(beta[:ak - 1], 1) + np.diag(beta[:ak - 1], -1)
  e1 = np.zeros(ak, dtype=np.float64)
  e1[0] = 1.0
  y = beta0 * (V[:, :ak] @ (expm(-t * T) @ e1))
  dt = _now() - t0
  return y.reshape(u0.shape), {
    "k": int(ak), "lu_factors": 0, "linear_solves": 0, "matvecs": int(ak), "total_ms": dt * 1e3,
  }

def _eval_rule_on_spectra(a0, s, w, d, spectra):
  out = {}
  for name, (zs, ms) in spectra.items():
    exact = float(np.sum(ms * np.exp(-zs)))
    R = np.sum(ms[:, None] * (s[None, :] / (zs[:, None] + s[None, :])), axis=0)
    est_clean = float(a0 + np.dot(w, R))
    err_adv = float(abs(est_clean - exact) + d * np.sum(np.abs(w)))
    out[name] = {
      "exact_H": exact,
      "clean_abs_err": float(abs(est_clean - exact)),
      "adv_abs_err": err_adv,
      "adv_output_rel_err": float(err_adv / max(exact, 1e-30)),
    }
  return out

def _audit_orig_and_matched_accuracy(v6, here: Path):
  rule_mod, rule_err = _load(here.parent / "work" / "replication" / "mass_compare" / "rule.py", "_orig_rule")
  zf, ze = _zgrid(500, 1e4), _zgrid(2500, 1e5)
  spectra = {
    "delta_z0.5": (np.array([0.5]), np.array([1.0])),
    "delta_z3.0": (np.array([3.0]), np.array([1.0])),
    "mixed_decay": (np.array([0.2, 2.0, 10.0]), np.array([0.5, 0.3, 0.2])),
  }
  orig_recheck, chks = {}, []
  for cid, m, d, rb in CASES:
    entry = {"m": m, "delta": d, "readme_bound": rb}
    if rule_mod and hasattr(rule_mod, "design"):
      t0 = _now()
      rr = rule_mod.design(d, m)
      dt_r = (_now() - t0) * 1e3
      sr, wr, ar = _arr(rr["s"]), _arr(rr["w"]), float(rr["a"])
      vr = ar + (sr[None, :] / (ze[:, None] + sr[None, :])) @ wr
      ser, l1r = float(np.max(np.abs(np.exp(-ze) - vr))), float(np.sum(np.abs(wr)))
      entry["orig_rule"] = {
        "readings": int(sr.size), "sup_err": ser, "l1_norm": l1r, "total_bound": ser + d * l1r,
        "design_time_ms": dt_r, "spectra": _eval_rule_on_spectra(ar, sr, wr, d, spectra),
      }
    else:
      entry["orig_rule"] = {"error": rule_err}
    if v6 and hasattr(v6, "default_real_poles") and hasattr(v6, "fit_weighted_real_weights"):
      p = _arr(v6.default_real_poles(m=m))
      for tag, reg_val in [("v6_reg_d", d), ("v6_default_reg", 1e-9)]:
        t0 = _now()
        _, w6, _ = v6.fit_weighted_real_weights(poles=p, z_grid=zf, reg=reg_val)
        dt_6 = (_now() - t0) * 1e3
        c6 = _arr(w6) / p
        v6_val = (p[None, :] / (ze[:, None] + p[None, :])) @ c6
        se6, l16 = float(np.max(np.abs(np.exp(-ze) - v6_val))), float(np.sum(np.abs(c6)))
        entry[tag] = {
          "readings": int(p.size), "sup_err": se6, "l1_norm": l16, "total_bound": se6 + d * l16,
          "design_time_ms": dt_6, "spectra": _eval_rule_on_spectra(0.0, p, c6, d, spectra),
        }
      if rule_mod and hasattr(rule_mod, "design"):
        b_target = entry["v6_reg_d"]["total_bound"]
        min_m, min_b, min_dt = None, None, None
        for m_try in range(2, m + 1):
          t0 = _now()
          rr = rule_mod.design(d, m_try)
          dt_try = (_now() - t0) * 1e3
          sr, wr, ar = _arr(rr["s"]), _arr(rr["w"]), float(rr["a"])
          vr = ar + (sr[None, :] / (ze[:, None] + sr[None, :])) @ wr
          br = float(np.max(np.abs(np.exp(-ze) - vr))) + d * float(np.sum(np.abs(wr)))
          if br <= b_target:
            min_m, min_b, min_dt = int(sr.size), br, dt_try
            break
        entry["orig_rule_matched_to_v6_reg_d"] = {
          "min_readings": min_m, "v6_readings": m,
          "reading_reduction_ratio": (float(m) / min_m) if min_m else None,
          "rule_bound": min_b, "v6_bound": b_target, "design_time_ms": min_dt,
        }
        r_z3 = entry["orig_rule"]["spectra"]["delta_z3.0"]["adv_output_rel_err"]
        v_z3 = entry["v6_reg_d"]["spectra"]["delta_z3.0"]["adv_output_rel_err"]
        chks.append(_chk(
          f"orig_out_rel_z3_{cid}", "original_output_rel_err", f"<={1.5*r_z3:.4g}", v_z3, v_z3 <= 1.5 * r_z3,
          f"v6_z3_rel={v_z3:.4g} vs rule={r_z3:.4g}; rule needs only {min_m}/{m} readings to beat v6"
        ))
    orig_recheck[cid] = entry

  matched_2d = {}
  if v6 and hasattr(v6, "HeatSemigroupV6") and hasattr(v6, "fit_weighted_real_weights"):
    poles, weights, _ = v6.fit_weighted_real_weights()
    for n in (64, 128):
      sc = float((n + 1) ** 2)
      A = _lap2d(n, sc)
      lam1, lmax = v6.laplacian_spectral_bounds(n)
      h = 1.0 / (n + 1)
      x = np.linspace(h, 1.0 - h, n, dtype=np.float64)
      X, Y = np.meshgrid(x, x, indexing="ij")
      u_sm = (
        np.sin(math.pi * X) * np.sin(math.pi * Y)
        + 0.5 * np.sin(2.0 * math.pi * X) * np.sin(math.pi * Y)
        - 0.3 * np.sin(math.pi * X) * np.sin(3.0 * math.pi * Y)
        + 0.4 * np.exp(-25.0 * ((X - 0.35) ** 2 + (Y - 0.65) ** 2)) * np.sin(math.pi * X) * np.sin(math.pi * Y)
      )
      u_sm /= _norm(u_sm)
      rng = np.random.default_rng(202602)
      u_wn = rng.standard_normal((n, n))
      u_wn /= _norm(u_wn)
      k_idx = np.arange(1, n + 1)
      hf_mask = (k_idx[:, None] > n // 2) | (k_idx[None, :] > n // 2)
      u_hat_hf = rng.standard_normal((n, n))
      u_hat_hf[~hf_mask] = 0.0
      u_hf = dstn(u_hat_hf, type=1, norm="ortho")
      u_hf /= _norm(u_hf)

      grid_key = f"{n}x{n}"
      matched_2d[grid_key] = {}
      for t_tag, t in [("z1_0.05", 0.05 / lam1), ("z1_0.5", 0.5 / lam1)]:
        t0 = _now()
        op = v6.HeatSemigroupV6(n, t, poles=poles, weights=weights)
        t_v6_setup = (_now() - t0) * 1e3
        t_rec = {"t": float(t), "t_lmax": float(t * lmax), "cases": {}}
        state_list = [("smooth_bump", u_sm), ("white_noise", u_wn)]
        if t_tag == "z1_0.05":
          state_list.append(("pure_high_freq", u_hf))
        for u_tag, u0 in state_list:
          t0 = _now()
          ref = _arr(v6.exact_heat_dst2d(u0, t))
          t_dst = (_now() - t0) * 1e3
          un, rn = float(_norm(u0)), float(_norm(ref))
          t0 = _now()
          y6 = _arr(op.apply_forward(u0))
          t_v6_app = (_now() - t0) * 1e3
          diff6 = float(_norm(y6 - ref))
          in_err6 = diff6 / max(un, 1e-300)
          out_err6 = diff6 / max(rn, 1e-300)
          rec = {
            "decay_ratio": rn / max(un, 1e-300),
            "v6_1": {
              "input_norm_err": in_err6, "output_rel_err": out_err6,
              "shifted_solves": int(len(op.plan)), "gmg_solves": int(op.n_gmg_poles),
              "cheb_solves": int(op.n_cheb_poles), "work_units": float(op.total_wu),
              "setup_ms": t_v6_setup, "apply_ms": t_v6_app, "total_ms": t_v6_setup + t_v6_app,
            },
            "dst_exact": {"output_rel_err": 0.0, "linear_solves": 0, "fft_calls": 2, "total_ms": t_dst},
          }
          if u_tag != "pure_high_freq":
            sd_m = None
            for st in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
              ys, st_info = _sdirk2_2d(A, u0, t, st)
              es = float(_norm(ys - ref) / max(rn, 1e-300))
              st_info["output_rel_err"] = es
              sd_m = st_info
              if es <= out_err6:
                break
            rcn_m = None
            for st in (2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64):
              yc, cn_info = _rannacher_cn_2d(A, u0, t, st)
              ec = float(_norm(yc - ref) / max(rn, 1e-300))
              cn_info["output_rel_err"] = ec
              rcn_m = cn_info
              if ec <= out_err6:
                break
            lan_m = None
            for kk in (4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128, 160, 200):
              yl, l_info = _lanczos_expmv_2d(A, u0, t, kk)
              el = float(_norm(yl - ref) / max(rn, 1e-300))
              l_info["output_rel_err"] = el
              lan_m = l_info
              if el <= out_err6:
                break
            rec["sdirk2_matched"] = sd_m
            rec["rannacher_cn_matched"] = rcn_m
            rec["lanczos_matched"] = lan_m
          else:
            ys, st_info = _sdirk2_2d(A, u0, t, 4)
            st_info["output_rel_err"] = float(_norm(ys - ref) / max(rn, 1e-300))
            st_info["input_norm_err"] = float(_norm(ys - ref) / max(un, 1e-300))
            rec["sdirk2_4steps"] = st_info
          t_rec["cases"][u_tag] = rec
        matched_2d[grid_key][t_tag] = t_rec

    c64_wn = matched_2d["64x64"]["z1_0.05"]["cases"]["white_noise"]
    c64_hf = matched_2d["64x64"]["z1_0.05"]["cases"]["pure_high_freq"]
    c128_wn = matched_2d["128x128"]["z1_0.05"]["cases"]["white_noise"]
    chks.append(_chk(
      "output_rel_err_64_wn_z005", "output_relative_error", "<=1.5e-4",
      c64_wn["v6_1"]["output_rel_err"], c64_wn["v6_1"]["output_rel_err"] <= 1.5e-4,
      f"v6 out_rel={c64_wn['v6_1']['output_rel_err']:.3e} (in_norm={c64_wn['v6_1']['input_norm_err']:.3e}, decay={c64_wn['decay_ratio']:.3e})"
    ))
    chks.append(_chk(
      "output_rel_err_64_hf_z005", "output_relative_error", "<=1.5e-4",
      c64_hf["v6_1"]["output_rel_err"], c64_hf["v6_1"]["output_rel_err"] <= 1.5e-4,
      f"v6 out_rel={c64_hf['v6_1']['output_rel_err']:.3e} (in_norm={c64_hf['v6_1']['input_norm_err']:.3e}, decay={c64_hf['decay_ratio']:.3e})"
    ))
    chks.append(_chk(
      "matched_acc_time_vs_lanczos_64_wn", "matched_accuracy_speed",
      f"v6<={c64_wn['lanczos_matched']['total_ms']:.2f}ms",
      c64_wn["v6_1"]["total_ms"], c64_wn["v6_1"]["total_ms"] <= c64_wn["lanczos_matched"]["total_ms"],
      f"v6={c64_wn['v6_1']['total_ms']:.2f}ms(16 solves) vs Lanczos={c64_wn['lanczos_matched']['total_ms']:.2f}ms({c64_wn['lanczos_matched']['matvecs']} matvecs,0 solves)"
    ))
    chks.append(_chk(
      "matched_acc_time_vs_lanczos_128_wn", "matched_accuracy_speed",
      f"v6<={c128_wn['lanczos_matched']['total_ms']:.2f}ms",
      c128_wn["v6_1"]["total_ms"], c128_wn["v6_1"]["total_ms"] <= c128_wn["lanczos_matched"]["total_ms"],
      f"v6={c128_wn['v6_1']['total_ms']:.2f}ms(16 solves) vs Lanczos={c128_wn['lanczos_matched']['total_ms']:.2f}ms({c128_wn['lanczos_matched']['matvecs']} matvecs,0 solves)"
    ))

  return {"original_problem_recheck": orig_recheck, "matched_accuracy_2d": matched_2d}, chks

def run_audit() -> dict:
  t0, here = _now(), Path(__file__).resolve().parent
  v6, e6 = _load(here / "improved_algo.py", "_v6")
  v5, e5 = _load(here.parent / "v5_experiments" / "improved_algo.py", "_v5")
  orig, c1 = _audit_scalar(v6)
  c2d, c2 = _audit_2d(v6, v5)
  recheck, c3 = _audit_orig_and_matched_accuracy(v6, here)
  chks = c1 + c2 + c3
  p = sum(c["passed"] for c in chks)
  return {
    "repo": "real-shift-heat-inversion",
    "module_status": {"v6": v6 is not None, "v6_err": e6, "v5": v5 is not None, "v5_err": e5},
    "original_problem_alignment": orig, "comparisons": {"heat_2d_64x64": c2d},
    "original_problem_recheck": recheck["original_problem_recheck"],
    "matched_accuracy_2d": recheck["matched_accuracy_2d"],
    "checks": chks,
    "summary": {"total_checks": len(chks), "passed": p, "failed": len(chks) - p, "pass_rate": f"{p}/{len(chks)}"},
    "elapsed_s": _now() - t0,
  }

if __name__ == "__main__":
  print(json.dumps(run_audit(), indent=2, default=str))
