"""The polarizability fit of polarizabilities.py with exact gradients, for the family scheme's search.

Same physics as polarizabilities.py (rms_error, relax_drudes, field_on_drudes, thole); three of its
functions have exact versions here:
  ln_rms     one molecule's ln RMS, computed in JAX
  fit        same arguments and return value; L-BFGS-B over ln alpha with exact gradients
             (polarizabilities.py uses forward finite differences, step 1e-4)
  curvature  same return value; the Hessian of ln RMS in ln alpha is exact (polarizabilities.py uses
             central differences with step 0.05)
family.py searches for its atom types with these; the final values are fitted by polarizabilities.py.

Physics: heavy atoms carry a Drude charge q = -sqrt(alpha K) on a spring K = 0.1 au, hydrogens none
(alpha = 0). For each probe point Q (charge -1) the Drudes sit where the force vanishes. That force is
minus the gradient of
  E(d) = sum_i K |d_i|^2 / 2 - sum_i q_i / |r_i + d_i - r_Q|
         + sum_{i<j} q_i q_j [phi(|D_i - D_j|) - phi(|D_i - r_j|) - phi(|r_i - D_j|)]
with D_i = r_i + d_i, phi(r) = f(r) / r and f the Thole screening 1 - (1 + s r / 2) exp(-s r),
s = THOLE / (alpha_i alpha_j)^(1/6), THOLE = 2.0. Its gradient is exactly K d_i - q_i E_i with E_i
from field_on_drudes. (The core-core term is constant in d and is left out.) The model response and
the RMS over P >= Q are those of polarizabilities.py.

Relaxation: first the iteration of relax_drudes (each step moves the Drudes MIX of the way, stop when
max |force| < 1e-8 or after 2000 steps), then, if that converged, Newton steps with the exact 3A x 3A
Hessian per probe, which drive the force to rounding level. Unsettled after 2000 steps (unphysically
large trial alpha), the positions are used as relax_drudes uses them.

Gradients: the relaxed positions d*(q) are differentiated implicitly (custom_jvp): from
grad_d E(d*, q) = 0, dd* = -H^-1 (d/dq grad_d E) dq, with H the Hessian in d at d*. No derivative is
taken through the iterations. The rule is itself differentiable, so second derivatives (curvature) are
exact too.

What to expect: ln RMS equals that of polarizabilities.py to its relaxation tolerance (~1e-6
relative). fit finds the exact minimum; the finite-difference fit stops where its gradient (step 1e-4)
vanishes, which is not quite the minimum, so on the four molecules the values differ from
polarizabilities.csv by up to 3.5e-4 relative (acetic acid C00, the flattest direction).

    import polarizabilities_jax as J
    J.start_pool(24, data)          optional: fit evaluates the molecules in parallel processes
    J.fit(types, names, data, start, frozen={(molecule, label): alpha})
    J.stop_pool()
"""
import os
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax                                             # noqa: E402

jax.config.update("jax_enable_x64", True)              # float64, as numpy in polarizabilities.py
import jax.numpy as jnp                                # noqa: E402
import numpy as np                                     # noqa: E402
from scipy.optimize import minimize                    # noqa: E402

import polarizabilities as P                           # noqa: E402

TOL = 1e-8          # relax_drudes's tolerance on max |force|
MAX_STEPS = 2000    # relax_drudes's step limit
NEWTON = 3          # Newton steps after the relax_drudes iteration; each squares the remaining error
FLOOR = 1e-12       # bohr^3: a trial step may not take every alpha of a molecule to exactly 0 (no Drudes
                    # left, rms_error fails); alphas this small change no error. Fixed values are not floored.


# ---------------------------------------------------------------- energy and relaxation (one probe)

def _safe_norm(v, keep):
    """|v| over the last axis where `keep`, 1 elsewhere (no 0/0 in the value or its derivatives)."""
    r2 = jnp.sum(v * v, axis=-1)
    return jnp.sqrt(jnp.where(keep, r2, 1.0))


def _phi(r, s):
    """Thole-screened 1/r: f(r) / r, f = 1 - (1 + s r / 2) exp(-s r)."""
    return (1 - (1 + s * r / 2) * jnp.exp(-s * r)) / r


def _energy(d, probe, cores, q):
    """Energy of Drude displacements d (A, 3) for one probe point (see the module docstring)."""
    alpha = q ** 2 / P.K
    s = P.THOLE / (alpha[:, None] * alpha[None, :]) ** (1 / 6)
    off = ~jnp.eye(len(q), dtype=bool)
    drudes = cores + d
    e = 0.5 * P.K * jnp.sum(d * d) - jnp.sum(q / jnp.linalg.norm(drudes - probe, axis=-1))
    dd = _safe_norm(drudes[:, None] - drudes[None, :], off)          # D_i - D_j
    dc = _safe_norm(drudes[:, None] - cores[None, :], off)           # D_i - r_j
    qq = q[:, None] * q[None, :]
    # sum over i<j of phi(D_i - D_j) is half the i != j sum; D_i - r_j and r_i - D_j together are the full sum
    pair = 0.5 * _phi(dd, s) - _phi(dc, s)
    return e + jnp.sum(jnp.where(off, qq * pair, 0.0))


_grad = jax.grad(_energy)                               # = K d - q E  (minus relax_drudes's net force)
_grad_all = jax.vmap(_grad, in_axes=(0, 0, None, None))
_hess_all = jax.vmap(jax.hessian(_energy), in_axes=(0, 0, None, None))


def _solve(d, probes, cores, q):
    """Newton step(s) correction: solve H x = g per probe; shapes (Q, A, 3)."""
    n, a = d.shape[:2]
    h = _hess_all(d, probes, cores, q).reshape(n, 3 * a, 3 * a)
    g = _grad_all(d, probes, cores, q).reshape(n, 3 * a, 1)
    return jnp.linalg.solve(h, g).reshape(n, a, 3)


@jax.custom_jvp
def relax(q, probes, cores):
    """Drude displacements (Q, A, 3) from the cores for every probe point, and nothing else."""
    d0 = jnp.zeros((len(probes), len(q), 3))

    def unsettled(state):
        d, step = state
        return (jnp.max(jnp.abs(_grad_all(d, probes, cores, q))) >= TOL) & (step < MAX_STEPS)

    def mix_step(state):                                # relax_drudes: d += MIX (force / K - d)
        d, step = state
        return d - P.MIX * _grad_all(d, probes, cores, q) / P.K, step + 1

    d, step = jax.lax.while_loop(unsettled, mix_step, (d0, 0))
    polished = jax.lax.fori_loop(0, NEWTON, lambda _, x: x - _solve(x, probes, cores, q), d)
    return jnp.where(step < MAX_STEPS, polished, d)


@relax.defjvp
def _relax_jvp(primals, tangents):
    """Implicit differentiation in q. Probe and core positions are treated as constants."""
    q, probes, cores = primals
    dq = tangents[0]
    d = relax(q, probes, cores)
    _, dg = jax.jvp(lambda qq: _grad_all(d, probes, cores, qq), (q,), (dq,))
    n, a = d.shape[:2]
    h = _hess_all(d, probes, cores, q).reshape(n, 3 * a, 3 * a)
    return d, -jnp.linalg.solve(h, dg.reshape(n, 3 * a, 1)).reshape(n, a, 3)


# ---------------------------------------------------------------- one molecule's ln RMS

@jax.jit
def _ln_rms_of_ln_alpha(ln_alpha, cores, grid, response, mask, count):
    """ln RMS (P >= Q) for the polarizable atoms' ln alpha; rms_error and ln_rms of polarizabilities.py."""
    q = -jnp.sqrt(jnp.exp(ln_alpha) * P.K)
    d = relax(q, grid, cores)                           # (Q, A, 3)

    def add_atom(total, atom):                          # sum_a q_a [1/|r_P - D_a(Q)| - 1/|r_P - r_a|]
        qa, da, ca = atom
        to_drude = jnp.linalg.norm(grid[:, None, :] - (ca + da)[None, :, :], axis=-1)   # (P, Q)
        to_core = jnp.linalg.norm(grid - ca, axis=-1)[:, None]
        return total + qa * (1 / to_drude - 1 / to_core), None

    model, _ = jax.lax.scan(jax.checkpoint(add_atom), jnp.zeros(response.shape),
                            (q, jnp.swapaxes(d, 0, 1), cores))
    diff = jnp.where(mask, model - response, 0.0)
    return 0.5 * jnp.log(jnp.sum(diff * diff) / count)


_value_and_grad = jax.jit(jax.value_and_grad(_ln_rms_of_ln_alpha))
_hessian = jax.jit(jax.hessian(_ln_rms_of_ln_alpha))
_ARRAYS = {}


def _arrays(name, data):
    """Device arrays of one molecule, made once: xyz, grid, response, lower-triangle mask, pair count."""
    labels, elements, xyz, grid, response = data[name]
    key = (name, id(response))
    if key not in _ARRAYS:
        mask = np.tri(len(grid), dtype=bool)            # P >= Q, as np.tril_indices in rms_error
        _ARRAYS[key] = (labels, jnp.asarray(xyz), jnp.asarray(grid), jnp.asarray(response),
                        jnp.asarray(mask), float(mask.sum()))
    return _ARRAYS[key]


def _polarizable(name, alpha_of, data):
    """(labels with alpha > 0, their ln alpha, the molecule's arrays restricted to them)."""
    labels, xyz, grid, response, mask, count = _arrays(name, data)
    on = [i for i, lab in enumerate(labels) if alpha_of.get(lab, 0.0) > 0]
    ln_alpha = jnp.log(jnp.array([alpha_of[labels[i]] for i in on], dtype=float))
    return [labels[i] for i in on], ln_alpha, (xyz[np.array(on)], grid, response, mask, count)


def ln_rms(name, alpha_of, data):
    """polarizabilities.ln_rms in JAX: ln RMS error of one molecule (alpha_of: atom label -> alpha)."""
    _, ln_alpha, arrays = _polarizable(name, alpha_of, data)
    return float(_ln_rms_of_ln_alpha(ln_alpha, *arrays))


def ln_rms_and_grad(name, alpha_of, data):
    """ln RMS and its exact gradient in ln alpha of each polarizable atom ({label: d ln RMS / d ln alpha})."""
    labels, ln_alpha, arrays = _polarizable(name, alpha_of, data)
    value, grad = _value_and_grad(ln_alpha, *arrays)
    return float(value), dict(zip(labels, np.asarray(grad)))


# ---------------------------------------------------------------- optional: molecules in parallel processes

POOL = None        # {molecule: the one-process executor that owns it}, or None: everything in this process
_WORKER_DATA = {}


def _worker_init(p2p, here, molecules):
    P.P2P, P.HERE, P.MOLECULES = Path(p2p), Path(here), molecules
    _WORKER_DATA.update(P.load())


def _worker(job):
    name, alpha_of = job
    return ln_rms_and_grad(name, alpha_of, _WORKER_DATA)


def start_pool(processes, data):
    """Let fit evaluate the molecules of `data` in up to `processes` worker processes. Each molecule has one
    owner (largest molecules first, each to the least loaded worker, cost ~ heavy atoms^2), which reads only
    its own molecules (P.load, same files) and runs XLA on one thread. Spawned, not forked: JAX is not
    fork-safe once initialized."""
    global POOL
    from concurrent.futures import ProcessPoolExecutor
    heavy = {m: sum(e != "H" for e in data[m][1]) for m in data}
    loads = [[0.0, []] for _ in range(min(processes, len(data)))]
    for m in sorted(data, key=lambda m: -heavy[m]):
        least = min(loads, key=lambda w: w[0])
        least[0] += heavy[m] ** 2
        least[1].append(m)
    flags = os.environ.get("XLA_FLAGS")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    POOL = {}
    for _, mols in loads:
        ex = ProcessPoolExecutor(1, mp_context=get_context("spawn"), initializer=_worker_init,
                                 initargs=(str(P.P2P), str(P.HERE), sorted(mols)))
        POOL.update({m: ex for m in mols})
    if flags is None:
        os.environ.pop("XLA_FLAGS")
    else:
        os.environ["XLA_FLAGS"] = flags


def stop_pool():
    global POOL
    for ex in set((POOL or {}).values()):
        ex.shutdown()
    POOL = None


def _evaluate(jobs, data, frozen):
    """[(ln RMS, {label: gradient})] for [(molecule, alpha_of)], with the atoms in `frozen` ((molecule, label)
    -> alpha) added at their values; gradients only for the atoms in alpha_of. By the owning workers if started."""
    full = [(m, {**{lab: max(a, FLOOR) for lab, a in alpha_of.items()},
                 **{lab: a for (mm, lab), a in frozen.items() if mm == m}}) for m, alpha_of in jobs]
    out = ([ln_rms_and_grad(m, a, data) for m, a in full] if POOL is None
           else [f.result() for f in [POOL[m].submit(_worker, (m, a)) for m, a in full]])
    return [(v, {lab: g for lab, g in grad.items() if lab in alpha_of}) for (_, alpha_of), (v, grad) in zip(jobs, out)]


# ---------------------------------------------------------------- fit and curvature

def fit(types, names, data, start, h=None, frozen=None, fallbacks=True):
    """polarizabilities.fit with exact gradients: minimize the summed ln RMS of `names` over ln alpha with
    L-BFGS-B. `types`: (molecule, label) -> type; `frozen`: (molecule, label) -> alpha for atoms kept at a
    value. Returns ({molecule: ln RMS}, {type: alpha}). `h` (the finite-difference step) is accepted and
    unused. fallbacks=False skips the two fallback runs below and fails at once."""
    frozen = frozen or {}
    names = sorted(names)                            # fixed order, so sums repeat exactly
    keys = sorted({t for (m, _), t in types.items() if m in names})
    type_of = {m: {lab: t for (mm, lab), t in types.items() if mm == m} for m in names}
    index = {t: i for i, t in enumerate(keys)}

    def jobs(x):
        alpha = dict(zip(keys, np.exp(x)))
        return [(m, {lab: alpha[t] for lab, t in type_of[m].items()}) for m in names]

    if not keys:                                     # every atom frozen: just evaluate
        return {m: v for m, (v, _) in zip(names, _evaluate(jobs([]), data, frozen))}, {}

    def objective(x):
        total, grad = 0.0, np.zeros(len(x))
        for (m, _), (value, g) in zip(jobs(x), _evaluate(jobs(x), data, frozen)):
            total += value                           # summed in the fixed order of names
            for lab, gi in g.items():
                grad[index[type_of[m][lab]]] += gi
        return total, grad

    # Tighter than scipy's defaults: with exact gradients the minimum can be found to ~1e-8 in the
    # gradient; the default ftol stops ~1e-6 short along flat directions.
    options = {"ftol": 1e-15, "gtol": 1e-9, "maxiter": 1000}
    res = minimize(objective, np.log([start[t] for t in keys]), jac=True, method="L-BFGS-B", options=options)
    if not res.success:                              # a line search stopped at rounding level: restart once
        res = minimize(objective, res.x, jac=True, method="L-BFGS-B", options=options)
    if fallbacks and not (res.success or np.abs(res.jac).max() < 1e-5):
        # Only reached on failure, so other fits are unchanged. Try again from a start with every near-zero
        # type lifted to 1e-3 bohr^3, and with scipy's default tolerances; keep the lowest objective among
        # the runs that converge.
        print(f"fit: {names}: {res.message}; largest |gradient| {np.abs(res.jac).max():.2e} at "
              f"{keys[int(np.abs(res.jac).argmax())]}; trying fallbacks", flush=True)
        tries = [minimize(objective, np.maximum(res.x, np.log(1e-3)), jac=True, method="L-BFGS-B", options=options),
                 minimize(objective, res.x, jac=True, method="L-BFGS-B")]
        good = [r for r in tries if r.success or np.abs(r.jac).max() < 1e-5]
        for r in tries:
            print(f"  fallback: {r.message}; objective {r.fun:.10f} (failed run {res.fun:.10f})", flush=True)
        res = min(good, key=lambda r: r.fun) if good else res
    assert res.success or np.abs(res.jac).max() < 1e-5, f"{names}: {res.message}"
    return {m: v for m, (v, _) in zip(names, _evaluate(jobs(res.x), data, frozen))}, dict(zip(keys, np.exp(res.x)))


def curvature(name, alpha_of, data, h=None):
    """polarizabilities.curvature with the exact Hessian: (labels, ln alpha, ln RMS, Hessian in ln alpha).
    `h` (the finite-difference step) is accepted and unused."""
    labels = list(alpha_of)
    on, ln_alpha, arrays = _polarizable(name, alpha_of, data)
    assert sorted(on) == sorted(labels), "curvature: every label needs alpha > 0"
    order = [on.index(lab) for lab in labels]          # the order of alpha_of, as in polarizabilities.py
    hess = np.asarray(_hessian(ln_alpha, *arrays))[np.ix_(order, order)]
    return labels, np.asarray(ln_alpha)[order], float(_ln_rms_of_ln_alpha(ln_alpha, *arrays)), hess
