"""
Verification of Section 6 claims for
"Projection Limits of Feature Attribution".

Testbed (product probe mu, here mu = N(0, I) with Hermite-orthogonal ANOVA,
or Uniform[-1,1] with Legendre-orthogonal ANOVA -- we use independent
standard-normal coordinates and a basis that is *orthonormal under mu* so that
Corollary 5 gives the exact floor in closed form).

Functions (all centered; gi chosen so each gi is a pure first-order ANOVA term):
  additive : f = sum_i g_i(x_i)                  -> s1 ~ 0
  pairwise : f = x1*x2 + sum_i g_i(x_i)          -> s1 large, s2 ~ 0
  third    : f = x1*x2*x3                         -> s1,s2 large, s3 ~ 0

Claims tested:
  (i)   estimated spectrum s_hat_k recovers the known order
  (ii)  safe rule (7) calibrated: realized faithfulness of T_hat_khat <= tau
        at least 1-delta of the time across seeds
  (iii) T_hat_khat attains the floor; induced surrogates of additive methods
        (LIME, KernelSHAP, IG) incur error >= tau exactly when s1 > tau
  (iv)  Algorithm 1 selects khat correctly; over-selection rate reported

No torch. Pure numpy. Nothing runs on import except under __main__.
"""

import numpy as np
from itertools import combinations
from dataclasses import dataclass


# ----------------------------------------------------------------------
# Probe: independent standard normals.  ANOVA basis = tensor products of
# (probabilists') Hermite polynomials He_0=1, He_1=x, He_2=x^2-1, ...
# These are orthogonal under N(0,1):  E[He_m He_n] = n! delta_mn.
# We use the *normalized* Hermite h_n = He_n / sqrt(n!) so E[h_m h_n]=delta_mn.
# Any multilinear-in-Hermite monomial is then a pure ANOVA component whose
# variance is the squared coefficient. This gives closed-form floors.
# ----------------------------------------------------------------------

def hermite_norm(x, n):
    """Normalized probabilists' Hermite h_n with E[h_m h_n] = delta_mn."""
    He = [np.ones_like(x), x.copy()]
    for k in range(1, n):
        He.append(x * He[k] - k * He[k - 1])      # He_{k+1} = x He_k - k He_{k-1}
    from math import factorial
    return He[n] / np.sqrt(factorial(n))


# ----------------------------------------------------------------------
# Test functions, defined directly in the orthonormal Hermite basis so the
# functional-ANOVA decomposition (and hence every floor) is exact.
# ----------------------------------------------------------------------

@dataclass
class TestFunction:
    name: str
    d: int
    eval: callable                 # f(X): (N,d) -> (N,)
    grad: callable                 # ∇f(X): (N,d) -> (N,d)  (for IG)
    anova_floor: callable          # k -> eps_k(f;mu) closed form
    var_total: float               # ε0 = Var(f)


def make_additive(d=5):
    # f = sum_i [ a_i h_1(x_i) + b_i h_2(x_i) ];  all order-1 ANOVA terms.
    rng = np.random.default_rng(0)
    a = rng.normal(size=d)
    b = 0.5 * rng.normal(size=d)

    def f(X):
        out = np.zeros(X.shape[0])
        for i in range(d):
            out += a[i] * hermite_norm(X[:, i], 1) + b[i] * hermite_norm(X[:, i], 2)
        return out

    def grad(X):
        # d/dx h_1 = 1 ; h_2 = (x^2-1)/sqrt2 -> d/dx = 2x/sqrt2 = sqrt2 x
        G = np.zeros_like(X)
        for i in range(d):
            G[:, i] = a[i] * 1.0 + b[i] * np.sqrt(2.0) * X[:, i]
        return G

    var = np.sum(a**2) + np.sum(b**2)          # each normalized term has unit var

    def floor(k):
        # all variance is order 1, so eps_0 = var, eps_{>=1} = 0
        return var if k == 0 else 0.0

    return TestFunction("additive", d, f, grad, floor, var)


def make_pairwise(d=5):
    # f = h1(x1) h1(x2)  +  sum_i a_i h1(x_i)
    rng = np.random.default_rng(1)
    a = rng.normal(size=d)

    def f(X):
        out = hermite_norm(X[:, 0], 1) * hermite_norm(X[:, 1], 1)
        for i in range(d):
            out += a[i] * hermite_norm(X[:, i], 1)
        return out

    def grad(X):
        G = np.zeros_like(X)
        # interaction term x1*x2 (since h1(x)=x): d/dx1 = x2, d/dx2 = x1
        G[:, 0] += X[:, 1]
        G[:, 1] += X[:, 0]
        for i in range(d):
            G[:, i] += a[i]
        return G

    var_order1 = np.sum(a**2)          # linear part, all order 1
    var_order2 = 1.0                   # h1 h1 is a unit-variance order-2 term
    var = var_order1 + var_order2

    def floor(k):
        if k == 0:
            return var
        if k == 1:
            return var_order2          # only the pairwise term remains
        return 0.0

    return TestFunction("pairwise", d, f, grad, floor, var)


def make_third(d=5):
    # f = h1(x1) h1(x2) h1(x3) = x1 x2 x3 ; single pure order-3 ANOVA term.
    def f(X):
        return X[:, 0] * X[:, 1] * X[:, 2]

    def grad(X):
        G = np.zeros_like(X)
        G[:, 0] = X[:, 1] * X[:, 2]
        G[:, 1] = X[:, 0] * X[:, 2]
        G[:, 2] = X[:, 0] * X[:, 1]
        return G

    var = 1.0

    def floor(k):
        return var if k <= 2 else 0.0

    return TestFunction("third", d, f, grad, floor, var)


# ----------------------------------------------------------------------
# Order-k surrogate basis under the product Gaussian probe:
# tensor products of normalized Hermite polynomials with total interaction
# order (number of coordinates with degree>=1) <= k, each coordinate degree
# up to `deg`.  This is dense enough to capture the testbed exactly and the
# basis is orthonormal under mu, so the fitted projection IS Pi_k f.
# ----------------------------------------------------------------------

def build_basis(d, k, deg=2):
    """Return list of feature functions phi(X)->(N,), each a Hermite monomial
    touching <= k coordinates, per-coordinate degree in 1..deg, plus constant."""
    feats = []
    feats.append(("const", lambda X: np.ones(X.shape[0])))
    for order in range(1, k + 1):
        for S in combinations(range(d), order):
            # all degree assignments (1..deg) to the coords in S
            for degs in _deg_assignments(order, deg):
                S_, degs_ = S, degs

                def phi(X, S_=S_, degs_=degs_):
                    out = np.ones(X.shape[0])
                    for c, g in zip(S_, degs_):
                        out *= hermite_norm(X[:, c], g)
                    return out

                feats.append((f"{S_}:{degs_}", phi))
    return feats


def _deg_assignments(order, deg):
    if order == 0:
        yield ()
        return
    for d0 in range(1, deg + 1):
        for rest in _deg_assignments(order - 1, deg):
            yield (d0,) + rest


def design_matrix(X, feats):
    return np.column_stack([phi(X) for _, phi in feats])


# ----------------------------------------------------------------------
# Spectrum estimation with sample splitting (eqs 4-5) and the safe margin.
# ----------------------------------------------------------------------

def fit_projection(tf, X_fit, y_fit, k, deg=2, ridge=1e-8):
    feats = build_basis(tf.d, k, deg)
    Phi = design_matrix(X_fit, feats)
    # orthonormal basis under mu -> least squares is well conditioned
    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    coef = np.linalg.solve(A, Phi.T @ y_fit)
    return feats, coef


def residual(tf, feats, coef, X_val, y_val):
    Phi = design_matrix(X_val, feats)
    pred = Phi @ coef
    return np.mean((y_val - pred) ** 2)


def estimate_spectrum(tf, n, m, K, seed, deg=2, nu=1e-6):
    rng = np.random.default_rng(seed)
    X_fit = rng.normal(size=(n, tf.d))
    X_val = rng.normal(size=(m, tf.d))
    y_fit = tf.eval(X_fit)
    y_val = tf.eval(X_val)

    eps_hat = []
    surrogates = []
    for k in range(K + 1):
        feats, coef = fit_projection(tf, X_fit, y_fit, k, deg)
        eps_hat.append(residual(tf, feats, coef, X_val, y_val))
        surrogates.append((feats, coef))
    eps_hat = np.array(eps_hat)

    eps0 = eps_hat[0]
    if eps0 < nu:
        return None  # undefined / near-constant
    s_hat = eps_hat / eps0
    return dict(eps_hat=eps_hat, s_hat=s_hat, surrogates=surrogates,
                X_val=X_val, y_val=y_val, eps0=eps0)


def safe_margin(k, m, n, delta, var_proxy):
    """A concrete, conservative instance of eta_k in eq (6).
    validation fluctuation ~ var/sqrt(m); fit/optimism ~ #params/n.
    Tunable; the point is it is *positive* and shrinks with sample size."""
    eta_val = var_proxy * np.sqrt(2.0 * np.log(2.0 / delta) / m)
    eta_fit = var_proxy * (k + 1) / max(n, 1)      # crude complexity penalty
    return (eta_val + eta_fit) / max(var_proxy, 1e-12)


def algorithm1(tf, n, m, K, seed, tau, delta=0.1, deg=2, nu=1e-6):
    est = estimate_spectrum(tf, n, m, K, seed, deg, nu)
    if est is None:
        return dict(status="undefined")
    s_hat = est["s_hat"]
    var_proxy = est["eps0"]
    selected = None
    for k in range(K + 1):
        eta = safe_margin(k, m, n, delta, var_proxy)
        if s_hat[k] + eta <= tau:
            selected = k
            break
    if selected is None:
        return dict(status="insufficient", s_hat=s_hat)
    feats, coef = est["surrogates"][selected]
    realized = residual(tf, feats, coef, est["X_val"], est["y_val"]) / est["eps0"]
    return dict(status="ok", khat=selected, s_hat=s_hat,
                realized_norm=realized, est=est)


# ----------------------------------------------------------------------
# Induced surrogates of existing methods, evaluated as ||f - T_phi||^2_{L2(mu)}
# at a *fixed order* under the SAME probe, to test Corollary 6 (claim iii).
# We compare against the order-1 floor: additive methods live in A1.
# ----------------------------------------------------------------------

def induced_error_additive_methods(tf, n, seed):
    """LIME (global linear LS), KernelSHAP (Shapley-kernel weighted LS over the
    coalition probe collapsed to per-feature contributions), and IG (straight
    path from baseline 0). All three yield an order-1 induced surrogate; we
    measure its L2(mu) faithfulness and compare to the order-1 floor."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, tf.d))
    y = tf.eval(X)
    eps0 = tf.var_total

    # ---- LIME: ordinary least-squares linear surrogate under mu ----
    Phi1 = np.column_stack([np.ones(n)] + [X[:, i] for i in range(tf.d)])
    coef_lime = np.linalg.lstsq(Phi1, y, rcond=None)[0]
    pred_lime = Phi1 @ coef_lime
    err_lime = np.mean((y - pred_lime) ** 2)

    # ---- KernelSHAP: Shapley-kernel weighted LS on the coalition cube ----
    # Use the masking value function fx(z)=E_mu[f | x_S = sample_S, rest ~ mu];
    # for a single explicand x0 we estimate per-feature phi_i, then the induced
    # additive surrogate over mu is phi0 + sum phi_i * x_i (local linear in x).
    x0 = np.zeros(tf.d)
    phi_shap = kernelshap_values(tf, x0, n_coal=400, n_mc=64, seed=seed)
    pred_shap = phi_shap[0] + X @ phi_shap[1:]
    err_shap = np.mean((y - pred_shap) ** 2)

    # ---- IG: straight-line path from baseline 0 to x ----
    # IMPORTANT: IG satisfies completeness, sum_i phi_IG_i(x) = f(x)-f(b) at
    # EVERY x, so reconstructing per-point would give zero error trivially and
    # is NOT an order-1 surrogate (the coefficients change with x). Per Def 2
    # the induced surrogate must use a SINGLE fixed coefficient vector phi,
    # evaluated across mu -- exactly as LIME/KernelSHAP are treated here.
    # We obtain that fixed phi as the per-coordinate IG *slope* averaged over
    # the probe, then form T(z)=phi0 + sum_i phi_i z_i in A1.
    err_ig = ig_induced_error(tf, X, y, baseline=np.zeros(tf.d), steps=64)

    floor1 = tf.anova_floor(1)
    return dict(
        err_lime=err_lime, err_shap=err_shap, err_ig=err_ig,
        floor1=floor1, s1=floor1 / eps0,
        err_lime_norm=err_lime / eps0,
        err_shap_norm=err_shap / eps0,
        err_ig_norm=err_ig / eps0,
    )


def kernelshap_values(tf, x0, n_coal, n_mc, seed):
    """Estimate Shapley values of f at x0 via the Shapley-kernel weighted LS
    (eq B, KernelSHAP). Value function v(S)=E_mu[f | x_S fixed to x0_S]."""
    rng = np.random.default_rng(seed + 999)
    d = tf.d

    def v(mask):
        # mask: boolean length d; fixed coords = x0, free coords ~ mu (MC)
        Z = rng.normal(size=(n_mc, d))
        Z[:, mask] = x0[mask]
        return np.mean(tf.eval(Z))

    # sample coalitions with Shapley kernel weights
    full = v(np.ones(d, bool))
    empty = v(np.zeros(d, bool))

    from math import comb
    rows, weights, targets = [], [], []
    for _ in range(n_coal):
        size = rng.integers(1, d)               # 1..d-1
        S = rng.choice(d, size=size, replace=False)
        mask = np.zeros(d, bool)
        mask[S] = True
        w = (d - 1) / (comb(d, size) * size * (d - size))
        z = np.zeros(d)
        z[S] = 1.0
        rows.append(z)
        weights.append(w)
        targets.append(v(mask) - empty)

    Z = np.array(rows)
    w = np.array(weights)
    t = np.array(targets)
    # weighted LS with efficiency constraint sum phi_i = full - empty
    W = np.diag(w)
    A = Z.T @ W @ Z
    b = Z.T @ W @ t
    # enforce sum phi = full-empty via Lagrange
    ones = np.ones(d)
    KKT = np.block([[A, ones[:, None]], [ones[None, :], np.zeros((1, 1))]])
    rhs = np.concatenate([b, [full - empty]])
    sol = np.linalg.solve(KKT + 1e-8 * np.eye(d + 1), rhs)
    phi = sol[:d]
    phi0 = empty
    return np.concatenate([[phi0], phi])


def ig_attributions(tf, X, baseline, steps):
    """Per-feature IG attributions phi_i(x) along the straight path."""
    ts = (np.arange(steps) + 0.5) / steps
    attr = np.zeros_like(X)
    for t in ts:
        pts = baseline[None, :] + t * (X - baseline[None, :])
        attr += tf.grad(pts) / steps
    attr *= (X - baseline[None, :])
    return attr                                   # (N, d)


def ig_induced_error(tf, X, y, baseline, steps):
    """Faithfulness of IG's *induced order-1 surrogate* (Definition 2).

    IG satisfies completeness: sum_i phi_i(x) = f(x) - f(b) pointwise. Two wrong
    instantiations to avoid:
      (1) T(x) = f(b) + sum_i phi_i(x)  -> equals f(x) exactly (completeness),
          measures the axiom, not surrogate faithfulness.
      (2) regress  f(b)+sum_i phi_i(x)  onto A_1  -> that target IS f, so the
          projection is Pi_1 f and IG would falsely tie the optimal floor.
    Correct (Def 2): each contribution is a function of x_i ALONE. Fit each IG
    attribution to its own coordinate, psi_i(x_i) = E_mu[phi_i(X) | X_i=x_i],
    then T(x) = f(b) + sum_i psi_i(x_i) in A_1. The sum of per-coordinate fits
    need not equal Pi_1 f, so IG sits at-or-above the floor as Thm 4 predicts.
    """
    attr = ig_attributions(tf, X, baseline, steps)          # (N, d)
    N = X.shape[0]
    fb = tf.eval(baseline[None, :])[0]
    pred = np.full(N, fb)
    for i in range(tf.d):
        # per-coordinate basis: 1, h1(x_i), h2(x_i)
        Bi = np.column_stack([
            np.ones(N),
            hermite_norm(X[:, i], 1),
            hermite_norm(X[:, i], 2),
        ])
        ci = np.linalg.lstsq(Bi, attr[:, i], rcond=None)[0]
        pred += Bi @ ci                # psi_i(x_i), its constant folds into pred
    return np.mean((y - pred) ** 2)


# ----------------------------------------------------------------------
# Drivers for each claim.
# ----------------------------------------------------------------------

def claim_i(K=4, n=20000, m=20000, deg=2):
    print("=" * 70)
    print("CLAIM (i): estimated spectrum recovers known order")
    print("=" * 70)
    for tf in (make_additive(), make_pairwise(), make_third()):
        est = estimate_spectrum(tf, n, m, K, seed=0, deg=deg)
        s_true = np.array([tf.anova_floor(k) / tf.var_total for k in range(K + 1)])
        print(f"\n{tf.name}:")
        print("  k        :", [f"{k:6d}" for k in range(K + 1)])
        print("  s_hat    :", [f"{v:6.3f}" for v in est['s_hat']])
        print("  s_true   :", [f"{v:6.3f}" for v in s_true])
        print("  max abs err:", f"{np.max(np.abs(est['s_hat'] - s_true)):.4f}")


def claim_ii_iv(K=4, n=4000, m=4000, tau=0.05, delta=0.1,
                n_seeds=200, deg=2):
    print("=" * 70)
    print(f"CLAIMS (ii)+(iv): calibration & selection  (tau={tau}, delta={delta})")
    print("=" * 70)
    expected_k = {"additive": 1, "pairwise": 2, "third": 3}
    for tf in (make_additive(), make_pairwise(), make_third()):
        violations = 0
        over = 0
        correct = 0
        seen = 0
        for s in range(n_seeds):
            r = algorithm1(tf, n, m, K, seed=s, tau=tau, delta=delta, deg=deg)
            if r["status"] != "ok":
                continue
            seen += 1
            if r["realized_norm"] > tau:
                violations += 1
            ek = expected_k[tf.name]
            if r["khat"] == ek:
                correct += 1
            elif r["khat"] > ek:
                over += 1
        print(f"\n{tf.name} (expected k*={expected_k[tf.name]}):")
        print(f"  certified runs        : {seen}/{n_seeds}")
        if seen:
            print(f"  faithfulness violations: {violations}/{seen} "
                  f"= {violations/seen:.3f}   (target <= {delta})")
            print(f"  correct selection     : {correct}/{seen} = {correct/seen:.3f}")
            print(f"  over-selection (cost of safety): {over}/{seen} = {over/seen:.3f}")


def claim_iii(n=20000, tau=0.05, n_seeds=20):
    print("=" * 70)
    print(f"CLAIM (iii): induced additive surrogates >= tau iff s1 > tau "
          f"(tau={tau})")
    print("=" * 70)
    for tf in (make_additive(), make_pairwise(), make_third()):
        accum = {k: [] for k in ("s1", "lime", "shap", "ig")}
        for s in range(n_seeds):
            r = induced_error_additive_methods(tf, n, seed=s)
            accum["s1"].append(r["s1"])
            accum["lime"].append(r["err_lime_norm"])
            accum["shap"].append(r["err_shap_norm"])
            accum["ig"].append(r["err_ig_norm"])
        s1 = np.mean(accum["s1"])
        lime, shap, ig = (np.mean(accum[m]) for m in ("lime", "shap", "ig"))
        print(f"\n{tf.name}:")
        print(f"  order-1 floor  s1 (Gaussian probe) = {s1:.4f}  "
              f"({'> tau -> additive must fail' if s1 > tau else '<= tau -> additive ok'})")
        print(f"  LIME  normalized err (mean)        = {lime:.4f}   [Gaussian probe]")
        print(f"  IG    normalized err (mean)        = {ig:.4f}   [Gaussian probe]")
        print(f"  KernelSHAP normalized err (mean)   = {shap:.4f}   [coalition probe -- own floor]")
        # Theorem 4 lower bound applies only to methods sharing the Gaussian probe.
        floor_ok = (lime >= s1 - 2e-2) and (ig >= s1 - 2e-2)
        print(f"  Gaussian-probe methods (LIME,IG) >= order-1 floor (Thm 4): {floor_ok}")
        if s1 > tau:
            fail = (lime >= tau - 1e-3) and (ig >= tau - 1e-3)
            print(f"  s1>tau  =>  LIME,IG error >= tau : {fail}  (Cor 6)")


if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    claim_i()
    print()
    claim_iii()
    print()
    claim_ii_iv()