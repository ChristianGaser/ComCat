"""
test_comcat_whitening.py
========================
Inference on harmonized data: comcat(..., return_whitening=True), comcat_whiten() and
comcat_glm(), i.e. generalized least squares with the correlation that the
harmonization introduces between the scans (Li et al., 2023, for ComCAT's model).

1. Operator: for a single feature (no empirical Bayes), the harmonized data are
   L y + const for every option that keeps the harmonization linear: sites, penalized
   or linear nuisance terms, a reference site, a site with a single subject, subject
   terms.
2. Exactness: with one site and linear nuisance terms, comcat_glm() equals the one-step
   GLM with the nuisance terms in the design (t and degrees of freedom).
3. False positives: groups distributed unevenly over the sites and an IQM that differs
   between the groups.  The GLM on harmonized data is too liberal; comcat_glm() is not
   (two-sided alpha 0.05).  With unequal site variances and the scale step it is
   conservative, because the scale step is not part of the correlation model.
4. With a true effect, the GLS estimate is unbiased.
5. The order of the subjects does not change the results.
6. Warnings and errors: design columns that were not preserved, clipping, cross-fitting,
   return signatures.

Run:
    python tests/test_comcat_whitening.py
"""

import os
import sys
import warnings

import numpy as np
from numpy.linalg import matrix_rank, pinv
from scipy import stats

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from comcat import comcat, comcat_crossfit, comcat_glm, comcat_whiten  # noqa: E402

warnings.simplefilter('ignore', RuntimeWarning)


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name:60s} {detail}")
    if not cond:
        raise AssertionError(f"{name} {detail}")


def ols_t(Y, D, col):
    """t of column col of design D (n, p) for every feature of Y (p_feat, n), and df."""
    pD = pinv(D)
    B = pD @ Y.T
    R = Y.T - D @ B
    df = D.shape[0] - matrix_rank(D)
    s2 = np.sum(R ** 2, axis=0) / df
    return B[col] / np.sqrt(s2 * (pD @ pD.T)[col, col]), df


def simulate(sizes, seed=0, p=2000, scale_sd=0.0, effect=0.0):
    """Sites with additive effects (and noise SD exp(N(0, scale_sd))), a group whose
    share rises from 15% to 85% over the sites, age, and two IQMs: the first differs
    between the groups and the sites and has a linear effect, the second a non-linear
    one."""
    rng = np.random.default_rng(seed)
    sizes = np.asarray(sizes)
    K = len(sizes)
    site = np.repeat(np.arange(K), sizes)
    n = len(site)
    grp = (rng.random(n) < np.linspace(0.15, 0.85, K)[site]).astype(float)
    age = rng.uniform(20, 80, n)
    Z = np.column_stack([0.6 * grp + rng.standard_normal(n) + rng.normal(0, 0.5, K)[site],
                         rng.standard_normal(n)])
    sd = np.exp(rng.normal(0, scale_sd, K))
    Y = (5 + rng.normal(0, 1, (p, K))[:, site] + 0.02 * (age - 50) + effect * grp
         + np.outer(rng.normal(0.4, 0.2, p), Z[:, 0])
         + np.outer(rng.normal(0.3, 0.1, p), np.tanh(Z[:, 1]))
         + rng.standard_normal((p, n)) * sd[site])
    return Y, site, Z, age, grp


def test_operator():
    print("\n[1] Harmonized data = L y + const (one feature, no empirical Bayes)")
    rng = np.random.default_rng(1)
    sizes = [1, 12, 30, 25, 40]
    site = np.repeat(np.arange(len(sizes)), sizes)
    n = len(site)
    age = rng.uniform(20, 80, n)
    grp = (rng.random(n) < 0.3).astype(float)
    Z = np.column_stack([0.5 * grp + rng.standard_normal(n) + 0.3 * site,
                         np.tanh(rng.standard_normal(n))])
    y = (2 + rng.standard_normal(len(sizes))[site] + 0.4 * Z[:, 0] + 0.3 * Z[:, 1] ** 2
         + rng.standard_normal(n))[None, :]
    cases = {
        'sites, P-splines, single-subject site': dict(),
        'sites, linear nuisance': dict(nuisance_model='linear'),
        'reference site': dict(ref_batch=2),
        'reference site, linear nuisance': dict(ref_batch=3, nuisance_model='linear'),
        'one site': dict(one_site=True),
    }
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for tag, opts in cases.items():
            b = None if opts.pop('one_site', False) else site
            yh, *_, wh = comcat(y, b, Z, np.column_stack([age, grp]), mean_only=True,
                                clip=False, return_whitening=True, **opts)
            spread = float(np.ptp(yh - y @ wh['L'].T))
            check(f"{tag}: Y_h - L y is constant", spread < 1e-9, f"spread={spread:.1e}")
            check(f"{tag}: exact (no approximation listed)", wh['approximate'] == [])
        # subject terms (traveling subjects): 12 subjects scanned at 3 sites
        subj = np.repeat(np.arange(12), 3)
        s3 = np.tile(np.arange(3), 12)
        Zs = rng.standard_normal((36, 1))
        ys = (rng.standard_normal(12)[subj] + rng.standard_normal(3)[s3] + 0.5 * Zs[:, 0]
              + 0.3 * rng.standard_normal(36))[None, :]
        yh, *_, wh = comcat(ys, s3, Zs, None, subject=subj, clip=False,
                            return_whitening=True)
        spread = float(np.ptp(yh - ys @ wh['L'].T))
        check("subject terms: Y_h - L y is constant", spread < 1e-9, f"spread={spread:.1e}")


def test_exact_one_site():
    print("\n[2] One site, linear nuisance: comcat_glm = one-step GLM")
    rng = np.random.default_rng(0)
    n, p = 80, 300
    age = rng.uniform(20, 80, n)
    grp = (rng.random(n) < 0.5).astype(float)
    Z = np.column_stack([0.6 * grp + rng.standard_normal(n), 0.01 * age + rng.standard_normal(n)])
    Y = 5 + 0.3 * Z[:, :1].T + 0.2 * Z[:, 1:].T + 0.02 * age + rng.standard_normal((p, n))
    Yh, *_, wh = comcat(Y, None, Z, np.column_stack([age, grp]), nuisance_model='linear',
                        clip=False, return_whitening=True)
    D = np.column_stack([np.ones(n), age, grp])
    res = comcat_glm(Yh, D, [0, 0, 1], wh)
    t1, df1 = ols_t(Y, np.column_stack([np.ones(n), Z, age, grp]), 4)
    check("rank = n - number of nuisance columns", wh['rank'] == n - 2, f"rank={wh['rank']}")
    check("df equal to the one-step GLM", res['df'] == df1, f"{res['df']} vs {df1}")
    err = float(np.max(np.abs(res['t'] - t1)))
    check("t equal to the one-step GLM", err < 1e-9, f"max_abs={err:.1e}")
    # a design that is a subset of the preserved covariates is fine
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        comcat_glm(Yh, np.column_stack([np.ones(n), grp]), [0, 1], wh)
    check("subset of the preserved covariates: no warning", True)
    # Y in either orientation
    res_t = comcat_glm(Yh.T, D, [0, 0, 1], wh)
    check("transposed Y gives the same t", np.allclose(res_t['t'], res['t']))


def test_false_positives():
    print("\n[3] Null data, groups unevenly spread over the sites (two-sided 0.05)")
    # (sizes, SD of the log site noise SD, mean_only, lower and upper bound of the FPR).
    # With unequal site variances and the scale step, which the correlation model does
    # not contain, the test is conservative (as in Li et al., 2023); only the upper
    # bound is checked there.
    for sizes, scale_sd, mean_only, lo, hi in [([10, 15, 20, 25, 30], 0.0, True, .035, .065),
                                              ([10, 15, 20, 25, 30], 0.0, False, .035, .07),
                                              ([40, 60, 80, 100], 0.3, True, .035, .065),
                                              ([40, 60, 80, 100], 0.3, False, 0.0, .065)]:
        Y, site, Z, age, grp = simulate(sizes, seed=1000, scale_sd=scale_sd)
        n = len(site)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            Yh, *_, wh = comcat(Y, site, Z, np.column_stack([age, grp]), mean_only=mean_only,
                                clip=False, return_whitening=True)
        D = np.column_stack([np.ones(n), age, grp])
        t_naive, df_naive = ols_t(Yh, D, 2)
        res = comcat_glm(Yh, D, [0, 0, 1], wh)
        fpr_naive = np.mean(np.abs(t_naive) > stats.t.ppf(0.975, df_naive))
        fpr_gls = np.mean(np.abs(res['t']) > stats.t.ppf(0.975, res['df']))
        tag = f"n={n}, scale_sd={scale_sd}, mean_only={mean_only}"
        check(f"{tag}: GLM on harmonized data too liberal", fpr_naive > 0.065,
              f"FPR={fpr_naive:.3f}")
        check(f"{tag}: comcat_glm within {lo}-{hi}", lo <= fpr_gls < hi,
              f"FPR={fpr_gls:.3f} df={res['df']}")


def test_unbiased():
    print("\n[4] True group effect 0.3: GLS estimate unbiased")
    Y, site, Z, age, grp = simulate([30, 40, 50, 60], seed=7, effect=0.3)
    n = len(site)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        Yh, *_, wh = comcat(Y, site, Z, np.column_stack([age, grp]), mean_only=True,
                            clip=False, return_whitening=True)
    res = comcat_glm(Yh, np.column_stack([np.ones(n), age, grp]), [0, 0, 1], wh)
    m, se = float(np.mean(res['con'])), float(np.std(res['con']) / np.sqrt(res['con'].size))
    check("mean estimate within 3 SE of 0.3", abs(m - 0.3) < 3 * se + 1e-3,
          f"mean={m:.4f} (SE {se:.4f})")


def test_order():
    print("\n[5] Order of the subjects")
    Y, site, Z, age, grp = simulate([10, 20, 30], seed=3, p=200)
    n = len(site)
    perm = np.random.default_rng(0).permutation(n)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for idx in (np.arange(n), perm):
            Yh, *_, wh = comcat(Y[:, idx], site[idx], Z[idx], np.column_stack([age, grp])[idx],
                                mean_only=True, clip=False, return_whitening=True)
            D = np.column_stack([np.ones(n), age[idx], grp[idx]])
            out.append(comcat_glm(Yh, D, [0, 0, 1], wh)['t'])
    err = float(np.max(np.abs(out[0] - out[1])))
    check("t does not depend on the order", err < 1e-8, f"max_abs={err:.1e}")


def test_warnings_and_signatures():
    print("\n[6] Warnings, errors and return signatures")
    Y, site, Z, age, grp = simulate([20, 30, 40], seed=5, p=50)
    n = len(site)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = comcat(Y, site, Z, age, mean_only=True, clip=False, return_whitening=True)
        out_e = comcat(Y, site, Z, age, mean_only=True, clip=False, return_whitening=True,
                       return_estimates=True)
    check("5 outputs with return_whitening", len(out) == 5 and 'W' in out[4])
    check("6 outputs with return_estimates", len(out_e) == 6 and 'W' in out_e[5]
          and 'grand_mean' in out_e[4])
    check("approximation listed (empirical Bayes)", any('Bayes' in a for a in out[4]['approximate']))
    wh = out[4]
    # grp was not preserved here: its effect was partly removed with the IQM
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        comcat_whiten(out[0], np.column_stack([np.ones(n), age, grp]), wh)
    check("warning for a design column that was not preserved",
          any('not preserved' in str(x.message) for x in w))
    # clipping
    Yc = np.abs(Y - 5) * 0.05
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        comcat(Yc, site, Z, age, return_whitening=True)
    check("warning when clipping changed values", any('Clipping' in str(x.message) for x in w))
    try:
        comcat_crossfit(Y, site, Z, age, return_whitening=True)
        ok = False
    except ValueError:
        ok = True
    check("comcat_crossfit rejects return_whitening", ok)
    Yw, Dw = comcat_whiten(out[0], np.column_stack([np.ones(n), age]), wh)
    check("whitened shapes", Yw.shape == (Y.shape[0], wh['rank']) and Dw.shape == (wh['rank'], 2))


if __name__ == '__main__':
    tests = [v for k, v in list(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
    print(f"\nAll {len(tests)} test groups passed.")
