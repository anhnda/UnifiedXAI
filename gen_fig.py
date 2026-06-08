"""
Generate Figure 1 (spectrum.pdf) for the paper.

Plots the interaction-order spectrum s_k vs k for the three synthetic testbed
functions (additive, pairwise, third-order), with the tolerance line tau and
the certified selected order k_hat marked, matching the Section 5.1 caption.

Uses the SAME closed-form / estimated spectra as verify_section6.py. By default
it uses the exact closed-form s_k (clean for a figure); set USE_ESTIMATED=True
to instead draw the estimated s_hat_k from a single seed.

No torch. Pure numpy + matplotlib. Run yourself:  python make_figure1.py
"""

import numpy as np
import matplotlib.pyplot as plt

USE_ESTIMATED = False     # True -> draw s_hat from estimate_spectrum() instead
TAU = 0.05
K_MAX = 4

# Closed-form spectra s_k = eps_k / eps_0 for the three functions.
# additive : all variance order 1            -> (1, 0, 0, 0, 0)
# pairwise : linear part + one order-2 term  -> s1 = Var(order>=2)/Var
# third    : single order-3 term             -> (1, 1, 1, 0, 0)
#
# pairwise variances (normalized Hermite, seed=1 in make_pairwise):
#   order-1 variance = sum a_i^2,  order-2 variance = 1 (h1 h1 unit var).
# We recompute s1 exactly from the same coefficients used in the verifier.

def pairwise_s1():
    rng = np.random.default_rng(1)
    a = rng.normal(size=5)
    var1 = np.sum(a ** 2)
    var2 = 1.0
    total = var1 + var2
    return var2 / total            # = eps_1 / eps_0

SPECTRA = {
    "additive  $f=\\sum_i g_i(x_i)$":            [1.0, 0.0, 0.0, 0.0, 0.0],
    "pairwise  $f=x_1x_2+\\sum_i g_i(x_i)$":     [1.0, pairwise_s1(), 0.0, 0.0, 0.0],
    "third     $f=x_1x_2x_3$":                   [1.0, 1.0, 1.0, 0.0, 0.0],
}

# Estimated-spectrum option pulls from the verifier (must be importable).
if USE_ESTIMATED:
    from verify_section6 import (estimate_spectrum, make_additive,
                                 make_pairwise, make_third)
    tfs = {"additive  $f=\\sum_i g_i(x_i)$": make_additive(),
           "pairwise  $f=x_1x_2+\\sum_i g_i(x_i)$": make_pairwise(),
           "third     $f=x_1x_2x_3$": make_third()}
    SPECTRA = {}
    for label, tf in tfs.items():
        est = estimate_spectrum(tf, n=20000, m=20000, K=K_MAX, seed=0)
        SPECTRA[label] = list(est["s_hat"])


def selected_order(s):
    for k, sk in enumerate(s):
        if sk <= TAU:
            return k
    return None


def main():
    plt.rcParams.update({
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    })
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ks = np.arange(K_MAX + 1)
    markers = ["o", "s", "^"]
    colors = ["#2b6cb0", "#c05621", "#2f855a"]

    for (label, s), mk, col in zip(SPECTRA.items(), markers, colors):
        s = np.array(s[:K_MAX + 1])
        ax.plot(ks, s, marker=mk, color=col, lw=1.8, ms=6, label=label)
        khat = selected_order(s)
        if khat is not None:
            ax.scatter([khat], [s[khat]], s=160, facecolors="none",
                       edgecolors=col, linewidths=2.0, zorder=5)

    ax.axhline(TAU, ls="--", color="0.4", lw=1.2)
    ax.text(K_MAX, TAU + 0.03, rf"$\tau={TAU}$", ha="right", va="bottom",
            color="0.3", fontsize=10)

    ax.set_xlabel(r"interaction order $k$")
    ax.set_ylabel(r"spectrum $s_k = \varepsilon_k/\varepsilon_0$")
    ax.set_xticks(ks)
    ax.set_ylim(-0.05, 1.08)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.set_title("Interaction-order spectrum (circled = certified $\\widehat{k}$)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig("spectrum.pdf", bbox_inches="tight")
    fig.savefig("spectrum.png", bbox_inches="tight", dpi=200)
    print("wrote spectrum.pdf and spectrum.png")


if __name__ == "__main__":
    main()