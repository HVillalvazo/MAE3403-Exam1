# Claude (Anthropic) helped write this code
# region imports
import numpy as np
from scipy.stats import norm, t as t_dist
from scipy.integrate import quad
# endregion

# region function definitions

def lognormal_pdf(D, mu, sigma):
    """
    Standard log-normal probability density function.
    :param D: rock diameter
    :param mu: mean of ln(D)
    :param sigma: standard deviation of ln(D)
    :return: f(D)
    """
    if D <= 0:
        return 0.0
    return (1.0 / (D * sigma * np.sqrt(2 * np.pi))) * np.exp(-((np.log(D) - mu) ** 2) / (2 * sigma ** 2))

def lognormal_cdf(D, mu, sigma):
    """
    CDF of the log-normal distribution using scipy.stats.norm.
    :param D: rock diameter
    :param mu: mean of ln(D)
    :param sigma: standard deviation of ln(D)
    :return: F(D)
    """
    return norm.cdf((np.log(D) - mu) / sigma)

def truncated_lognormal_pdf(D, mu, sigma, Dmin, Dmax):
    """
    Normalized truncated log-normal PDF between Dmin and Dmax.
    :param D: rock diameter
    :param mu: mean of ln(D)
    :param sigma: standard deviation of ln(D)
    :param Dmin: minimum diameter (lower screen aperture)
    :param Dmax: maximum diameter (upper screen aperture)
    :return: f_trunc(D)
    """
    F_max = lognormal_cdf(Dmax, mu, sigma)
    F_min = lognormal_cdf(Dmin, mu, sigma)
    normalizer = F_max - F_min
    if normalizer == 0:
        return 0.0
    return lognormal_pdf(D, mu, sigma) / normalizer

def sample_truncated_lognormal(mu, sigma, Dmin, Dmax, N):
    """
    Sample N values from a truncated log-normal distribution using inverse CDF (quantile) method.
    :param mu: mean of ln(D)
    :param sigma: standard deviation of ln(D)
    :param Dmin: minimum diameter
    :param Dmax: maximum diameter
    :param N: number of samples
    :return: numpy array of N sampled diameters
    """
    # CDF values at the truncation bounds
    p_low = lognormal_cdf(Dmin, mu, sigma)
    p_high = lognormal_cdf(Dmax, mu, sigma)
    # Draw uniform samples in [p_low, p_high], then apply inverse CDF of log-normal
    u = np.random.uniform(p_low, p_high, N)
    # Inverse CDF: D = exp(mu + sigma * norm.ppf(u))
    samples = np.exp(mu + sigma * norm.ppf(u))
    return samples

def t_cdf(t_val, df):
    """
    CDF of the t-distribution using numerical integration (from HW3b approach).
    :param t_val: t statistic value
    :param df: degrees of freedom
    :return: P(T <= t_val)
    """
    return t_dist.cdf(t_val, df)

def one_sided_t_test(means_A, means_B, alpha=0.05):
    """
    Perform a one-sided two-sample t-test to determine if mean of B < mean of A.
    H0: mu_A - mu_B <= 0  (no significant difference)
    H1: mu_A - mu_B > 0   (supplier B has significantly smaller gravel)

    Uses the pooled variance approach assuming equal variances.
    :param means_A: array of sample means from supplier A
    :param means_B: array of sample means from supplier B
    :param alpha: significance level (default 0.05)
    :return: t_stat, t_critical, p_value, reject_H0 (bool)
    """
    n_A = len(means_A)
    n_B = len(means_B)
    xbar_A = np.mean(means_A)
    xbar_B = np.mean(means_B)
    s2_A = np.var(means_A, ddof=1)
    s2_B = np.var(means_B, ddof=1)

    # Pooled standard deviation
    sp2 = ((n_A - 1) * s2_A + (n_B - 1) * s2_B) / (n_A + n_B - 2)
    sp = np.sqrt(sp2)
    df = n_A + n_B - 2

    # t statistic: testing mu_A > mu_B  i.e., xbar_A - xbar_B > 0
    t_stat = (xbar_A - xbar_B) / (sp * np.sqrt(1/n_A + 1/n_B))
    t_critical = t_dist.ppf(1 - alpha, df)
    p_value = 1 - t_dist.cdf(t_stat, df)
    reject_H0 = t_stat > t_critical

    return t_stat, t_critical, p_value, reject_H0, xbar_A, xbar_B, s2_A, s2_B

def run_simulation(mu, sigma, Dmin, Dmax, n_samples=11, N=100):
    """
    Produce n_samples samples of N rocks each from a truncated log-normal distribution.
    Report sample mean and variance of each sample, plus mean and variance of the sampling mean.
    :param mu: mean of ln(D)
    :param sigma: standard deviation of ln(D)
    :param Dmin: minimum diameter
    :param Dmax: maximum diameter
    :param n_samples: number of samples (default 11)
    :param N: rocks per sample (default 100)
    :return: array of sample means, array of sample variances
    """
    sample_means = []
    sample_variances = []

    print(f"\n{'Sample':>8} {'Mean D_bar':>12} {'Variance S^2':>14}")
    print("-" * 36)
    for i in range(n_samples):
        rocks = sample_truncated_lognormal(mu, sigma, Dmin, Dmax, N)
        d_bar = np.mean(rocks)
        s2 = np.var(rocks, ddof=1)
        sample_means.append(d_bar)
        sample_variances.append(s2)
        print(f"{i+1:>8} {d_bar:>12.4f} {s2:>14.6f}")

    mean_of_means = np.mean(sample_means)
    var_of_means = np.var(sample_means, ddof=1)
    print("-" * 36)
    print(f"{'Mean of sampling mean:':>30} {mean_of_means:.4f}")
    print(f"{'Variance of sampling mean:':>30} {var_of_means:.6f}")

    return np.array(sample_means), np.array(sample_variances)

def get_float_input(prompt, default):
    """
    Solicit a float from the user, using default if nothing entered.
    :param prompt: display string
    :param default: default value
    :return: float value
    """
    val = input(f"{prompt} [{default}]: ")
    return float(val) if val.strip() != "" else default

def main():
    """
    Main function for Exam 1, Problem 1 (SP2026).
    Simulates gravel sampling from a truncated log-normal distribution.
    Generates 11 samples of N=100 for two suppliers (A: 1"x1" screen, B: 7/8"x7/8" screen),
    reports sample statistics, and performs a one-sided t-test to determine if Supplier B
    has statistically significantly smaller gravel than Supplier A at alpha=0.05.
    """
    print("=" * 60)
    print("  Gravel Sampling Simulation & Statistical Hypothesis Test")
    print("=" * 60)

    # region solicit user input
    print("\nEnter distribution parameters (press Enter to use defaults):")
    mu    = get_float_input("  mu (mean of ln(D))", 0.0)
    sigma = get_float_input("  sigma (std dev of ln(D))", 0.1)
    # endregion

    # region Supplier A setup (1" x 1" screen)
    print("\n--- Supplier A: 1\" x 1\" screen ---")
    Dmax_A = 1.0   # inches
    Dmin_A = 0.875 # assume a lower bound slightly smaller than B's upper
    print(f"  Dmax = {Dmax_A}\", Dmin = {Dmin_A}\"")
    means_A, vars_A = run_simulation(mu, sigma, Dmin_A, Dmax_A)
    # endregion

    # region Supplier B setup (7/8" x 7/8" screen)
    print("\n--- Supplier B: 7/8\" x 7/8\" screen ---")
    Dmax_B = 0.875  # 7/8 inch
    Dmin_B = 0.75   # assume a lower bound
    print(f"  Dmax = {Dmax_B}\", Dmin = {Dmin_B}\"")
    means_B, vars_B = run_simulation(mu, sigma, Dmin_B, Dmax_B)
    # endregion

    # region statistical hypothesis test
    print("\n" + "=" * 60)
    print("  One-Sided t-Test: Does Supplier B have smaller gravel?")
    print("=" * 60)
    print("  H0: mu_A - mu_B <= 0  (B is NOT significantly smaller than A)")
    print("  H1: mu_A - mu_B > 0   (B IS significantly smaller than A)")
    print(f"  Significance level: alpha = 0.05")

    alpha = 0.05
    t_stat, t_crit, p_val, reject, xbar_A, xbar_B, s2_A, s2_B = one_sided_t_test(means_A, means_B, alpha)

    print(f"\n  Mean of sampling means - Supplier A: {xbar_A:.4f}\"")
    print(f"  Mean of sampling means - Supplier B: {xbar_B:.4f}\"")
    print(f"  Variance of sampling means - A: {s2_A:.6f}")
    print(f"  Variance of sampling means - B: {s2_B:.6f}")
    print(f"\n  t statistic  = {t_stat:.4f}")
    print(f"  t critical   = {t_crit:.4f}  (alpha={alpha}, one-sided)")
    print(f"  p-value      = {p_val:.4f}")

    if reject:
        print("\n  CONCLUSION: Reject H0.")
        print("  Supplier B's gravel IS statistically significantly smaller than Supplier A's")
        print("  at the 5% significance level.")
    else:
        print("\n  CONCLUSION: Fail to reject H0.")
        print("  There is NOT sufficient evidence that Supplier B's gravel is significantly")
        print("  smaller than Supplier A's at the 5% significance level.")
    print("=" * 60)
    # endregion

# endregion

# region function calls
if __name__ == "__main__":
    main()
# endregion
