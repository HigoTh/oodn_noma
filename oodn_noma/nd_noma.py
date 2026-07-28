"""
Module: oodn_noma.py
Implements an uplink Non-Orthogonal Multiple Access (NOMA) system simulation.
Includes functions for signal generation, statistical verification,
and error performance evaluation (both simulation and analytical).
"""

import os
import sys

file_dir = os.path.dirname(__file__)
sys.path.append(file_dir)

import numpy as np
from scipy.special import gamma, gammainc, gammaincc, iv, loggamma
from scipy.special import binom
from scipy.special import erf
import scipy.special as sp

import matplotlib.pyplot as plt
import math
import mpmath as mp
from itertools import product
import sympy
import re

# Limits for numerical stability
MAX_NUM_SUMS = 160
MAX_NUM_MC_SAMPLES = 100000


def q_function(x: float) -> float:
    """
    Q-function (tail probability of the standard normal distribution).

    Args:
        x (float): Input value.

    Returns:
        float: Q(x) = 0.5 * erfc(x / sqrt(2)).
    """
    return 0.5 * math.erfc(x / math.sqrt(2))


def cdf_weighted_chi2_stable(z, a, b, k, tol=1e-12, max_terms=100000):
    """
    Cumulative distribution function (CDF) of a weighted sum of two chi-squared
    random variables: Y = a * X1 + b * X2, where X1, X2 are independent chi-squared
    with k degrees of freedom each (i.e., sum of squares of 2k Gaussians?).

    The CDF is computed using an infinite series representation, with logarithmic
    calculations to avoid overflow/underflow.

    Args:
        z (float): Quantile (z >= 0).
        a (float): Weight for first chi-squared variable.
        b (float): Weight for second chi-squared variable.
        k (float): Degrees of freedom (can be non-integer).
        tol (float): Relative tolerance for stopping the series.
        max_terms (int): Maximum number of terms in the series.

    Returns:
        float: P(Y <= z).
    """
    if z <= 0.0:
        return 0.0

    if a == b:
        return sp.gammainc(k, z / (2.0 * a))

    # Auxiliary parameters
    alpha = abs(a - b) / (2.0 * (a + b))
    beta = (a + b) / (4.0 * a * b)

    # Constant term C expressed in log-domain for stability
    log_base = np.log(2.0) + 0.5 * np.log(a * b) - np.log(a + b)
    log_C = sp.gammaln((k + 1.0) / 2.0) - sp.gammaln(k) + k * log_base

    total = 0.0
    log_alpha2 = 2.0 * np.log(alpha)

    for m in range(max_terms):
        s = 2.0 * m + k

        # Regularized lower incomplete gamma: P(s, beta*z) = gamma(s, beta*z)/gamma(s)
        p = sp.gammainc(s, beta * z)
        if p == 0.0:
            if m > 0:
                break
            continue

        # Term: alpha^(2m) * gamma(s) / (m! * gamma(m + (k+1)/2)) * p
        # Compute its logarithm to avoid underflow/overflow
        log_num = m * log_alpha2 + sp.gammaln(s)
        log_denom = sp.gammaln(m + 1.0) + sp.gammaln(m + (k + 1.0) / 2.0)
        log_coeff = log_num - log_denom
        log_full_term = log_coeff + log_C
        term = np.exp(log_full_term) * p

        if np.isnan(term):
            break

        total += term

        # Stopping criterion based on relative contribution
        if total > 0.0 and (term / total) < tol:
            break

    return total


class Uplink:
    """
    Represents an uplink NOMA scenario with two users.

    Attributes:
        num_samples (int): Number of samples (time/frequency resources).
        num_symbols (int): Number of transmitted symbols.
        tx_power (float): Total transmit power.
        alpha_1 (float): Asymmetry parameter for user 1 (mean/variance ratio).
        alpha_2 (float): Asymmetry parameter for user 2.
        awgn_var (float): Noise variance per real dimension.

    Derived parameters (computed in __init__):
        u1_var, u2_var: Variances of user symbols.
        u1_mean, u2_mean: Means of user symbols (depends on bit value).
    """

    # Fixed fading coefficients (used when fading_flag=False)
    FIXED_FADING_COEFF_1 = (1 + 1j * 1) / np.sqrt(2)
    FIXED_FADING_COEFF_2 = (1.0 + 1j * 1.0) / np.sqrt(2)

    def __init__(self,
                 num_samples: int,
                 num_symbols: int,
                 tx_power: float,
                 alpha_1: float,
                 alpha_2: float,
                 awgn_var: float):
        """
        Initializes the Uplink system parameters.

        Args:
            num_samples: Number of samples per symbol.
            num_symbols: Number of symbols per transmission.
            tx_power: Total transmit power.
            alpha_1: Asymmetry parameter for user 1.
            alpha_2: Asymmetry parameter for user 2.
            awgn_var: Variance of the additive white Gaussian noise (per real dim).
        """
        self.num_samples = num_samples
        self.num_symbols = num_symbols
        self.tx_power = tx_power
        self.alpha_1 = alpha_1
        self.alpha_2 = alpha_2
        self.u1_var = (2.0 * tx_power) / (1 + alpha_1)
        self.u2_var = (2.0 * tx_power) / (1 + alpha_2)
        self.u1_mean = np.sqrt((2.0 * alpha_1 * tx_power) / (1 + alpha_1))
        self.u2_mean = np.sqrt((2.0 * alpha_2 * tx_power) / (1 + alpha_2))
        self.awgn_var = awgn_var

    def _compute_fading_channels(self, fading_flag: bool):
        """
        Returns fading coefficients for the two users.

        Args:
            fading_flag (bool): If False, returns fixed deterministic values;
                                if True, would generate random fading (not implemented).

        Returns:
            tuple: (h1, h2) each of shape (1, num_symbols).
        """
        if not fading_flag:
            h1 = np.ones([1, self.num_symbols]) * self.FIXED_FADING_COEFF_1
            h2 = np.ones([1, self.num_symbols]) * self.FIXED_FADING_COEFF_2
            return h1, h2
        # (Fading flag True not implemented)
        return None, None

    def _user_1_signal(self, bit_stream: np.ndarray):
        """
        Generates the transmitted signal for user 1.

        The signal is: s1 = (mean + noise) * bit, where bit ∈ {0,1}.
        If bit=0, s1=0; if bit=1, s1 ~ N(mean, var).

        Args:
            bit_stream (np.ndarray): Binary stream of shape (1, num_symbols).

        Returns:
            np.ndarray: s1 matrix of shape (num_samples, num_symbols).
        """
        sg = np.random.normal(self.u1_mean, np.sqrt(self.u1_var),
                              size=(self.num_samples, self.num_symbols))
        s1 = sg * bit_stream
        return s1

    def _user_2_signal(self, bit_stream: np.ndarray):
        """
        Generates the transmitted signal for user 2.

        The signal is: s2 = ( -mean + noise) * (1 - bit), where bit ∈ {0,1}.
        If bit=1, s2=0; if bit=0, s2 ~ N(-mean, var).

        Args:
            bit_stream (np.ndarray): Binary stream of shape (1, num_symbols).

        Returns:
            np.ndarray: s2 matrix of shape (num_samples, num_symbols).
        """
        sg = np.random.normal(-self.u2_mean, np.sqrt(self.u2_var),
                              size=(self.num_samples, self.num_symbols))
        s2 = sg * (1 - bit_stream)
        return s2

    def _compute_rec_signal(self,
                            u1_bit_stream: np.ndarray,
                            u2_bit_stream: np.ndarray,
                            h1_fading: np.ndarray,
                            h2_fading: np.ndarray):
        """
        Generates the received signal and returns the transmitted signals as well.

        Args:
            u1_bit_stream: Bits for user 1.
            u2_bit_stream: Bits for user 2.
            h1_fading: Fading coefficients for user 1.
            h2_fading: Fading coefficients for user 2.

        Returns:
            tuple: (s1, s2, y) where s1, s2 are the transmitted signals,
                   and y is the received signal (complex).
        """
        h1, h2 = h1_fading, h2_fading

        s1 = self._user_1_signal(u1_bit_stream)
        s2 = self._user_2_signal(u2_bit_stream)

        # Generate complex AWGN
        wr = np.random.normal(0, np.sqrt(self.awgn_var / 2),
                              size=(self.num_samples, self.num_symbols))
        wi = np.random.normal(0, np.sqrt(self.awgn_var / 2),
                              size=(self.num_samples, self.num_symbols))
        w = wr + 1j * wi

        # Received signal
        y = s1 * h1.reshape(1, self.num_symbols) + s2 * h2.reshape(1, self.num_symbols) + w

        return s1, s2, y

    def gen_signals(self, fading_flag=False):
        """
        Generates a random set of signals for both users and the received signal.

        Args:
            fading_flag (bool): If False, uses fixed fading.

        Returns:
            tuple: (s1, s2, y) as in _compute_rec_signal.
        """
        u1_bit_stream = np.random.randint(0, 2, size=(1, self.num_symbols))
        u2_bit_stream = np.random.randint(0, 2, size=(1, self.num_symbols))
        h1, h2 = self._compute_fading_channels(fading_flag=fading_flag)
        s1, s2, y = self._compute_rec_signal(u1_bit_stream, u2_bit_stream, h1, h2)
        return s1, s2, y

    def check_signal_stats(self):
        """
        Computes and prints theoretical vs simulated statistics of the generated
        signals (s1, s2, y, and the decision variable D). Used for validation.
        """
        # Unpack parameters
        a1, a2 = self.alpha_1, self.alpha_2
        pt = self.tx_power
        gamma_t = pt / self.awgn_var
        N = self.num_samples
        n_sym = self.num_symbols

        # Auxiliary factors
        k1 = np.sqrt(a1 / (1 + a1))
        k2 = np.sqrt(a2 / (1 + a2))
        z1 = 4 / (1 + a1)
        z2 = 4 / (1 + a2)
        x1 = (2 + a1) / (1 + a1)
        x2 = (2 + a2) / (1 + a2)

        # Simulate signals (no fading)
        h1, h2 = self._compute_fading_channels(fading_flag=False)
        u1_bit_stream = np.random.randint(0, 2, size=(1, n_sym))
        u2_bit_stream = np.random.randint(0, 2, size=(1, n_sym))
        s1, s2, y = self._compute_rec_signal(u1_bit_stream, u2_bit_stream, h1, h2)

        # ----- S1 statistics -----
        s1_mean_th = self.u1_mean / 2
        s1_var_th = 0.25 * self.u1_mean**2 + 0.5 * self.u1_var
        s1_power_th = 0.5 * self.u1_mean**2 + 0.5 * self.u1_var
        print(f"S1 mean - Th: {s1_mean_th}, Sim: {np.mean(s1)}")
        print(f"S1 var - Th: {s1_var_th}, Sim: {np.var(s1)}")
        print(f"S1 power - Th: {s1_power_th}, Sim: {np.mean(s1**2)}")

        # ----- S2 statistics -----
        s2_mean_th = -self.u2_mean / 2
        s2_var_th = 0.25 * self.u2_mean**2 + 0.5 * self.u2_var
        s2_power_th = 0.5 * self.u2_mean**2 + 0.5 * self.u2_var
        print(f"S2 mean - Th: {s2_mean_th}, Sim: {np.mean(s2)}")
        print(f"S2 var - Th: {s2_var_th}, Sim: {np.var(s2)}")
        print(f"S2 power - Th: {s2_power_th}, Sim: {np.mean(s2**2)}")

        # Fixed fading coefficients
        h1_fixed = self.FIXED_FADING_COEFF_1
        h2_fixed = self.FIXED_FADING_COEFF_2
        h1_abs2 = np.abs(h1_fixed)**2
        h2_abs2 = np.abs(h2_fixed)**2
        re_h1h2 = np.real(h1_fixed * np.conj(h2_fixed))

        # ----- Received signal y statistics -----
        y_power_th = (0.5 * (self.u1_var + self.u1_mean**2) * h1_abs2 +
                      0.5 * (self.u2_var + self.u2_mean**2) * h2_abs2 -
                      0.5 * self.u1_mean * self.u2_mean * re_h1h2 +
                      self.awgn_var)
        y_power_sim = np.mean(np.abs(y)**2)
        print(f"Signal power - Th: {y_power_th}, Sim: {y_power_sim}")

        y_var_th = (0.25 * h1_abs2 * (2 * self.u1_var + self.u1_mean**2) +
                    0.25 * h2_abs2 * (2 * self.u2_var + self.u2_mean**2) +
                    self.awgn_var)
        y_var_sim = np.var(y)
        print(f"Signal variance - Th: {y_var_th}, Sim: {y_var_sim}")

        y_rms_th = 0.25 * (h1_abs2 * self.u1_mean**2 +
                           h2_abs2 * self.u2_mean**2 -
                           2 * self.u1_mean * self.u2_mean * re_h1h2)
        y_rms_sim = np.abs(np.mean(y))**2
        print(f"Signal RMS - Th: {y_rms_th}, Sim: {y_rms_sim}")

        # ----- D random variable (real part of mean_y * conj(h1)) -----
        mean_y = np.mean(y, axis=0, keepdims=True)   # shape (1, n_sym)
        d = np.real(mean_y * np.conj(h1_fixed)).flatten()  # shape (n_sym,)

        d0 = d[u1_bit_stream.flatten() == 0]
        d1 = d[u1_bit_stream.flatten() == 1]

        # D0 statistics (b1 = 0)
        d0_mean_th = -0.5 * self.u2_mean * re_h1h2
        d0_var_th = (pt / N) * (0.5 * re_h1h2**2 * x2 + 0.5 * h1_abs2 / gamma_t)
        print(f"D0 mean - Th: {d0_mean_th}, Sim: {np.mean(d0)}")
        print(f"D0 var - Th: {d0_var_th}, Sim: {np.var(d0)}")

        # D1 statistics (b1 = 1)
        d1_mean_th = self.u1_mean * h1_abs2 - 0.5 * self.u2_mean * re_h1h2
        d1_var_th = (pt / N) * (0.5 * h1_abs2**2 * z1 +
                                0.5 * re_h1h2**2 * x2 +
                                0.5 * h1_abs2 / gamma_t)
        print(f"D1 mean - Th: {d1_mean_th}, Sim: {np.mean(d1)}")
        print(f"D1 var - Th: {d1_var_th}, Sim: {np.var(d1)}")

    def _m_D(self, b1: int, b2: int, h1: complex, h2: complex) -> float:
        """
        Computes the mean of the decision variable D = Re{ mean_y * conj(h1) }
        conditioned on the transmitted bits (b1, b2).

        Args:
            b1: Bit of user 1 (0 or 1).
            b2: Bit of user 2 (0 or 1).
            h1: Fading coefficient of user 1.
            h2: Fading coefficient of user 2.

        Returns:
            float: Conditional mean E[D | b1, b2].
        """
        if b1 not in (0, 1) or b2 not in (0, 1):
            raise ValueError("b1 and b2 must be 0 or 1")

        m1 = self.u1_mean
        m2 = self.u2_mean
        abs_h1_sq = abs(h1) ** 2
        re_h1h2 = (h1.conjugate() * h2).real

        if b1 == 0 and b2 == 0:
            return -re_h1h2 * m2
        elif b1 == 0 and b2 == 1:
            return 0.0
        elif b1 == 1 and b2 == 0:
            return abs_h1_sq * m1 - re_h1h2 * m2
        else:  # b1 == 1 and b2 == 1
            return abs_h1_sq * m1

    def _sigma_D_squared(self,
                         b1: int,
                         b2: int,
                         h1: complex,
                         h2: complex,
                         N: float) -> float:
        """
        Computes the variance of the decision variable D = Re{ mean_y * conj(h1) }
        conditioned on the transmitted bits (b1, b2).

        Args:
            b1: Bit of user 1 (0 or 1).
            b2: Bit of user 2 (0 or 1).
            h1: Fading coefficient of user 1.
            h2: Fading coefficient of user 2.
            N: Number of samples (used in averaging).

        Returns:
            float: Conditional variance Var[D | b1, b2].
        """
        if b1 not in (0, 1) or b2 not in (0, 1):
            raise ValueError("b1 and b2 must be 0 or 1")

        sigma1_sq = self.u1_var
        sigma2_sq = self.u2_var
        sigma_w_sq = self.awgn_var
        abs_h1_sq = abs(h1) ** 2
        re_h1h2 = (h1.conjugate() * h2).real
        re_h1h2_sq = re_h1h2 ** 2
        h1_w_term = abs_h1_sq * (sigma_w_sq / 2.0)

        if b1 == 0 and b2 == 0:
            return (re_h1h2_sq * sigma2_sq + h1_w_term) / N
        elif b1 == 0 and b2 == 1:
            return h1_w_term / N
        elif b1 == 1 and b2 == 0:
            return (re_h1h2_sq * sigma2_sq + abs_h1_sq * (sigma1_sq + sigma_w_sq / 2.0)) / N
        else:
            return (abs_h1_sq * (sigma1_sq + sigma_w_sq / 2.0)) / N

    def Fz(self,
           z: float,
           b1: int,
           b2: int,
           h1: complex,
           h2: complex,
           N: int,
           tol=1e-7,
           max_iter=1000):
        """
        Computes the CDF of the sample variance (or related quadratic form) used
        for user 2 detection. Specifically, it computes P( V <= z ) where V is
        a weighted sum of chi-squared variables.

        Args:
            z: Threshold value.
            b1: Bit of user 1.
            b2: Bit of user 2.
            h1: Fading coefficient user 1.
            h2: Fading coefficient user 2.
            N: Number of samples.
            tol: Tolerance for the series expansion.
            max_iter: Maximum terms for series.

        Returns:
            float: CDF value.
        """
        if b1 not in (0, 1) or b2 not in (0, 1):
            raise ValueError("b1 and b2 must be 0 or 1")

        sigma1 = self.u1_var * b1
        sigma2 = self.u2_var * (1 - b2)
        sigma_awgn = self.awgn_var

        # Elements of the covariance matrix (real and imaginary parts)
        k11 = (h1.real)**2 * sigma1 + (h2.real)**2 * sigma2 + sigma_awgn / 2
        k22 = (h1.imag)**2 * sigma1 + (h2.imag)**2 * sigma2 + sigma_awgn / 2
        k = h1.real * h1.imag * sigma1 + h2.real * h2.imag * sigma2
        tr_k = k11 + k22
        det_k = k11 * k22 - k**2

        # Eigenvalues of the covariance matrix
        lmb1 = 0.5 * tr_k * (1 + np.sqrt(1 - 4 * det_k / (tr_k**2)))
        lmb2 = 0.5 * tr_k * (1 - np.sqrt(1 - 4 * det_k / (tr_k**2)))

        a = lmb1 / (N - 1)
        b = lmb2 / (N - 1)
        k = N - 1

        return cdf_weighted_chi2_stable(z, a, b, k)

    def error_performance(self, num_steps: int = 1, fading_flag=False, sim_flag=True, xk=1.0):
        """
        Evaluates the error performance for both users via simulation and/or
        analytical formulas (no fading only).

        Args:
            num_steps (int): Number of independent simulation runs.
            fading_flag (bool): If True, fading is used (not implemented for simulation).
            sim_flag (bool): If True, runs Monte Carlo simulation.
            xk (float): Scaling factor for user 2 detection threshold.

        Returns:
            tuple: (u1_error_rate, u1_error_prob, u2_error_rate, u2_error_prob)
                   where error_rate is simulated and error_prob is analytical.
        """
        a1, a2 = self.alpha_1, self.alpha_2
        pt = self.tx_power
        gamma_t = pt / self.awgn_var

        u1_num_errors = 0
        u2_num_errors = 0

        if sim_flag:
            for i in np.arange(0, num_steps):
                u1_bit_stream = np.random.randint(0, 2, size=(1, self.num_symbols))
                u2_bit_stream = np.random.randint(0, 2, size=(1, self.num_symbols))
                h1, h2 = self._compute_fading_channels(fading_flag=fading_flag)
                _, _, y = self._compute_rec_signal(u1_bit_stream, u2_bit_stream, h1, h2)

                mean_y = np.mean(y, axis=0, keepdims=True)

                # User-1 detection: compare |mean_y|^2 with |mean_y - h1*u1_mean|^2
                u1_ref = h1 * self.u1_mean
                u1_dec_bits = np.ones(mean_y.shape)
                u1_dec_bits[np.abs(mean_y)**2 <= np.abs(mean_y - u1_ref)**2] = 0
                u1_dec_bits[np.abs(mean_y)**2 > np.abs(mean_y - u1_ref)**2] = 1
                u1_num_errors += np.sum(u1_bit_stream != u1_dec_bits)

                # User-2 detection: compare sample variance to threshold
                var_y = np.var(y, axis=0, keepdims=True, ddof=1)
                u2_ref = (self.u1_var * self.u2_var) / (abs(self.u1_var - self.u2_var)) * np.log(self.u2_var / self.u1_var) * xk
                u2_dec_bits = np.zeros(var_y.shape)
                u2_dec_bits[var_y > u2_ref] = 0
                u2_dec_bits[var_y <= u2_ref] = 1
                u2_num_errors += np.sum(u2_bit_stream != u2_dec_bits)

        u1_error_rate = u1_num_errors / (num_steps * self.num_symbols) if sim_flag else 0.0
        u2_error_rate = u2_num_errors / (num_steps * self.num_symbols) if sim_flag else 0.0

        u1_error_prob = 0.0
        u2_error_prob = 0.0

        if not fading_flag:
            h1_fixed = self.FIXED_FADING_COEFF_1
            h2_fixed = self.FIXED_FADING_COEFF_2

            u2_ref = (self.u1_var * self.u2_var) / (abs(self.u1_var - self.u2_var)) * np.log(self.u2_var / self.u1_var) * xk
            u1_ref = h1_fixed * self.u1_mean

            # Analytical error probability for user 1 (using Gaussian approximation for D)
            p_ref = 0.5 * self.u1_mean * abs(h1_fixed) ** 2
            md_00 = self._m_D(0, 0, h1_fixed, h2_fixed)
            md_01 = self._m_D(0, 1, h1_fixed, h2_fixed)
            md_10 = self._m_D(1, 0, h1_fixed, h2_fixed)
            md_11 = self._m_D(1, 1, h1_fixed, h2_fixed)

            s_00 = np.sqrt(self._sigma_D_squared(0, 0, h1_fixed, h2_fixed, self.num_samples))
            s_01 = np.sqrt(self._sigma_D_squared(0, 1, h1_fixed, h2_fixed, self.num_samples))
            s_10 = np.sqrt(self._sigma_D_squared(1, 0, h1_fixed, h2_fixed, self.num_samples))
            s_11 = np.sqrt(self._sigma_D_squared(1, 1, h1_fixed, h2_fixed, self.num_samples))

            u1_error_prob = 0.25 * (q_function((p_ref - md_00) / s_00) +
                                    q_function((p_ref - md_01) / s_01) +
                                    q_function((md_10 - p_ref) / s_10) +
                                    q_function((md_11 - p_ref) / s_11))

            # Analytical error probability for user 2 (using Fz CDF)
            f_10 = self.Fz(u2_ref, 1, 0, h1_fixed, h2_fixed, self.num_samples)
            f_00 = self.Fz(u2_ref, 0, 0, h1_fixed, h2_fixed, self.num_samples)
            f_11 = 1 - self.Fz(u2_ref, 1, 1, h1_fixed, h2_fixed, self.num_samples)
            f_01 = 1 - self.Fz(u2_ref, 0, 1, h1_fixed, h2_fixed, self.num_samples)

            u2_error_prob = 0.25 * (f_00 + f_01 + f_10 + f_11)

        return u1_error_rate, u1_error_prob, u2_error_rate, u2_error_prob