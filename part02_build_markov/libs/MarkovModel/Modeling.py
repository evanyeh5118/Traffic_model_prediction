import numpy as np
from typing import Dict, List, Tuple, Union
import math

def softmax(x):
    e_x = np.exp(x - np.max(x))  # for numerical stability
    return e_x / np.sum(e_x)

def compute_context_aware_transition_matrix(trafficSource, classDistribu_predicted, lenWindow, alpha=1e-20):
    P = np.zeros((lenWindow + 1, lenWindow + 1))
    traffic_count = np.zeros((lenWindow + 1, 1))

    for i in range(trafficSource.shape[0] - 1):
        traffic = int(trafficSource[i, 0])
        P[traffic] += softmax(classDistribu_predicted[i, :])
        traffic_count[traffic] += 1

    for i in range(lenWindow + 1):
        P[i, :] /= (traffic_count[i] + 1)

    P = P + alpha
    P = P / P.sum(axis=1, keepdims=True)

    return P, traffic_count

def compute_transition_matrix(x_t_minus_1, x_t, lenWindow, alpha=1e-20):
    L = lenWindow + 1
    x_t_minus_1 = x_t_minus_1.astype(int)
    x_t = x_t.astype(int)
    P = np.zeros((L , L ))

    for i, j in zip(x_t_minus_1, x_t):
        P[i, j] += 1

    # Normalize rows to get probabilities
    row_sums = P.sum(axis=1, keepdims=True)
    with np.errstate(divide='ignore', invalid='ignore'):
        P = np.divide(P, row_sums, where=row_sums != 0)  # avoid division by zero

    P = P + alpha
    P = P / P.sum(axis=1, keepdims=True)

    return P

def compute_log_likelihood_and_perplexity(M, x_test0, x_test1, N=10):
    x_test0 = x_test0.astype(int)
    x_test1 = x_test1.astype(int)

    #M_smooth = M + alpha
    #M_smooth = M_smooth / M_smooth.sum(axis=1, keepdims=True)

    transitions = list(zip(x_test0, x_test1))
    chunks = np.array_split(transitions, N)

    loglike_list = []
    perplexity_list = []

    for chunk in chunks:
        log_likelihood = 0.0
        for i, j in chunk:
            prob = max(M[i, j], 1e-12)
            log_likelihood += np.log(prob)
        perplexity = np.exp(-log_likelihood / len(chunk))

        loglike_list.append(log_likelihood)
        perplexity_list.append(perplexity)

    return loglike_list, perplexity_list

# ----------  1.  Optimal thresholds ----------
def optimal_threshold_binning_uniform_arr(
    pmf: np.ndarray, K: int
    ) -> np.ndarray:
        def _entropy(p: float) -> float:
            """Shannon entropy of a single probability."""
            return -p * math.log2(p) if p > 0 else 0.0
        """
        Partition the ordered support {0,…,N-1} into K contiguous, non-empty bins
        that maximise H(Y).  Returns the threshold *indices*
        [0, t1, …, t_{K-1}, N].

        Parameters
        ----------
        pmf : np.ndarray, shape (N,)
            Probability mass function of X.  Must sum to 1.
        K   : int
            Number of desired bins (K  ≤  N).

        Returns
        -------
        np.ndarray, shape (K+1,)
            Strictly increasing threshold indices.
            Bin i contains indices  thresholds[i] … thresholds[i+1]-1  (Python slice).
        """
        N = len(pmf)
        if not (1 <= K <= N):
            raise ValueError("K must satisfy 1 ≤ K ≤ N.")

        # Cumulative sums for O(1) range-probability queries.
        cumsum = np.cumsum(np.concatenate(([0.0], pmf)))  # length N+1

        def group_entropy(i: int, j: int) -> float:
            """Entropy of the mass contained in slice [i:j)."""
            return _entropy(cumsum[j] - cumsum[i])

        # DP tables
        dp = np.full((N + 1, K + 1), -np.inf)
        back = np.full((N + 1, K + 1), -1, dtype=int)
        dp[0, 0] = 0.0

        # Forward DP
        for i in range(1, N + 1):                      # prefix length
            for k in range(1, min(K, i) + 1):          # #bins used
                # try every previous cut-point j
                for j in range(k - 1, i):
                    cand = dp[j, k - 1] + group_entropy(j, i)
                    if cand > dp[i, k]:
                        dp[i, k] = cand
                        back[i, k] = j

        # Back-track optimal cuts
        cuts: List[int] = []
        i, k = N, K
        while k > 0:
            j = back[i, k]
            if j <= 0:        # j == 0 means the cut is at the very start;
                break         # we already add 0 below, so skip duplicates
            cuts.append(j)
            i, k = j, k - 1

        thresholds = np.array([0] + sorted(cuts) + [N], dtype=int)
        if thresholds.size != K + 1 or not np.all(np.diff(thresholds) > 0):
            raise RuntimeError("Failed to find a valid set of thresholds.")
        return thresholds

def assign_groups(arr, thresholds):
    group_arr = np.zeros_like(arr)
    for i, thres in enumerate(thresholds):
        group_arr[arr > thres] = i + 1

    return group_arr



