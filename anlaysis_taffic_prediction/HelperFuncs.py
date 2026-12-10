import re
import torch.nn as nn
import torch
import numpy as np

def encode_float_filename(number: float) -> str:
    """
    Encodes a float into a filename-safe string by combining zero-padding and scientific notation.
    - If number is between 0.01 and 9999, use fixed-point format with zero-padding.
    - Otherwise, use scientific notation with a safe separator.
    """
    if 1 <= abs(number) < 0.1:
        formatted = f"{number:08.2f}".replace('.', '_')  # Zero-padding, 2 decimal places
    else:
        formatted = f"{number:.2e}".replace('.', '_').replace('+', '')  # Scientific notation
    
    return f"{formatted}.txt"

def decode_float_filename(filename: str) -> float:
    """
    Decodes a filename back into a float by identifying the encoding method used.
    - Detects scientific notation and fixed-point encoding.
    """
    match = re.search(r"([0-9eE_\-]+)\.txt", filename)
    if not match:
        raise ValueError("Invalid filename format")

    encoded_number = match.group(1)
    
    # Check if it's scientific notation (contains 'e' or 'E')
    if 'e' in encoded_number or 'E' in encoded_number:
        decoded = float(encoded_number.replace('_', '.'))
    else:
        decoded = float(encoded_number.replace('_', '.'))  # Convert back to float
    
    return decoded

def quadratic_weighted_kappa(y_true, y_pred, num_classes):
    """
    Calculate the Quadratic Weighted Kappa (QWK) between two ordinal series.
    
    Args:
        y_true (np.array): Ground truth class labels (shape: [n_samples]).
        y_pred (np.array): Predicted class labels (shape: [n_samples]).
        num_classes (int): Number of possible classes (N).
        
    Returns:
        float: Quadratic Weighted Kappa (QWK) score.
    """
    # Clip predictions and true values to valid class range
    y_true = np.clip(y_true, 0, num_classes - 1)
    y_pred = np.clip(y_pred, 0, num_classes - 1)
    # Initialize the confusion matrix
    conf_matrix = np.zeros((num_classes, num_classes), dtype=np.float32)

    # Populate the confusion matrix
    for t, p in zip(y_true, y_pred):
        conf_matrix[t, p] += 1

    # Calculate the weights for QWK (quadratic weights)
    weights = np.zeros((num_classes, num_classes), dtype=np.float32)
    for i in range(num_classes):
        for j in range(num_classes):
            weights[i, j] = ((i - j) ** 2) / ((num_classes - 1) ** 2)

    # Expected distribution (outer product of true and predicted marginals)
    row_marginals = np.sum(conf_matrix, axis=1)
    col_marginals = np.sum(conf_matrix, axis=0)
    expected = np.outer(row_marginals, col_marginals) / np.sum(conf_matrix)

    # Calculate QWK
    observed = conf_matrix / np.sum(conf_matrix)
    expected = expected / np.sum(expected)
    qwk = 1 - (np.sum(weights * observed) / np.sum(weights * expected))

    return qwk


import numpy as np
from scipy.signal import correlate, find_peaks
from dtw import dtw
from scipy.spatial.distance import euclidean

def compute_discrete_delay(ts1, ts2, method="cross_correlation"):
    """
    Computes the delay between two discrete time-series data using different methods.

    Parameters:
        ts1 (array-like): First time series.
        ts2 (array-like): Second time series (assumed to be a delayed version of ts1).
        method (str): Method to compute delay ("cross_correlation", "dtw", "peak").

    Returns:
        int: Estimated delay in number of steps.
    """

    if method == "cross_correlation":
        # Compute cross-correlation
        correlation = correlate(ts2 - np.mean(ts2), ts1 - np.mean(ts1), mode='full')
        lags = np.arange(-len(ts1) + 1, len(ts1))

        # Find lag with maximum correlation
        best_lag = lags[np.argmax(correlation)]
        return int(best_lag)

    elif method == "dtw":
        # Compute DTW distance and path
        distance, path = dtw(ts1, ts2, dist=euclidean)

        # Estimate delay as average path lag (rounded to nearest integer)
        dtw_delay = int(round(np.mean([p[0] - p[1] for p in path])))
        return dtw_delay

    elif method == "peak":
        # Find peaks
        peaks_1, _ = find_peaks(ts1)
        peaks_2, _ = find_peaks(ts2)

        if len(peaks_1) == 0 or len(peaks_2) == 0:
            raise ValueError("No peaks detected in one or both time series.")

        # Compute mean peak difference (rounded to nearest integer)
        peak_delay = int(round(np.mean(peaks_1 - peaks_2)))
        return peak_delay

    else:
        raise ValueError("Invalid method. Choose from 'cross_correlation', 'dtw', or 'peak'.")
