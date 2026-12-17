"""
===============================================================================
Class Weight Utilities

Author : Dhanush Rajkumar

Implements the class weighting strategy used in:

Almahaqeri et al.
"An optimized gradient boosting framework for IoT intrusion detection"

Formula

            N
wk = ----------------
      K × nk

where

N  = total training samples
K  = number of classes
nk = samples in class k

===============================================================================
"""

from collections import Counter
import pandas as pd


def compute_class_weights(y):
    """
    Compute balanced class weights.

    Parameters
    ----------
    y : array-like

    Returns
    -------
    dict
        {class_label: weight}
    """

    if isinstance(y, pd.Series):
        y = y.values

    counter = Counter(y)

    total = sum(counter.values())

    n_classes = len(counter)

    weights = {}

    for cls, count in sorted(counter.items()):

        weights[cls] = total / (n_classes * count)

    return weights


def print_class_weights(weights):
    """
    Pretty-print class weights.
    """

    print("\nClass Weights")
    print("-" * 35)

    for cls, weight in weights.items():
        print(f"{str(cls):<15} {weight:.6f}")

    print("-" * 35)


if __name__ == "__main__":

    example = [
        "Attack",
        "Attack",
        "Attack",
        "Attack",
        "Benign",
    ]

    weights = compute_class_weights(example)

    print_class_weights(weights)