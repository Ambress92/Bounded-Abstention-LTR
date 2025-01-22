import numpy as np
import pandas as pd
from tqdm import tqdm
from math import log
from scipy.stats import norm

def calculate_probabilities(s_i, s_j, theta, method ="BT"):
    #BT is bradley terry model, TM is thurstone moesteller model
    if method == "BT":
        # Calculate π_i and π_j
        pi_i = np.exp(s_i)
        pi_j = np.exp(s_j)
        # Compute each probability
        pi_i_ij = pi_i / (pi_i + theta * pi_j)
        pi_j_ij = pi_j / (theta * pi_i + pi_j)
        pi_0_ij = (pi_i * pi_j * (theta ** 2 - 1)) / ((pi_i + theta * pi_j) * (theta * pi_i + pi_j))
    elif method == "TM":
        epsilon = np.log(theta)
        pi_i_ij = norm.cdf((s_i - s_j - epsilon))
        pi_j_ij = norm.cdf((s_j - s_i - epsilon))
        pi_0_ij = norm.cdf(s_i-s_j + epsilon) - norm.cdf(s_i-s_j - epsilon)

    return pi_i_ij, pi_j_ij, pi_0_ij


def compute_RankNetloss(s_i, s_j, S_ij):
    l_value = 0.5 * (1 - S_ij) * (s_i - s_j) + np.log(1 + np.exp(-(s_i - s_j)))
    return l_value


def compute_conditional_risk(s_i, s_j, theta):
    pi_i_ij, pi_j_ij, pi_0_ij = calculate_probabilities(s_i, s_j, theta)
    risk = (pi_i_ij * compute_RankNetloss(s_i, s_j, 1) +
            pi_j_ij * compute_RankNetloss(s_i, s_j, -1) +
            pi_0_ij * compute_RankNetloss(s_i, s_j,
                                                                                                                                    0))
    return risk


def create_ranking_dataset(X, y, q_id, ranker, num_samples = None):
    if num_samples is None:
        num_samples = int(X.shape[0]* log(X.shape[0]))
    # Extract the last column as query indices
    unique_indices = np.unique(q_id)
    rows = []
    preds = ranker.predict(X)
    for idx in tqdm(unique_indices, desc="Processing query indices"):
        # Extract rows corresponding to the current query index
        rows_x = X[q_id == idx]
        rows_y = y[q_id == idx]
        n = rows_x.shape[0]
        if n < 2:
            continue  # Skip groups with less than 2 rows
        # Sample pairs with replacement
        sampled_pairs = np.random.choice(n, (num_samples, 2), replace=True)
        for i, j in sampled_pairs:
            if i == j:
                continue  # Skip identical rows

            # Get rows x and y
            v = rows_x[i].toarray().flatten()
            w = rows_x[j].toarray().flatten()
            v_y = rows_y[i]
            w_y = rows_y[j]
            v_preds = preds[i]
            w_preds = preds[j]
            pair_rank = 1 if v_y > w_y else -1 if w_y > v_y else 0
            # Construct the new row
            new_row = np.concatenate([
                v,  # x[0:-3]
                w,  # y[0:-3]
                [v_preds, w_preds, v_y, w_y, pair_rank, 0]])
            rows.append(new_row)
    return np.array(rows)
            #
            # # Construct the new row
            # new_row = np.concatenate([
            #     v[:-3],  # x[0:-3]
            #     w[:-3],  # y[0:-3]
            #     v[[-3], w[-3], v[-2], w[-2], 0]
            # ])
            #
            # # Append the new row to D2_rows
            # D1_rows.append(new_row)




# def create_D1(D1):
#     # Extract the last column as query indices
#     query_indices = D1[:, -1].toarray().flatten()
#
#     # Unique query indices
#     unique_indices = np.unique(query_indices)
#
#     # Initialize a list to collect rows for D2
#     D1_rows = []
#
#     # Loop through each unique index
#     for idx in tqdm(unique_indices, desc="Processing query indices"):
#         # Extract rows corresponding to the current query index
#         rows = D1[query_indices == idx]
#         n = rows.shape[0]
#
#         if n < 2:
#             continue  # Skip groups with less than 2 rows
#
#
#         # Sample pairs with replacement
#         sampled_pairs = np.random.choice(n, (num_samples, 2), replace=True)
#
#         for i, j in sampled_pairs:
#             if i == j:
#                 continue  # Skip identical rows
#
#             # Get rows x and y
#             x = rows[i].toarray().flatten()
#             y = rows[j].toarray().flatten()
#
#             # Construct the new row
#             new_row = np.concatenate([
#                 x[:-3],  # x[0:-3]
#                 y[:-3],  # y[0:-3]
#                 [x[-3], y[-3], x[-2], y[-2], 0]
#             ])
#
#             # Append the new row to D2_rows
#             D1_rows.append(new_row)
#
#     # Create the final D2 dataset as a dense matrix
#     D1 = np.array(D1_rows)
#     return D1