import numpy as np
import pandas as pd
from tqdm import tqdm
from math import log
from scipy.stats import norm
import random
import itertools
from catboost import CatBoostRanker, Pool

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


def create_ranking_dataset(X, y, q_id, ranker, dataset="mslr"):

    # Extract the last column as query indices
    unique_indices = np.unique(q_id)
    rows = []
    for idx in tqdm(unique_indices, desc="Processing query indices"):
        # Extract rows corresponding to the current query index
        rows_x = X[q_id == idx]
        rows_y = y[q_id == idx]
        if type(ranker) == CatBoostRanker:
            test_pool = Pool(rows_x, group_id=q_id[q_id == idx])
            preds = ranker.predict(test_pool)
        else:
            preds = ranker.predict(rows_x)
        n = rows_x.shape[0]
        num_samples = int(n* log(n))
        if n < 2:
            continue  # Skip groups with less than 2 rows
        # Sample pairs with replacement
        np.random.seed(42)
        random.seed(42)
        if dataset in ["mslr", "mslr30k", "istella", "yahoo"]:
            sampled_pairs = np.random.choice(n, (num_samples, 2), replace=True)
        else:
            sampled_pairs = np.array(list(itertools.combinations(range(n), 2)))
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


def create_ranking_dataset_classifier(X, y, q_id, dataset="mslr"):

    # Extract the last column as query indices
    unique_indices = np.unique(q_id)
    rows = []
    for idx in tqdm(unique_indices, desc="Processing query indices"):
        # Extract rows corresponding to the current query index
        rows_x = X[q_id == idx]
        rows_y = y[q_id == idx]
        n = rows_x.shape[0]
        num_samples = int(n* log(n))
        if n < 2:
            continue  # Skip groups with less than 2 rows
        # Sample pairs with replacement
        np.random.seed(42)
        random.seed(42)
        if dataset in ["mslr", "mslr30k", "istella", "yahoo"]:
            sampled_pairs = np.random.choice(n, (num_samples, 2), replace=True)
        else:
            sampled_pairs = np.array(list(itertools.combinations(range(n), 2)))
        for i, j in sampled_pairs:
            if i == j:
                continue  # Skip identical rows
            # Get rows x and y
            v = rows_x[i].toarray().flatten()
            w = rows_x[j].toarray().flatten()
            v_y = rows_y[i]
            w_y = rows_y[j]
            pair_rank = 1 if v_y > w_y else -1 if w_y > v_y else 0
            # Construct the new row
            new_row = np.concatenate([
                v,  # x[0:-3]
                w,  # y[0:-3]
                [0, 0, v_y, w_y, pair_rank, 0]])
            rows.append(new_row)
    return np.array(rows)



def create_ranking_dataset_with_indices(X, y, q_id, ranker, dataset="mslr"):
    # Extract the last column as query indices
    unique_indices = np.unique(q_id)
    rows = []
    original_indices_info = []  # To store the original indices and q_id

    for idx in tqdm(unique_indices, desc="Processing query indices"):
        # Extract rows corresponding to the current query index
        query_mask = (q_id == idx)  # Mask for rows with the current query ID
        rows_x = X[query_mask]
        rows_y = y[query_mask]
        original_indices = np.where(query_mask)[0]  # Original indices in X

        #test_pool = Pool(rows_x, group_id = q_id[q_id == idx]) #for catboost
        #preds = ranker.predict(test_pool)
        if type(ranker) == CatBoostRanker:
            test_pool = Pool(rows_x, group_id=q_id[q_id == idx])
            preds = ranker.predict(test_pool)
        else:
            preds = ranker.predict(rows_x)
        n = rows_x.shape[0]
        num_samples = int(n * log(n))
        if n < 2:
            continue  # Skip groups with less than 2 rows

        # Sample pairs with replacement
        np.random.seed(42)
        random.seed(42)
        if dataset in ["mslr", "mslr30k", "yahoo"]:
            sampled_pairs = np.random.choice(n, (num_samples, 2), replace=True)
        else:
            sampled_pairs = np.array(list(itertools.combinations(range(n), 2)))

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

            # Store original indices and q_id
            original_indices_info.append((original_indices[i], original_indices[j]))

    return np.array(rows), np.array(original_indices_info)
