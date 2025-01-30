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
        if dataset == "mslr":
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



'''
def compute_avg_ndcg(y_true, y_pred, qid_test, k=30):
    """
    Computes the average NDCG across queries.
    y_true: Ground truth relevance scores (array).
    y_pred: Predicted scores (array).
    qid_test: Query IDs corresponding to y_true and y_pred (array).
    k: Rank cutoff for NDCG.
    """
    def compute_ndcg(y_true, y_pred, k):
        """
        Computes NDCG at rank k for a single query.
        y_true: Ground truth relevance scores (array).
        y_pred: Predicted scores (array).
        k: Rank cutoff for NDCG.
        """
        order = np.argsort(y_pred)[::-1]  # Descending order of predicted scores
        y_true_sorted = np.take(y_true, order[:k])
        
        # Compute DCG
        dcg = np.sum((2**y_true_sorted - 1) / np.log2(np.arange(2, len(y_true_sorted) + 2)))
        
        # Compute ideal DCG
        ideal_order = np.argsort(y_true)[::-1]  # Ideal descending order
        y_true_ideal = np.take(y_true, ideal_order[:k])
        ideal_dcg = np.sum((2**y_true_ideal - 1) / np.log2(np.arange(2, len(y_true_ideal) + 2)))
        
        return dcg / ideal_dcg if ideal_dcg > 0 else 0.0
    
    # Group data by query IDs
    unique_qids = np.unique(qid_test)
    ndcg_per_query = []
    
    for qid in unique_qids:
        # Get indices for this query
        query_indices = np.where(qid_test == qid)[0]
        
        # Extract the true and predicted relevance scores for this query
        y_true_query = y_true[query_indices]
        y_pred_query = y_pred[query_indices]
        
        # Compute NDCG for this query
        ndcg = compute_ndcg(y_true_query, y_pred_query, k)
        ndcg_per_query.append(ndcg)
    
    # Compute average NDCG
    avg_ndcg = np.mean(ndcg_per_query)
    
    return avg_ndcg

'''


def compute_avg_ndcg(y_true, y_pred, qid_test):
    """
    Computes the average NDCG across queries without a rank cutoff.
    y_true: Ground truth relevance scores (array).
    y_pred: Predicted scores (array).
    qid_test: Query IDs corresponding to y_true and y_pred (array).
    """
    def compute_ndcg(y_true, y_pred):
        """
        Computes NDCG for a single query on the full list.
        y_true: Ground truth relevance scores (array).
        y_pred: Predicted scores (array).
        """
        order = np.argsort(y_pred)[::-1]  # Descending order of predicted scores
        y_true_sorted = np.take(y_true, order)

        # Compute DCG
        dcg = np.sum((2**y_true_sorted - 1) / np.log2(np.arange(2, len(y_true_sorted) + 2)))

        # Compute ideal DCG
        ideal_order = np.argsort(y_true)[::-1]  # Ideal descending order
        y_true_ideal = np.take(y_true, ideal_order)
        ideal_dcg = np.sum((2**y_true_ideal - 1) / np.log2(np.arange(2, len(y_true_ideal) + 2)))

        return dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    # Group data by query IDs
    unique_qids = np.unique(qid_test)
    ndcg_per_query = []

    for qid in unique_qids:
        # Get indices for this query
        query_indices = np.where(qid_test == qid)[0]

        # Extract the true and predicted relevance scores for this query
        y_true_query = y_true[query_indices]
        y_pred_query = y_pred[query_indices]

        # Compute NDCG for this query
        ndcg = compute_ndcg(y_true_query, y_pred_query)
        ndcg_per_query.append(ndcg)

    # Compute average NDCG
    avg_ndcg = np.mean(ndcg_per_query)

    return avg_ndcg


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
        if dataset == "mslr":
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
