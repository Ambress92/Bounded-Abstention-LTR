import random

import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import accuracy_score

from src.data import load_mslr_10k
from src.utils import create_ranking_dataset, calculate_probabilities

def main(dataset, model, seed, prob_model="BT"):
    if dataset == "mslr":
        data = load_mslr_10k("data", "cachedir", fold=1)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    if model == "xgb":
        rnk = xgb.XGBRanker(
        tree_method="hist",
        device="cuda",
        objective="rank:pairwise",
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=13,
        eval_metric=["ndcg@1", "ndcg@8"],
    )
    np.random.seed(seed)
    random.seed(seed)
    rnk.fit(
        X_train,
        y_train,
        qid=qid_train,
        verbose=True,
    )

    d_cal = create_ranking_dataset(X_cal, y_cal, qid_cal, rnk)
    d_test = create_ranking_dataset(X_test, y_test, qid_test, rnk)
    # Calculate the values for calibration
    s_i_cal = d_cal[:,-6]
    s_j_cal = d_cal[:,-5]
    S_ij_cal = d_cal[:,-2]
    # Calculate the values for test
    s_i_test = d_test[:,-6]
    s_j_test = d_test[:,-5]
    S_ij_test = d_test[:,-2]

    n = np.sum(np.abs(S_ij_cal))
    N = d_cal.shape[0]
    theta = 2 * N / n - 1

    pi_i_cal, pi_j_cal, pi_0_cal = calculate_probabilities(s_i_cal, s_j_cal, theta, method=prob_model)
    risk_cal = 1-np.max(np.c_[pi_j_cal, pi_0_cal, pi_i_cal], axis=1)

    pi_i_test, pi_j_test, pi_0_test = calculate_probabilities(s_i_test, s_j_test, theta, method=prob_model)
    risk_test = 1-np.max(np.c_[pi_j_test, pi_0_test, pi_i_test], axis=1)

    preds_test = np.argmax(np.c_[pi_j_test, pi_0_test, pi_i_test], axis=1)-1

    res = pd.DataFrame()
    res["target_coverage"] = [1]
    res["accuracy"] = [accuracy_score(d_test[:,-2], preds_test)]
    res["coverage"] = [1]
    res["err_rejected"] = [0]
    print(accuracy_score(d_test[:,-2], preds_test))
    #coverage .95
    target_coverages = [0.99, .95, .90, .85, .80, .75, .70]
    betas = np.quantile(risk_cal, target_coverages)
    for j, beta in enumerate(betas):
        tmp= pd.DataFrame()
        selected = np.where(risk_test < beta, 1, 0)
        acc_ = accuracy_score(d_test[:,-2][selected == 1], preds_test[selected == 1])
        err_ = 1-acc_
        err_rejected = 1-accuracy_score(d_test[:,-2][selected == 0], preds_test[selected == 0])
        cov_ = target_coverages[j]
        tmp["target_coverage"] = [cov_]
        tmp["accuracy"] = [acc_]
        tmp["coverage"] = np.mean(selected)
        tmp["err_rejected"] = [err_rejected]
        res = pd.concat([res, tmp])
        print(accuracy_score(d_test[:,-2][selected == 1], preds_test[selected == 1]))
    res["ranker"] = model
    res["seed"] = seed
    res["prob_model"] = prob_model
    res["dataset"] = dataset
    res.to_csv("results_{}_{}_{}_{}.csv".format(dataset, model, prob_model, seed), index=False)

if __name__ == "__main__":
    main("mslr", "xgb", 42)
    main("mslr", "xgb", 42, "TM")