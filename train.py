import random

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import argparse
from catboost import CatBoostRanker, Pool
import os

from sklearn.metrics import accuracy_score

from src.data import load_mslr_10k, load_MQ2007, load_OHSUMED, load_mslr_30k, load_YAHOO
from src.utils import create_ranking_dataset, calculate_probabilities

def main(dataset, model, seed, prob_model="BT", fold=1):
    np.random.seed(seed)
    random.seed(seed)
    if dataset == "mslr":
        data = load_mslr_10k("data", "cachedir", fold=fold)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    elif dataset == "mslr30k":
        data = load_mslr_30k("data", "cachedir", fold=fold)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    elif dataset == "mq2007":
        data = load_MQ2007("data", "cachedir", fold=fold)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    elif dataset == "ohsumed":
        data = load_OHSUMED("data", "cachedir", fold=fold)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    elif dataset == "yahoo":
        data = load_YAHOO("data", "cachedir", fold=fold)
        X_train, y_train, qid_train = data[0].train
        X_cal, y_cal, qid_cal = data[1]
        X_test, y_test, qid_test = data[0].test
        sorted_idx = np.argsort(qid_train)
        X_train = X_train[sorted_idx]
        y_train = y_train[sorted_idx]
        qid_train = qid_train[sorted_idx]
    if model == "xgb":
        rnk = xgb.XGBRanker(
            objective="rank:pairwise",
            lambdarank_pair_method="mean",
            lambdarank_num_pair_per_sample=30,
            n_jobs = 8
    )
        rnk.fit(
            X_train,
            y_train,
            qid=qid_train,
            verbose=True,
        )
    elif model == "cat":
        rnk = CatBoostRanker(thread_count=4)
        train_pool = Pool(X_train, label=y_train, group_id=qid_train)
        rnk.fit(train_pool)
    elif model == "lgbm":
        rnk = lgb.LGBMRanker(
            objective="lambdarank",
            n_jobs = 4
        )
        counters = np.unique(qid_train, return_counts=True)
        rnk.fit(
            X_train,
            y_train,
            group=counters[1],
        )
    d_cal = create_ranking_dataset(X_cal, y_cal, qid_cal, rnk, dataset=dataset)
    d_test = create_ranking_dataset(X_test, y_test, qid_test, rnk, dataset=dataset)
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

    preds_cal = np.argmax(np.c_[pi_j_cal, pi_0_cal, pi_i_cal], axis=1)-1
    preds_test = np.argmax(np.c_[pi_j_test, pi_0_test, pi_i_test], axis=1)-1

    res = pd.DataFrame()
    raw_test = pd.DataFrame(np.c_[risk_test.reshape(-1,1),
                            d_test[:,-2].reshape(-1,1),
                            preds_test.reshape(-1,1), pi_j_test.reshape(-1, 1),
                        pi_0_test.reshape(-1, 1), pi_i_test.reshape(-1, 1)])
    raw_test.columns = ["risk", "true", "pred", "pi_j", "pi_0", "pi_i"]
    raw_cal = pd.DataFrame(np.c_[risk_cal.reshape(-1, 1),
    d_cal[:, -2].reshape(-1, 1),
    preds_cal.reshape(-1, 1), pi_j_cal.reshape(-1, 1),
                        pi_0_cal.reshape(-1, 1), pi_i_cal.reshape(-1, 1)])
    raw_cal.columns = ["risk", "true", "pred", "pi_j", "pi_0", "pi_i"]
    os.makedirs("resultsRAW/{}".format(dataset), exist_ok=True)
    raw_test.to_csv("resultsRAW/{}/GCresultsRAW_test_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                                 model, prob_model, seed, fold), index=False)
    raw_cal.to_csv("resultsRAW/{}/GCresultsRAW_cal_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                               model, prob_model, seed, fold), index=False)
    res["target_coverage"] = [1]
    res["accuracy"] = [accuracy_score(d_test[:,-2], preds_test)]
    res["coverage"] = [1]
    res["err_rejected"] = [0]
    res["selected_class-1"] = [np.sum(np.where(d_test[:,-2] == -1,1,0))]
    res["selected_class0"] = [np.sum(np.where(d_test[:,-2] == 0,1,0))]
    res["selected_class1"] = [np.sum(np.where(d_test[:,-2] == 1,1,0))]
    print(accuracy_score(d_test[:,-2], preds_test))
    #coverage .95
    res_oracle = pd.DataFrame()
    res_random = pd.DataFrame()
    wrong_preds = np.where(preds_test != d_test[:,-2], 1, 0)
    cumsum_wp = np.cumsum(wrong_preds)
    target_coverages = [0.99, .95, .90, .85, .80, .75, .70]
    betas = np.quantile(risk_cal, target_coverages)
    for j, beta in enumerate(betas):
        tmp= pd.DataFrame()
        tmp_random = pd.DataFrame()
        tmp_oracle = pd.DataFrame()
        selected = np.where(risk_test < beta, 1, 0)
        selected_class_n1 = np.where((risk_test < beta) & (d_test[:,-2] == -1), 1, 0)
        selected_class_0 = np.where((risk_test < beta) & (d_test[:,-2] == 0), 1, 0)
        selected_class_1 = np.where((risk_test < beta) & (d_test[:,-2] == 1), 1, 0)
        selected_random = np.random.binomial(1,target_coverages[j], size=selected.shape)
        selected_class_0_random = np.where((selected_random == 1) & (d_test[:,-2] == 0), 1, 0)
        selected_class_n1_random = np.where((selected_random == 1) & (d_test[:,-2] == -1), 1, 0)
        selected_class_1_random = np.where((selected_random == 1) & (d_test[:,-2] == 1), 1, 0)
        limit_sample = int((1-target_coverages[j])*selected.shape[0])
        selected_oracle = np.where((wrong_preds == 1) & (cumsum_wp < limit_sample), 0, 1)
        selected_class_0_oracle = np.where((selected_oracle == 1) & (d_test[:,-2] == 0), 1, 0)
        selected_class_n1_oracle = np.where((selected_oracle == 1) & (d_test[:,-2] == -1), 1, 0)
        selected_class_1_oracle = np.where((selected_oracle == 1) & (d_test[:,-2] == 1), 1, 0)
        acc_ = accuracy_score(d_test[:,-2][selected == 1], preds_test[selected == 1])
        acc_random = accuracy_score(d_test[:,-2][selected_random == 1], preds_test[selected_random == 1])
        acc_oracle = accuracy_score(d_test[:,-2][selected_oracle == 1], preds_test[selected_oracle == 1])
        err_ = 1-acc_
        err_random = 1-acc_random
        err_oracle = 1-acc_oracle
        err_rejected = 1-accuracy_score(d_test[:,-2][selected == 0], preds_test[selected == 0])
        err_rejected_random = 1-accuracy_score(d_test[:,-2][selected_random == 0], preds_test[selected_random == 0])
        err_rejected_oracle = 1-accuracy_score(d_test[:,-2][selected_oracle == 0], preds_test[selected_oracle == 0])
        cov_ = target_coverages[j]
        tmp["target_coverage"] = [cov_]
        tmp_random["target_coverage"] = [cov_]
        tmp_oracle["target_coverage"] = [cov_]
        tmp["selected_class-1"] = [np.sum(selected_class_n1)]
        tmp_random["selected_class-1"] = [np.sum(selected_class_n1_random)]
        tmp_oracle["selected_class-1"] = [np.sum(selected_class_n1_oracle)]
        tmp["selected_class0"] = [np.sum(selected_class_0)]
        tmp_random["selected_class0"] = [np.sum(selected_class_0_random)]
        tmp_oracle["selected_class0"] = [np.sum(selected_class_0_oracle)]
        tmp["selected_class1"] = [np.sum(selected_class_1)]
        tmp_oracle["selected_class1"] = [np.sum(selected_class_1_oracle)]
        tmp_random["selected_class1"] = [np.sum(selected_class_1_random)]
        tmp["accuracy"] = [acc_]
        tmp_random["accuracy"] = [acc_random]
        tmp_oracle["accuracy"] = [acc_oracle]
        tmp["coverage"] = np.mean(selected)
        tmp_random["coverage"] = np.mean(selected_random)
        tmp_oracle["coverage"] = np.mean(selected_oracle)
        tmp["err_rejected"] = [err_rejected]
        tmp_random["err_rejected"] = [err_rejected_random]
        tmp_oracle["err_rejected"] = [err_rejected_oracle]
        res = pd.concat([res, tmp])
        res_random = pd.concat([res_random, tmp_random])
        res_oracle = pd.concat([res_oracle, tmp_oracle])
        print(accuracy_score(d_test[:,-2][selected == 1], preds_test[selected == 1]))
    res["total_selected"] = res["selected_class-1"] + res["selected_class0"] + res["selected_class1"]
    res["ranker"] = model
    res_oracle["ranker"] = model
    res_random["ranker"] = model
    res["prob_model"] = prob_model
    res_random["prob_model"] = "random"
    res_oracle["prob_model"] = "oracle-{}".format(prob_model)
    res = pd.concat([res, res_oracle, res_random], axis=0)
    res["seed"] = seed
    res["dataset"] = dataset
    os.makedirs("results/{}".format(dataset), exist_ok=True)
    res.to_csv("results/{}/results_{}_{}_{}_{}_f{}.csv".format(dataset,dataset, model, prob_model, seed, fold), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="xgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="mslr")
    parser.add_argument("--prob_model", type=str, default="BT")
    args = parser.parse_args()
    for fold in range(1,3):
        main("yahoo", args.model, 42, fold=fold)
        main("yahoo", args.model, 42, "TM", fold=fold)
    # for fold in range(1,6):
    #     main("ohsumed", args.model, 42, fold=fold)
    #     main("ohsumed", args.model, 42, "TM", fold=fold)
    # for fold in range(1,6):
    #     main("mq2007", args.model, 42, fold=fold)
    #     main("mq2007", args.model, 42, "TM", fold=fold)
    # for fold in range(1,6):
    #     main("mslr", args.model, 42, fold=fold)
    #     main("mslr", args.model, 42, "TM", fold=fold)
    # for fold in range(1,6):
    #    main("mslr30k", args.model, 42, fold=fold)
    #    main("mslr30k", args.model, 42, "TM", fold=fold)
