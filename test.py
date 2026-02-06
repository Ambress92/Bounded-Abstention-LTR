import random

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import argparse
from catboost import CatBoostRanker, Pool
import os

from sklearn.metrics import accuracy_score


def main(dataset, model, seed, prob_model="BT", fold=1):
    np.random.seed(seed)
    random.seed(seed)
    df_test = pd.read_csv("resultsRAW/{}/GCresultsRAW_test_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                                 model, prob_model, seed, fold))
    df_cal = pd.read_csv("resultsRAW/{}/GCresultsRAW_cal_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                               model, prob_model, seed, fold))

    print(np.unique(df_test["true"], return_counts=True))
    res = pd.DataFrame()
    res["target_coverage"] = [1]
    res["accuracy"] = [accuracy_score(df_test["true"], df_test["pred"])]
    res["coverage"] = [1]
    res["err_rejected"] = [0]
    res["selected_class-1"] = [np.sum(np.where(df_test["true"] == -1,1,0))]
    res["selected_class0"] = [np.sum(np.where(df_test["true"] == 0,1,0))]
    res["selected_class1"] = [np.sum(np.where(df_test["true"] == 1,1,0))]
    print(accuracy_score(df_test["true"], df_test["pred"]))
    #coverage .95
    res_oracle = pd.DataFrame()
    res_random = pd.DataFrame()
    res_margin = pd.DataFrame()
    res_entropy = pd.DataFrame()
    wrong_preds = np.where(df_test["pred"] != df_test["true"], 1, 0)
    cumsum_wp = np.cumsum(wrong_preds)
    target_coverages = [0.99, .95, .90, .85, .80, .75, .70]
    betas = np.quantile(df_cal["risk"], target_coverages)
    tmp = df_cal.iloc[:,-3:].values
    df_cal["entropy"] = -(tmp*np.log2((tmp))).sum(axis=1)
    min_tmp = np.min(tmp, axis=1)
    max_tmp = np.max(tmp, axis=1)
    df_cal["margin"] = max_tmp - (1-min_tmp-max_tmp)
    df_cal["neg_margin"] = 1- df_cal["margin"]
    df_cal["max_risk"] = np.max(df_cal[["risk", "neg_margin"]], axis=1)
    tmp = df_test.iloc[:,-3:].values
    df_test["entropy"] = -(tmp*np.log2((tmp))).sum(axis=1)
    min_tmp = np.min(tmp, axis=1)
    max_tmp = np.max(tmp, axis=1)
    df_test["margin"] = max_tmp - (1-min_tmp-max_tmp)
    df_test["neg_margin"] = 1 - df_test["margin"]
    df_test["max_risk"] = np.max(df_test[["risk", "neg_margin"]], axis=1)
    betas_entropy = np.quantile(df_cal["entropy"], target_coverages)
    betas_margin = np.quantile(df_cal["neg_margin"], target_coverages)
    betas_maxmargin = np.quantile(df_cal["max_risk"], target_coverages)
    for j, beta in enumerate(betas):
        tmp= pd.DataFrame()
        tmp_random = pd.DataFrame()
        tmp_oracle = pd.DataFrame()
        tmp_margin = pd.DataFrame()
        tmp_entropy = pd.DataFrame()
        selected = np.where(df_test["risk"] < beta, 1, 0)
        selected_entropy = np.where(df_test["entropy"] < betas_entropy[j], 1, 0)
        selected_margin = np.where(df_test["neg_margin"] < betas_margin[j], 1, 0)
        selected_class_n1 = np.where((df_test["risk"] < beta) & (df_test["true"] == -1), 1, 0)
        selected_class_0 = np.where((df_test["risk"] < beta) & (df_test["true"] == 0), 1, 0)
        selected_class_1 = np.where((df_test["risk"] < beta) & (df_test["true"] == 1), 1, 0)
        selected_class_n1_entropy = np.where((df_test["entropy"] < betas_entropy[j]) & (df_test["true"] == -1), 1, 0)
        selected_class_0_entropy = np.where((df_test["entropy"] < betas_entropy[j]) & (df_test["true"] == 0), 1, 0)
        selected_class_1_entropy = np.where((df_test["entropy"] < betas_entropy[j]) & (df_test["true"] == 1), 1, 0)
        selected_random = np.random.binomial(1,target_coverages[j], size=selected.shape)
        selected_class_0_random = np.where((selected_random == 1) & (df_test["true"] == 0), 1, 0)
        selected_class_n1_random = np.where((selected_random == 1) & (df_test["true"] == -1), 1, 0)
        selected_class_1_random = np.where((selected_random == 1) & (df_test["true"] == 1), 1, 0)
        selected_class_0_margin = np.where((selected_margin == 1) & (df_test["true"] == 0), 1, 0)
        selected_class_n1_margin = np.where((selected_margin == 1) & (df_test["true"] == -1), 1, 0)
        selected_class_1_margin = np.where((selected_margin == 1) & (df_test["true"] == 1), 1, 0)
        limit_sample = int((1-target_coverages[j])*selected.shape[0])
        selected_oracle = np.where((wrong_preds == 1) & (cumsum_wp < limit_sample), 0, 1)
        selected_class_0_oracle = np.where((selected_oracle == 1) & (df_test["true"] == 0), 1, 0)
        selected_class_n1_oracle = np.where((selected_oracle == 1) & (df_test["true"] == -1), 1, 0)
        selected_class_1_oracle = np.where((selected_oracle == 1) & (df_test["true"] == 1), 1, 0)
        acc_ = accuracy_score(df_test["true"][selected == 1], df_test["pred"][selected == 1])
        acc_random = accuracy_score(df_test["true"][selected_random == 1], df_test["pred"][selected_random == 1])
        acc_oracle = accuracy_score(df_test["true"][selected_oracle == 1], df_test["pred"][selected_oracle == 1])
        acc_entropy = accuracy_score(df_test["true"][selected_entropy == 1], df_test["pred"][selected_entropy == 1])
        acc_margin = accuracy_score(df_test["true"][selected_margin == 1], df_test["pred"][selected_margin == 1])
        err_ = 1-acc_
        err_entropy = 1-acc_entropy
        err_random = 1-acc_random
        err_oracle = 1-acc_oracle
        err_rejected = 1-accuracy_score(df_test["true"][selected == 0], df_test["pred"][selected == 0])
        err_rejected_entropy = 1-accuracy_score(df_test["true"][selected_entropy == 0], df_test["pred"][selected_entropy == 0])
        err_rejected_random = 1-accuracy_score(df_test["true"][selected_random == 0], df_test["pred"][selected_random == 0])
        err_rejected_oracle = 1-accuracy_score(df_test["true"][selected_oracle == 0], df_test["pred"][selected_oracle == 0])
        err_rejected_margin = 1-accuracy_score(df_test["true"][selected_margin == 0], df_test["pred"][selected_margin == 0])
        cov_ = target_coverages[j]
        tmp["target_coverage"] = [cov_]
        tmp_random["target_coverage"] = [cov_]
        tmp_oracle["target_coverage"] = [cov_]
        tmp_margin["target_coverage"] = [cov_]
        tmp_entropy["target_coverage"] = [cov_]
        tmp["selected_class-1"] = [np.sum(selected_class_n1)]
        tmp_random["selected_class-1"] = [np.sum(selected_class_n1_random)]
        tmp_oracle["selected_class-1"] = [np.sum(selected_class_n1_oracle)]
        tmp_entropy["selected_class-1"] = [np.sum(selected_class_n1_entropy)]
        tmp_margin["selected_class-1"] = [np.sum(selected_class_n1_margin)]
        tmp["selected_class0"] = [np.sum(selected_class_0)]
        tmp_random["selected_class0"] = [np.sum(selected_class_0_random)]
        tmp_oracle["selected_class0"] = [np.sum(selected_class_0_oracle)]
        tmp_entropy["selected_class0"] = [np.sum(selected_class_0_entropy)]
        tmp_margin["selected_class0"] = [np.sum(selected_class_0_margin)]
        tmp["selected_class1"] = [np.sum(selected_class_1)]
        tmp_oracle["selected_class1"] = [np.sum(selected_class_1_oracle)]
        tmp_random["selected_class1"] = [np.sum(selected_class_1_random)]
        tmp_entropy["selected_class1"] = [np.sum(selected_class_1_entropy)]
        tmp_margin["selected_class1"] = [np.sum(selected_class_1_margin)]
        tmp["accuracy"] = [acc_]
        tmp_random["accuracy"] = [acc_random]
        tmp_oracle["accuracy"] = [acc_oracle]
        tmp_entropy["accuracy"] = [acc_entropy]
        tmp_margin["accuracy"] = [acc_margin]
        tmp["coverage"] = np.mean(selected)
        tmp_random["coverage"] = np.mean(selected_random)
        tmp_oracle["coverage"] = np.mean(selected_oracle)
        tmp_entropy["coverage"] = np.mean(selected_entropy)
        tmp_margin["coverage"] = np.mean(selected_margin)
        tmp["err_rejected"] = [err_rejected]
        tmp_random["err_rejected"] = [err_rejected_random]
        tmp_oracle["err_rejected"] = [err_rejected_oracle]
        tmp_entropy["err_rejected"] = [err_rejected_entropy]
        tmp_margin["err_rejected"] = [err_rejected_margin]
        res = pd.concat([res, tmp])
        res_random = pd.concat([res_random, tmp_random])
        res_oracle = pd.concat([res_oracle, tmp_oracle])
        res_margin = pd.concat([res_margin, tmp_margin])
        res_entropy = pd.concat([res_entropy, tmp_entropy])
        print(accuracy_score(df_test["true"][selected == 1], df_test["pred"][selected == 1]))
    res["total_selected"] = res["selected_class-1"] + res["selected_class0"] + res["selected_class1"]
    res["ranker"] = model
    res_oracle["ranker"] = model
    res_random["ranker"] = model
    res_margin["ranker"] = model
    res_entropy["ranker"] = model
    res["prob_model"] = prob_model
    res_margin["prob_model"] = prob_model+"--margin"
    res_entropy["prob_model"] = prob_model+"--entropy"
    res_random["prob_model"] = "random"
    res_oracle["prob_model"] = "oracle-{}".format(prob_model)
    res = pd.concat([res, res_oracle, res_random, res_margin, res_entropy], axis=0)
    res["seed"] = seed
    res["dataset"] = dataset
    os.makedirs("results/{}".format(dataset), exist_ok=True)
    res.to_csv("results/{}/TESTResultsNeurIPS25Baselines_{}_{}_{}_{}_f{}.csv".format(dataset,dataset, model, prob_model, seed, fold), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="xgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset", type=str, default="mslr30k")
    parser.add_argument("--prob_model", type=str, default="BT")
    args = parser.parse_args()
    for fold in range(1,3):
        main("yahoo", args.model, 42, "BT", fold=fold)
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
