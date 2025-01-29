import random

import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
import argparse
from catboost import CatBoostRanker, Pool
import os
import copy

from sklearn.metrics import accuracy_score

from src.data import load_mslr_10k, load_MQ2007, load_OHSUMED
from src.utils import create_ranking_dataset, calculate_probabilities, compute_avg_ndcg, create_ranking_dataset_with_indices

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
        data = load_OHSUMED("data", "cachedir")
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
            n_jobs = 4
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
    d_test, d_test_indices = create_ranking_dataset_with_indices(X_test, y_test, qid_test, rnk, dataset=dataset)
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
    
    theta = 1 #### no ties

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
                         pi_i_test.reshape(-1, 1)])
    raw_test.columns = ["risk", "true", "pred", "pi_j", "pi_i"]
    raw_cal = pd.DataFrame(np.c_[risk_cal.reshape(-1, 1),
    d_cal[:, -2].reshape(-1, 1),
    preds_cal.reshape(-1, 1), pi_j_cal.reshape(-1, 1),
                         pi_i_cal.reshape(-1, 1)])
    raw_cal.columns = ["risk", "true", "pred", "pi_j", "pi_i"]
    os.makedirs("resultsRAW_no_ties/{}".format(dataset), exist_ok=True)
    raw_test.to_csv("resultsRAW_no_ties/{}/GCresultsRAW_test_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                                 model, prob_model, seed, fold), index=False)
    raw_cal.to_csv("resultsRAW_no_ties/{}/GCresultsRAW_cal_{}_{}_{}_{}_f{}.csv".format(dataset, dataset,
                                                                               model, prob_model, seed, fold), index=False)
    
    
    # Predict with the trained model
    y_pred = rnk.predict(X_test)
    
    # Compute average NDCG
    avg_ndcg = compute_avg_ndcg(y_test, y_pred, qid_test)
    
    print(f"NDCG: {avg_ndcg}")

    
    
    res["target_coverage"] = [1]
    res["NDCG"] = [avg_ndcg]
    res["coverage"] = [1]
    res["err_rejected"] = [0]
    #coverage .95
    res_oracle = pd.DataFrame()
    res_random = pd.DataFrame()
    wrong_preds = np.where((preds_test * d_test[:, -2]) == -1, 1, 0)
    print('preds')
    print(preds_test[0:100])
    print('true')
    print(d_test[0:100, -2])
    cumsum_wp = np.cumsum(wrong_preds)
    target_coverages = [1, 0.99, .95, .90, .85, .80, .75, .70, .10, 0]
    betas = np.quantile(risk_cal, target_coverages)


    for j, beta in enumerate(betas):
        tmp= pd.DataFrame()
        tmp_random = pd.DataFrame()
        tmp_oracle = pd.DataFrame()
        selected = np.where(risk_test < beta, 1, 0)  
        selected_random = np.random.binomial(1,target_coverages[j], size=selected.shape)
        #limit_sample = int((1-target_coverages[j])*selected.shape[0])

        y_pred_BA = rnk.predict(X_test)

        current_positions = np.arange(len(y_pred_BA))  # Initially, every element is at its original index


        #correct for BA
        for i, is_selected in enumerate(selected):
            if is_selected==0 and wrong_preds[i] == 1:  #I would abstain and the prediction is wrong
                # Get the indices to swap from d_test_indices
                index_i, index_j = d_test_indices[i]
                if qid_test[index_i]!=qid_test[index_j]:
                    print('something is wrong')


                # Resolve the current positions of these indices
                actual_i = current_positions[index_i]
                actual_j = current_positions[index_j]
    
                # Swap the values in y_pred_BA
                y_pred_BA[actual_i], y_pred_BA[actual_j] = y_pred_BA[actual_j], y_pred_BA[actual_i]
    
                # Update the tracked positions
                current_positions[index_i], current_positions[index_j] = current_positions[index_j], current_positions[index_i]

                
                # Swap the corresponding scores in y_pred_BA
                y_pred_BA[index_i], y_pred_BA[index_j] = y_pred_BA[index_j], y_pred_BA[index_i]



        avg_ndcg_BA = compute_avg_ndcg(y_test, y_pred_BA, qid_test)


        
        y_pred_RN = rnk.predict(X_test)

        current_positions = np.arange(len(y_pred_RN))  # Initially, every element is at its original index

        
        #correct for random
        for i, is_selected in enumerate(selected_random):
            if is_selected==0 and wrong_preds[i] == 1:
                # Get the indices to swap from d_test_indices
                index_i, index_j = d_test_indices[i]
    
                # Resolve the current positions of these indices
                actual_i = current_positions[index_i]
                actual_j = current_positions[index_j]
    
                # Swap the values in y_pred_BA
                y_pred_RN[actual_i], y_pred_RN[actual_j] = y_pred_RN[actual_j], y_pred_RN[actual_i]
    
                # Update the tracked positions
                current_positions[index_i], current_positions[index_j] = current_positions[index_j], current_positions[index_i]

                
                # Swap the corresponding scores in y_pred_BA
                y_pred_RN[index_i], y_pred_RN[index_j] = y_pred_RN[index_j], y_pred_RN[index_i]

        avg_ndcg_RN = compute_avg_ndcg(y_test, y_pred_RN, qid_test)
        
                
        cov_ = target_coverages[j]
        tmp["target_coverage"] = [cov_]
        tmp_random["target_coverage"] = [cov_]
        tmp["NDCG"] = [avg_ndcg_BA]
        tmp_random["NDCG"] = [avg_ndcg_RN]
        tmp["coverage"] = np.mean(selected)
        tmp_random["coverage"] = np.mean(selected_random)
        
        res = pd.concat([res, tmp])
        res_random = pd.concat([res_random, tmp_random])
        print(avg_ndcg_BA)
    res["ranker"] = model
    res_random["ranker"] = model
    res["prob_model"] = prob_model
    res_random["prob_model"] = "random"
    res = pd.concat([res, res_random], axis=0)
    res["seed"] = seed
    res["dataset"] = dataset
    res.to_csv("results_{}_{}_{}_{}_f{}.csv".format(dataset, model, prob_model, seed, fold), index=False)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="xgb")
    args = parser.parse_args()
    #for fold in range(1,3):
     #   main("ohsumed", args.model, 42, fold=fold)
      #  main("ohsumed", args.model, 42, "TM", fold=fold)
    #for fold in range(1,2):
     #   main("mslr", args.model, 42, fold=fold)
        #main("mslr", args.model, 42, "TM", fold=fold)
    for fold in range(1,3):
        main("mq2007", args.model, 42, fold=fold)
        #main("mq2007", args.model, 42, "TM", fold=fold)