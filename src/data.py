from xgboost.testing.data import RelDataCV
import numpy as np
import pandas as pd
import os
from sklearn.datasets import load_svmlight_file

ROOT_PATH = "data"
CACHE_PATH = "cachedir"

def load_mslr_10k(data_path: str, cache_path: str, fold: int = 1) -> RelDataCV:
    """Load the MSLR10k dataset from data_path and cache a pickle object in cache_path.

    Returns
    -------

    A list of tuples [(X, y, qid), ...].

    """
    root_path = os.path.expanduser(data_path)
    cacheroot_path = os.path.expanduser(cache_path)
    cache_path = os.path.join(cacheroot_path, "MSLR_10K_LETOR.pkl")

    # Use only the Fold1 for demo:
    # Train,      Valid, Test
    # {S1,S2,S3}, S4,    S5

    fold_path = os.path.join(root_path, f"MSLR/Fold{fold}")
    train_path = os.path.join(fold_path, "train.txt")
    valid_path = os.path.join(fold_path, "vali.txt")
    test_path = os.path.join(fold_path, "test.txt")
    # import pdb;  pdb.set_trace()
    X_train, y_train, qid_train = load_svmlight_file( train_path, query_id=True, dtype=np.float32)
    y_train = y_train.astype(np.int32)
    qid_train = qid_train.astype(np.int32)
    X_valid, y_valid, qid_valid = load_svmlight_file( valid_path, query_id=True, dtype=np.float32)
    y_valid = y_valid.astype(np.int32)
    qid_valid = qid_valid.astype(np.int32)
    X_test, y_test, qid_test = load_svmlight_file( test_path, query_id=True, dtype=np.float32)
    y_test = y_test.astype(np.int32)
    qid_test = qid_test.astype(np.int32)
    data = RelDataCV(
        train=(X_train, y_train, qid_train),
        test=(X_test, y_test, qid_test),
        max_rel=4,
    )

    return data,  (X_valid, y_valid, qid_valid)


def load_mslr_30k(data_path: str, cache_path: str, fold: int = 1) -> RelDataCV:
    """Load the MSLR30k dataset from data_path and cache a pickle object in cache_path.

    Returns
    -------

    A list of tuples [(X, y, qid), ...].

    """
    root_path = os.path.expanduser(data_path)
    cacheroot_path = os.path.expanduser(cache_path)
    cache_path = os.path.join(cacheroot_path, "MSLR_30K_LETOR.pkl")

    # Use only the Fold1 for demo:
    # Train,      Valid, Test
    # {S1,S2,S3}, S4,    S5

    fold_path = os.path.join(root_path, f"MSLR30K/Fold{fold}")
    train_path = os.path.join(fold_path, "train.txt")
    valid_path = os.path.join(fold_path, "vali.txt")
    test_path = os.path.join(fold_path, "test.txt")
    # import pdb;  pdb.set_trace()
    X_train, y_train, qid_train = load_svmlight_file( train_path, query_id=True, dtype=np.float32)
    y_train = y_train.astype(np.int32)
    qid_train = qid_train.astype(np.int32)
    X_valid, y_valid, qid_valid = load_svmlight_file( valid_path, query_id=True, dtype=np.float32)
    y_valid = y_valid.astype(np.int32)
    qid_valid = qid_valid.astype(np.int32)
    X_test, y_test, qid_test = load_svmlight_file( test_path, query_id=True, dtype=np.float32)
    y_test = y_test.astype(np.int32)
    qid_test = qid_test.astype(np.int32)
    data = RelDataCV(
        train=(X_train, y_train, qid_train),
        test=(X_test, y_test, qid_test),
        max_rel=4,
    )

    return data,  (X_valid, y_valid, qid_valid)


def load_MQ2007(data_path: str, cache_path: str, fold: int = 1) -> RelDataCV:
    """Load the MSLR10k dataset from data_path and cache a pickle object in cache_path.

    Returns
    -------

    A list of tuples [(X, y, qid), ...].

    """
    root_path = os.path.expanduser(data_path)
    cacheroot_path = os.path.expanduser(cache_path)
    cache_path = os.path.join(cacheroot_path, "MQ2007_LETOR.pkl")

    # Use only the Fold1 for demo:
    # Train,      Valid, Test
    # {S1,S2,S3}, S4,    S5

    fold_path = os.path.join(root_path, f"MQ2007/Fold{fold}")
    train_path = os.path.join(fold_path, "train.txt")
    valid_path = os.path.join(fold_path, "vali.txt")
    test_path = os.path.join(fold_path, "test.txt")
    # import pdb;  pdb.set_trace()
    X_train, y_train, qid_train = load_svmlight_file( train_path, query_id=True, dtype=np.float32)
    y_train = y_train.astype(np.int32)
    qid_train = qid_train.astype(np.int32)
    X_valid, y_valid, qid_valid = load_svmlight_file( valid_path, query_id=True, dtype=np.float32)
    y_valid = y_valid.astype(np.int32)
    qid_valid = qid_valid.astype(np.int32)
    X_test, y_test, qid_test = load_svmlight_file( test_path, query_id=True, dtype=np.float32)
    y_test = y_test.astype(np.int32)
    qid_test = qid_test.astype(np.int32)
    data = RelDataCV(
        train=(X_train, y_train, qid_train),
        test=(X_test, y_test, qid_test),
        max_rel=4,
    )

    return data,  (X_valid, y_valid, qid_valid)


def load_OHSUMED(data_path: str, cache_path: str, fold: int = 1) -> RelDataCV:
    """Load the MSLR10k dataset from data_path and cache a pickle object in cache_path.

    Returns
    -------

    A list of tuples [(X, y, qid), ...].

    """
    root_path = os.path.expanduser(data_path)
    cacheroot_path = os.path.expanduser(cache_path)
    cache_path = os.path.join(cacheroot_path, "OHSUMED_LETOR.pkl")

    # Use only the Fold1 for demo:
    # Train,      Valid, Test
    # {S1,S2,S3}, S4,    S5

    fold_path = os.path.join(root_path, f"OHSUMED/Feature-min/Fold{fold}")
    train_path = os.path.join(fold_path, "trainingset.txt")
    valid_path = os.path.join(fold_path, "validationset.txt")
    test_path = os.path.join(fold_path, "testset.txt")
    # import pdb;  pdb.set_trace()
    X_train, y_train, qid_train = load_svmlight_file( train_path, query_id=True, dtype=np.float32)
    y_train = y_train.astype(np.int32)
    qid_train = qid_train.astype(np.int32)
    X_valid, y_valid, qid_valid = load_svmlight_file( valid_path, query_id=True, dtype=np.float32)
    y_valid = y_valid.astype(np.int32)
    qid_valid = qid_valid.astype(np.int32)
    X_test, y_test, qid_test = load_svmlight_file( test_path, query_id=True, dtype=np.float32)
    y_test = y_test.astype(np.int32)
    qid_test = qid_test.astype(np.int32)
    data = RelDataCV(
        train=(X_train, y_train, qid_train),
        test=(X_test, y_test, qid_test),
        max_rel=4,
    )

    return data,  (X_valid, y_valid, qid_valid)



def load_YAHOO(data_path: str, cache_path: str, fold: int = 1) -> RelDataCV:
    """Load the MSLR10k dataset from data_path and cache a pickle object in cache_path.

    Returns
    -------

    A list of tuples [(X, y, qid), ...].

    """
    root_path = os.path.expanduser(data_path)
    cacheroot_path = os.path.expanduser(cache_path)
    cache_path = os.path.join(cacheroot_path, "YAHOO_LETOR.pkl")

    # Use only the Fold1 for demo:
    # Train,      Valid, Test
    # {S1,S2,S3}, S4,    S5

    fold_path = os.path.join(root_path, f"YAHOO/Fold{fold}")
    train_path = os.path.join(fold_path, "set{}.train.txt".format(fold))
    valid_path = os.path.join(fold_path, "set{}.valid.txt".format(fold))
    test_path = os.path.join(fold_path, "set{}.test.txt".format(fold))
    # import pdb;  pdb.set_trace()
    X_train, y_train, qid_train = load_svmlight_file( train_path, query_id=True, dtype=np.float32)
    y_train = y_train.astype(np.int32)
    qid_train = qid_train.astype(np.int32)
    X_valid, y_valid, qid_valid = load_svmlight_file( valid_path, query_id=True, dtype=np.float32)
    y_valid = y_valid.astype(np.int32)
    qid_valid = qid_valid.astype(np.int32)
    X_test, y_test, qid_test = load_svmlight_file( test_path, query_id=True, dtype=np.float32)
    y_test = y_test.astype(np.int32)
    qid_test = qid_test.astype(np.int32)
    data = RelDataCV(
        train=(X_train, y_train, qid_train),
        test=(X_test, y_test, qid_test),
        max_rel=4,
    )

    return data,  (X_valid, y_valid, qid_valid)



