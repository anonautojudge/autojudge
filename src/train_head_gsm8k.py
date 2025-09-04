from typing import Union, Sequence, Tuple, Dict, Literal
import json
import os

from argparse import ArgumentParser
from tqdm.auto import tqdm
import numpy as np
import pandas as pd

import torch

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score

import pickle

from utils import make_setup_slice_mapper

def make_X_y(data: list[Dict]) -> Tuple[np.array, np.array]: 
    X = []
    y = []

    n_skip = 0
    skip_indexes = set()
    for sample_idx, sample_dict in enumerate(data):
        if 'hiddens' in sample_dict:
            assert len(sample_dict['changed_token_indices']) == len(sample_dict['hiddens'])
            x_ = [i.numpy() for i in sample_dict['hiddens']]
            y_ = [int(i[1]) for i in sample_dict['changed_token_indices']]
            X.extend(x_)
            y.extend(y_)
        else:
            n_skip += 1
            skip_indexes.add(sample_idx)

        
    X = np.array(X)
    y = np.array(y)
    return X, y

def train_head_and_search_best_hparam(C: float | None = None):

    C_grid = [C] if C is not None else (10**0.5) ** -np.arange(10)[::-1]

    dataframes = []

    best_C = None
    best_metric_roc_auc = -1
    best_dataframe = None

    best_model = None
    for c_idx, C in enumerate(tqdm(C_grid)):
        # TODO: remove this
        if c_idx >= 3:
            break
        print('#####' * 6, end='')
        print(f' {C=:.5f}, {c_idx=} ', end='')
        print('#####' * 6)    

        model_ = LogisticRegression(C=C)

        model_.fit(X_train, y_train)

        train_probs = model_.predict_proba(X_train)[:, 1]
        val_probs = model_.predict_proba(X_val)[:, 1]
        quantiles =  np.linspace(0, 1, 26)

        roc_auc_score_train = 0.0 if len(set(y_val)) == 1 else roc_auc_score(y_train, train_probs)
        roc_auc_score_val = 0.0 if len(set(y_val)) == 1 else roc_auc_score(y_val, val_probs)
        metrics = {
            'roc_auc_train': [],
            'roc_auc_val': [],

            'acc_train': [],
            'recall_train': [],
            'precision_train': [],

            'acc_val': [],
            'recall_val': [],
            'precision_val': [],

            'neg_rate_val': [],

            'q': [],
            'thr': []
        }
        quantiles = list(quantiles)
        quantiles = sorted(quantiles)
        for quantile in quantiles:
            thr = np.quantile(val_probs, quantile)
            
            train_pred = train_probs > thr
            val_pred = val_probs > thr

            metrics['acc_train'].append(accuracy_score(y_train, train_pred))
            metrics['recall_train'].append(recall_score(y_train, train_pred))
            metrics['precision_train'].append(precision_score(y_train, train_pred))

            metrics['acc_val'].append(accuracy_score(y_val, val_pred))
            metrics['recall_val'].append(recall_score(y_val, val_pred))
            metrics['precision_val'].append(precision_score(y_val, val_pred))

            metrics['roc_auc_train'].append(roc_auc_score_train)
            metrics['roc_auc_val'].append(roc_auc_score_val)

            metrics['q'].append(quantile)
            metrics['thr'].append(thr)

            metrics['neg_rate_val'].append(1 - (val_probs > thr).mean())

        metrics_df = pd.DataFrame(metrics).set_index('q')
        metrics_df['C'] = C
        metrics_df['c_idx'] = c_idx
    
        print(metrics_df[['roc_auc_train', 'roc_auc_val', 'C']].iloc[0])
        print()
        if roc_auc_score_val > best_metric_roc_auc:
            best_metric_roc_auc = roc_auc_score_val
            best_C = C
            best_dataframe = metrics_df
            best_model = model_

        dataframes.append(metrics_df)

    dataframes = pd.concat(dataframes)

    print(f"{best_C=} {best_metric_roc_auc=}")

    return dataframes, best_dataframe, best_model

if __name__ == '__main__':

    parser = ArgumentParser()
    # TODO
    parser.add_argument('--random_seed', type=int, default=52)
    parser.add_argument('--train_size', type=float, default=0.9)
    parser.add_argument('--data_path', type=str)
    parser.add_argument('--checkpoint_path', type=str)
    parser.add_argument('--resulting_table_path', type=str, default=None)
    parser.add_argument('--target_model', type=str)
    parser.add_argument('--draft_model', type=str)
    parser.add_argument("--setup", default='DD-DT', choices=['DD-DT', 'DT'])

    cli_args = parser.parse_args()

    class args:
        random_seed = cli_args.random_seed
        train_size = cli_args.train_size

        data_path = cli_args.data_path
        checkpoint_path = cli_args.checkpoint_path
        resulting_table_path = cli_args.resulting_table_path
        setup = cli_args.setup

    data = torch.load(args.data_path)
    np.random.seed(args.random_seed)
    np.random.shuffle(data)

    first_test_sample_idx = int(len(data) * args.train_size) + 1

    train_data = data[:first_test_sample_idx]
    test_data = data[first_test_sample_idx:]


    X_train, y_train = make_X_y(train_data)
    X_val, y_val = make_X_y(test_data)

    SETUP_SLICE_MAP = make_setup_slice_mapper(cli_args.draft_model, cli_args.target_model)

    setup_slice = SETUP_SLICE_MAP[args.setup]

    X_train = X_train[:, setup_slice]
    X_val = X_val[:, setup_slice]
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    print(X_train.shape, X_val.shape)
    print(y_train.mean(), y_val.mean())


    all_dataframes_1_token, best_datarame_1_token, best_head_1_token = train_head_and_search_best_hparam()

    thresholds = best_datarame_1_token['thr'].values.tolist()

    best_datarame_1_token_in_dicts = best_datarame_1_token.to_dict('records')

    print('Head is trained, here are the results: TODO')

    with open(args.checkpoint_path, 'wb') as f:
        dump_dict = dict(model=best_head_1_token, scaler=scaler, thresholds=thresholds)
        pickle.dump(dump_dict, f)
