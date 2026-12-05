#!/usr/bin/env python
# coding: utf-8

# ## FULL PIPELINE
# # Phase 1: Baseline accuracy with time series embeddings, using L1 and L2 Logistic Regression.
# 
# 
# The objective: combine relevant metadata columns with the output embeddings of a model (such as mantis), and feed it through a classifier, and measure NPPV accuracy.
# 
# 
# This uses (4)-Fold CV, stratification on both subject and class, with grid search in each fold before evaluating test accuracy for that fold.
# 
# 
# 
# 
# 
# 

# ## 0. Imports

# In[1]:


import sys
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path.cwd().resolve().parents[0] # assumes i start at notebooks folder
# sys.path.append(str(REPO_ROOT / 'externals' / 'DynaMix-python'))

import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from tqdm.auto import tqdm
from joblib import Parallel, delayed

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, make_scorer, precision_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.decomposition import PCA, FastICA
from sklearn.feature_selection import RFECV, RFE

import scipy
import argparse

# from src.dynamix.model.forecaster import DynaMixForecaster #DYNAMIX FORECASTER
# from src.dynamix.utilities.utilities import load_hf_model
from mantis.architecture import MantisV1, MantisV2 #MANTIS V2
from mantis.trainer import MantisTrainer #TRAINER


from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import pickle

import matplotlib.pyplot as plt

import mne

pd.set_option('display.max_columns', 200)


# root = Path("fill in here").resolve()
results_path = REPO_ROOT / "results"
os.makedirs(results_path, exist_ok=True)



# ## 1. Setting up the pipeline for embedding extraction.

# In[2]:


## 0. VARIABLES

parser = argparse.ArgumentParser(
                    prog='Mantis Embedding EEG Performance',
                    description='Extracting embeddings from a time-series foundation model to see if EEG NPPV performance improves.',
                    epilog='CONFIG (type it literally as config) is the specific setting, detailed in the code_intro.md.')


parser.add_argument('-c', '--config', type=int)
parser.add_argument('-nc', '--num_cores', type=int)
# parser.add_argument('-p', '--path', type=Path, help="Path to the target file or directory")
args = parser.parse_args()

ALL_CHANNELS_26 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC3', 'FCz', 'FC4',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP3', 'CPz', 'CP4', 'P7', 'P3',
    'Pz', 'P4', 'P8', 'O1', 'Oz', 'O2',
]

EEG_ROOT = Path('/oscar/data/sjones/shared/TDBRAIN_v3/TDBRAIN_Dataset_V3_1')
METADATA_PATH = REPO_ROOT / 'data' / 'TDBRAIN_participants_V3.xlsx'

# eyes closed
ACTIVE_CONDITION = 'ec'

RESPONSE_VAR = 'Remitter'

N_RANDOM_WINDOWS = 160 * 10
# NUM_CHANNELS = 6
NUM_CHANNELS = 26
# FIXED_CHANNELS = ['Fz', 'Pz', 'Oz']
# FIXED_CHANNELS = ['Fz', 'FCz', 'Pz', 'Oz', 'Cz', 'F7']
FIXED_CHANNELS = ALL_CHANNELS_26
# FIXED_CHANNELS = ['FC3', 'FCz', 'FC4']
WINDOW_SAMPLES = 5000
FORECAST_HORIZON = 1000
N_RANDOM_STATES = 100
RNG_SEED = 29

NUM_CORES = args.num_cores # or -1 meaning all cores available for the machine


RUN_TEST = False

# sweep settings (used by the evaluate cell below), all in one place
ENCODERS = ("mantisv1", "mantisplus", "mantisv2")
LAYERS = range(6) # 0 1 2 3 4 5
OUTPUT_TOKENS = ("cls_token", "mean_token", "combined") # also can be mean token!
EVAL_METRIC = 'nppv'
N_EVAL_RANDOM_STATES = N_RANDOM_STATES # 100, from the variables cell
EMBEDDING_KWARGS = {} # passed to mantis_add_embeddings / dynamix_add_embeddings, e.g. {'corr_threshold': 0.5, 'include_ffi': True, 'metadata_cols': ('age', 'gender', 'BDI_pre', 'drugs')}

CONFIG = args.config # which config (e.g. mantisv1 layer 0 cls token only is ONE config setting out of numerous)
# PATH_RESULT = "/users/jwung/jones_lab/mantis_eeg/results/2026-11-29_19-44-41-360151"


# In[3]:


## 1. LOAD THE METADATA INFORMATION THAT WE CARE ABOUT. (MDD-rTMS).
## pandas needs openpixl (optional) to open xl file. also put xl into data folder to run this.
## what it does is it loads the metadata from the xlsx TDBRAIN participants file in MY data folder.

def load_metadata():
    metadata_df = pd.read_excel(METADATA_PATH, engine='openpyxl')
    subj_list = os.listdir(EEG_ROOT)

    subj_mask = np.isin(metadata_df['TDBRAIN_ID'].values, subj_list)
    discovery_mask = metadata_df['DISC/REP'].values == 'DISCOVERY'
    dataset_mask = metadata_df['Dataset'].values == 'MDD-rTMS'
    rtms_mask = ~metadata_df['rTMS PROTOCOL'].isna()
    response_mask = metadata_df[RESPONSE_VAR].notna()

    df = metadata_df[np.logical_and.reduce([subj_mask, discovery_mask, dataset_mask, rtms_mask, response_mask])].copy()
    # df['age'] = df['age'].str.replace(',', '.').astype(float)
    # df['BDI_pre'] = pd.to_numeric(df['BDI_pre'], errors='coerce')
    # df[RESPONSE_VAR] = pd.to_numeric(df[RESPONSE_VAR], errors='coerce')
    df = df.drop_duplicates(subset='TDBRAIN_ID', keep='first')

    ec_eeg_path, eo_eeg_path, eeg_folder, has_ses1 = [], [], [], []
    for participant_id in df['TDBRAIN_ID'].values:
        subj_path = EEG_ROOT / participant_id / 'ses-1' / 'eeg' / 'preprocessed'
        # subj_path = EEG_ROOT / participant_id / 'ses-2' / 'eeg' / 'preprocessed'
        if subj_path.is_dir():
            ec_files = list(subj_path.glob('*restEC*.npy'))
            eo_files = list(subj_path.glob('*restEO*.npy'))
            if len(ec_files) == len(eo_files) == 1:
                has_ses1.append(True)
                ec_eeg_path.append(str(ec_files[0]))
                eo_eeg_path.append(str(eo_files[0]))
                eeg_folder.append(str(subj_path))
                continue
        has_ses1.append(False)
        ec_eeg_path.append('')
        eo_eeg_path.append('')
        eeg_folder.append('')

    df['ec_eeg_path'] = ec_eeg_path
    df['eo_eeg_path'] = eo_eeg_path
    df['eeg_folder'] = eeg_folder
    df['has_ses1'] = has_ses1
    df = df[df['has_ses1']].reset_index(drop=True)
    return df


## LOAD THE METADATA THAT WE CARE ABOUT USING THE FUNCTION ABOVE. THERE ARE NOW PATH COLUMNS TO THE NP FILES. REMITTER AND RESPONDER ARE BOTH STILL COLUMNS.
metadata_df = load_metadata()
# # just displaying the columns, and a shortened table:
# print(metadata_df.columns.tolist())
# metadata_df[['TDBRAIN_ID', 'age', 'gender', 'BDI_pre', RESPONSE_VAR]].head()
# loads the metadata table. below are some cols, but it has everything + the direct numpy paths to both ec and eo which i can load in with np.load for each subject


# In[4]:


## 2. DATASET CLASS

class RandomWindowEEGDataset(Dataset):
    def __init__(self, eeg_folder_paths, num_samples, num_channels=6, window_samples=10_000, condition='ec', seed=29):
        # if num_channels > 6:
        #     raise ValueError('num_channels must be <= 6 to match the DynaMix model family used here.')
        self.num_samples = int(num_samples)
        self.num_channels = int(num_channels)
        self.window_samples = int(window_samples)
        self.condition = condition
        self.seed = int(seed)
        self.ec_records = []
        self.eo_records = []

        for folder in tqdm([Path(p) for p in eeg_folder_paths if p], desc='Loading EEG into memory'):
            participant_id = folder.parent.parent.parent.name
            ec_files = list(folder.glob('*restEC*.npy'))
            eo_files = list(folder.glob('*restEO*.npy'))

            # This should be an assert or just git rid of it
            if len(ec_files) == 1:
                self.ec_records.append(self._load_record(ec_files[0], participant_id))
            if len(eo_files) == 1:
                self.eo_records.append(self._load_record(eo_files[0], participant_id))

        if not self.ec_records and not self.eo_records:
            raise ValueError('No EEG files were loaded.')

    def _load_record(self, npy_path, participant_id):
        eeg_dict = np.load(npy_path, allow_pickle=True) # btw this is an array
        # labels = np.asarray(eeg_dict['labels'])
        labels = np.array(ALL_CHANNELS_26)  # need to fix
        keep_mask = np.isin(labels, ALL_CHANNELS_26)
        # data = eeg_dict['data'][0, keep_mask, :].astype(np.float32)
        data = np.concatenate(np.unstack(eeg_dict, axis=0), axis=1)

        kept_labels = labels[keep_mask]
        channel_order = [ch for ch in ALL_CHANNELS_26 if ch in set(kept_labels)]
        reorder_idx = [int(np.where(kept_labels == ch)[0][0]) for ch in channel_order]
        data = data[reorder_idx, :]
        kept_labels = kept_labels[reorder_idx]

        # pca_offset = 0
        # pca = PCA(n_components=20)
        # data = pca.fit_transform(data.T)[:, pca_offset:(pca_offset+NUM_CHANNELS)].T

        # ica_offset = 2
        # ica = PCA(n_components=20)
        # data = ica.fit_transform(data.T)[:, ica_offset:(ica_offset+NUM_CHANNELS)].T

        # if data.shape[0] < self.num_channels:
        #     raise ValueError(f'{participant_id} only has {data.shape[0]} EEG channels after filtering.')
        if data.shape[1] < self.window_samples:
            raise ValueError(f'{participant_id} only has {data.shape[1]} samples, need {self.window_samples}.')
        return {
            'participant_id': participant_id,
            'path': str(npy_path),
            'labels': kept_labels,
            'data': data,
            # 'fs': int(eeg_dict['Fs']),
            'fs': 500,
        }

    def __len__(self):
        return self.num_samples

    def _active_records(self):
        if self.condition == 'ec':
            return self.ec_records
        if self.condition == 'eo':
            return self.eo_records
        raise ValueError(f'Unsupported condition: {self.condition}')

    def __getitem__(self, index):
        rng = np.random.default_rng(self.seed + int(index))
        records = self._active_records()
        record = records[int(rng.integers(len(records)))]
        label_to_idx = {label: i for i, label in enumerate(record['labels'])}
        missing = [ch for ch in FIXED_CHANNELS if ch not in label_to_idx]
        if missing:
            raise ValueError(f"{record['participant_id']} is missing channels: {missing}")
        channel_idx = np.array([label_to_idx[ch] for ch in FIXED_CHANNELS], dtype=int)
        max_start = record['data'].shape[1] - self.window_samples
        start = int(rng.integers(0, max_start + 1))
        stop = start + self.window_samples

        # Remove channel filtering for PCA
        # eeg_window = record['data'][channel_idx, start:stop].T.copy()
        eeg_window = record['data'][:, start:stop].T.copy()


        channel_labels = FIXED_CHANNELS.copy()
        return {
            'participant_id': record['participant_id'],
            'condition': self.condition,
            'channel_labels': channel_labels,
            'window_start': start,
            'window_stop': stop,
            'fs': record['fs'],
            'eeg': eeg_window,
        }


dataset = RandomWindowEEGDataset(
    eeg_folder_paths=metadata_df['eeg_folder'].tolist(),
    num_samples=N_RANDOM_WINDOWS,
    num_channels=NUM_CHANNELS,
    window_samples=WINDOW_SAMPLES,
    condition=ACTIVE_CONDITION,
    seed=RNG_SEED,
)

# print('EC recordings loaded:', len(dataset.ec_records))
# print('EO recordings loaded:', len(dataset.eo_records))
# example_sample = dataset[0]
# print('Sample participant:', example_sample['participant_id'])
# print('Sample EEG shape:', example_sample['eeg'].shape)
# print('Sample channels:', example_sample['channel_labels'])


# ## 2. Extracting the embeddings.

# In[5]:


## 0. Some helpful functions. 

# reminder to check this correlation filter
def remove_highly_correlated_columns(df, threshold=0.5, exclude_cols=None):
    exclude_cols = exclude_cols or []
    feature_cols = [c for c in df.columns if c not in exclude_cols]
    corr = df[feature_cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    cols_to_drop = [col for col in upper.columns if any(upper[col] > threshold)]
    return df.drop(columns=cols_to_drop), cols_to_drop


def nppv(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    denom_ppv = tp + fp
    percent_pos = np.mean(y_true == 1)
    if denom_ppv == 0 or percent_pos == 0:
        return 0
    ppv = tp / denom_ppv
    return (ppv / percent_pos) * 100

nppv_scorer = make_scorer(nppv)


# In[6]:


## 0.5 Shared by dynamix_add_embeddings and mantis_add_embeddings (this part used to be duplicated at the bottom of both).
## merges the embeddings with the metadata, builds X / y / groups, runs the correlation filter, and builds the preprocessor.
##   metadata_cols  -> which metadata columns go into X (e.g. add 'drugs')
##   include_ffi    -> also add the neoFFI columns to X
##   feature_regex  -> which embedding columns go into X (None = no embedding columns, metadata only)
def build_model_inputs(sampled_df, feature_regex, metadata_cols=('age', 'gender', 'BDI_pre'), include_ffi=False, corr_threshold=0.5):

    demographic_cols = ['TDBRAIN_ID', 'age', 'gender', 'BDI_pre', 'drugs', RESPONSE_VAR]
    ffi_cols = metadata_df.filter(regex='neoFFI').columns.tolist()
    demographic_cols = demographic_cols + ffi_cols

    model_df = sampled_df.merge(
        metadata_df[demographic_cols],
        left_on='participant_id',
        right_on='TDBRAIN_ID',
        how='inner',
    )
    model_df[RESPONSE_VAR] = model_df[RESPONSE_VAR].astype(float)

    feature_cols = model_df.filter(regex=feature_regex).columns.tolist() if feature_regex is not None else []

    X = model_df[list(metadata_cols) + feature_cols + (ffi_cols if include_ffi else [])].copy()
    # X = model_df[['age', 'gender', 'BDI_pre'] + feature_cols].copy()                         -> defaults
    # X = model_df[['age', 'gender', 'BDI_pre', 'drugs'] + feature_cols].copy()                -> metadata_cols=('age', 'gender', 'BDI_pre', 'drugs')
    # X = model_df[['age', 'gender', 'BDI_pre', 'drugs'] + feature_cols + ffi_cols].copy()     -> metadata_cols=(..., 'drugs'), include_ffi=True
    # X = model_df[['age', 'gender', 'BDI_pre'] + ffi_cols].copy()                             -> feature_regex=None, include_ffi=True

    X['gender'] = X['gender'].map({1.0: 'male', 0.0: 'female'})
    y = model_df[RESPONSE_VAR].astype(float)
    groups = model_df['participant_id'].copy()

    X_reduced, dropped_cols = remove_highly_correlated_columns(
        X,
        threshold=corr_threshold,
        exclude_cols=['gender'],
    )

    onehot_transformer = Pipeline(steps=[
        ('imputer0', SimpleImputer(strategy='constant')),
        ('onehot', OneHotEncoder(sparse_output=False, handle_unknown='ignore')),
    ])
    numeric_transformer = Pipeline(steps=[
        ('imputer2', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('onehot', onehot_transformer, ['gender']),
            ('std', numeric_transformer, [c for c in X_reduced.columns if c != 'gender']),
        ]
    )

    return {
        'X': X,
        'y': y,
        'groups': groups,
        'preprocessor': preprocessor,
        'feature_cols': feature_cols,                 # embedding columns that went into X (before the correlation filter)
        'kept_cols': X_reduced.columns.tolist(),      # columns the preprocessor actually uses (after the correlation filter)
        'dropped_cols': dropped_cols,                 # columns removed by the correlation filter
        'settings': {
            'feature_regex': feature_regex,
            'metadata_cols': list(metadata_cols),
            'include_ffi': include_ffi,
            'corr_threshold': corr_threshold,
        },
    }


# In[7]:


## 1. This is for Dynamix.
# feature_regex='dynamix_wexp_std' is the current choice, feature_regex='dynamix' uses all the dynamix features.
# metadata_cols / include_ffi / corr_threshold are passed through to build_model_inputs (see 0.5).
def dynamix_add_embeddings(feature_regex='dynamix_wexp_std', metadata_cols=('age', 'gender', 'BDI_pre'), include_ffi=False, corr_threshold=0.5, horizon=FORECAST_HORIZON, n_jobs=NUM_CORES):

    model = load_hf_model('dynamix-6d-alrnn-v1.0')
    model.eval()
    forecaster = DynaMixForecaster(model)

    def extract_dynamix_features_from_window(eeg_window, forecaster, horizon=100):
        resample_multiplier = 1

        # pca = PCA(n_components=6)
        # eeg_window = pca.fit_transform(eeg_window)

        eeg_window = scipy.signal.resample(eeg_window, eeg_window.shape[0] * resample_multiplier, axis=0)
        context_ts_tensor = torch.tensor(eeg_window, dtype=torch.float32)
        activation = {}

        def capture(name):
            activation[name] = []
            def hook(module, inputs, output):
                activation[name].append(output.detach())
            return hook

        hooks = [
            forecaster.model.gating_network.register_forward_hook(capture('w_exp')),
            forecaster.model.gating_network.mlp_layer1.register_forward_hook(capture('mlp1')),
            forecaster.model.gating_network.mlp_layer2.register_forward_hook(capture('mlp2')),
            forecaster.model.register_forward_hook(capture('model_out')),
        ]

        with torch.no_grad():
            _ = forecaster.forecast(
                context=context_ts_tensor,
                horizon=horizon,
                preprocessing_method='pos_embedding',
                standardize=True,
                fit_nonstationary=False, # pay attention to this
            )

        for hook in hooks:
            hook.remove()

        feature_names = []
        feature_values = []
        for prefix, array in [
            ('wexp', torch.stack(activation['w_exp']).numpy().squeeze()),
            ('mlp1', torch.stack(activation['mlp1']).numpy().squeeze()),
            ('mlp2', torch.stack(activation['mlp2']).numpy().squeeze()),
            ('modelout', torch.stack(activation['model_out']).numpy().squeeze()),
        ]:

            feature_types = [
                ('std', np.std(array, axis=0)),
                ('mean', np.mean(array, axis=0)),
                # ('cov', np.cov(array.T))
                ]
            for stat_name, summary in feature_types:
                summary = np.asarray(summary)
                flat = summary.reshape(-1)
                if summary.ndim <= 1:
                    names = [f'dynamix_{prefix}_{stat_name}_{i + 1}' for i in range(flat.shape[0])]
                else:
                    names = []
                    for idx in np.ndindex(summary.shape):
                        idx_label = '_'.join(str(i + 1) for i in idx)
                        names.append(f'dynamix_{prefix}_{stat_name}_{idx_label}')
                feature_names.extend(names)
                feature_values.append(flat)

        return np.concatenate(feature_values), feature_names



    sample_rows = []
    feature_names = None
    feature_matrix = []


    # this is because dataset[idx] gets a random window so I just gotta make sure it matches up
    dataset_extracted = [dataset[idx] for idx in range(len(dataset))]

    res = Parallel(n_jobs=n_jobs)(delayed(extract_dynamix_features_from_window)(
        dataset_extracted[idx]['eeg'], forecaster, horizon=horizon) for idx in tqdm(range(len(dataset)), desc='Generating Forecasts'))

    for idx in range(len(dataset)):
        sample = dataset_extracted[idx]
        # feature_values, names = extract_dynamix_features_from_window(sample['eeg'], forecaster, horizon=FORECAST_HORIZON)
        feature_values, names = res[idx]

        if feature_names is None:
            feature_names = names
        feature_matrix.append(feature_values)
        sample_rows.append({
            'sample_index': idx,
            'participant_id': sample['participant_id'],
            'condition': sample['condition'],
            'channel_labels': ','.join(sample['channel_labels']),
            'window_start': sample['window_start'],
            'window_stop': sample['window_stop'],
            'fs': sample['fs'],
        })

    sample_meta_df = pd.DataFrame(sample_rows)
    dynamix_feature_df = pd.DataFrame(np.vstack(feature_matrix), columns=feature_names)
    sampled_df = pd.concat([sample_meta_df, dynamix_feature_df], axis=1) # sample_index	participant_id	condition	channel_labels	window_start	window_stop	fs	dynamix_wexp_std_1	dynamix_wexp_std_2	dynamix_wexp_std_3 .....


    # merge with metadata, build X / y / groups, correlation filter, preprocessor (see 0.5)
    bundle = build_model_inputs(
        sampled_df,
        feature_regex=feature_regex,
        metadata_cols=metadata_cols,
        include_ffi=include_ffi,
        corr_threshold=corr_threshold,
    )
    bundle['settings'].update({
        'encoder': 'dynamix',
        'horizon': horizon,
        'n_jobs': n_jobs,
    })

    return bundle # keys: X, y, groups, preprocessor, feature_cols, kept_cols, dropped_cols, settings


# In[8]:


## 2. This is for Mantis. 

# i wrote this function, claude pointed out regex and reshape/shaping errors which i fixed.
# metadata_cols / include_ffi / corr_threshold are passed through to build_model_inputs (see 0.5).
def mantis_add_embeddings(mantis_name, mantis_layer, mantis_output_token_preference, metadata_cols=('age', 'gender', 'BDI_pre'), include_ffi=False, corr_threshold=0.5, n_jobs=NUM_CORES): # output preference is cls or combined as an str

    # 2 CORES, n_jobs


    # model = load_hf_model('dynamix-6d-alrnn-v1.0')
    # model.eval()
    # forecaster = DynaMixForecaster(model)

    device = "cpu" # set device set this to cuda after i rerun this stuff with new job sh

    if mantis_name == "mantisv1":
        network = MantisV1(device=device, return_transf_layer=mantis_layer, output_token=mantis_output_token_preference) # return transfr layer 0 - 5 (so 0 1 2 3 4 5), 5 is the last layer
        network = network.from_pretrained("paris-noah/Mantis-8M")
    elif mantis_name == "mantisplus":
        network = MantisV1(device=device, return_transf_layer=mantis_layer, output_token=mantis_output_token_preference)
        network = network.from_pretrained("paris-noah/MantisPlus")
    elif mantis_name == "mantisv2":
        network = MantisV2(device=device, return_transf_layer=mantis_layer, output_token=mantis_output_token_preference)
        network = network.from_pretrained("paris-noah/MantisV2")

    model = MantisTrainer(device=device, network=network)




    def extract_mantis_features_from_window(eeg_window, model):

        # pca = PCA(n_components=6)
        # eeg_window = pca.fit_transform(eeg_window)
        eeg_window = eeg_window.T # because the original dataset get_item method transposes it, which is the default for DYNAMIX but not MANTIS so i have to revert it back to (c, t)
        # so it is (6,5000) or something

        # context_ts_tensor = torch.tensor(eeg_window, dtype=torch.float32) # mantis accepts numpy arrays as input

        context_ts_tensor = np.reshape(eeg_window, (1, *eeg_window.shape))

        def resize(X):
            # F is torch.nn.functional, imported in the imports cell in Part 0.
            X_scaled = F.interpolate(torch.tensor(X, dtype=torch.float), size=512, mode='linear', align_corners=False) # interpolate to seqlen of 512
            return X_scaled.numpy()


        window_resized = resize(context_ts_tensor)
        embeddings = model.transform(window_resized)
        embeddings_without_batch_dim_1_so_it_is_now_1d = np.squeeze(embeddings)

        embedding_column_amount = embeddings_without_batch_dim_1_so_it_is_now_1d.shape[0]
        feature_names = []
        for i in range(embedding_column_amount):
            feature_names.append(f'{mantis_name} dimension {i}')

        return embeddings_without_batch_dim_1_so_it_is_now_1d, feature_names



    sample_rows = []
    feature_names = None
    feature_matrix = []

    dataset_extracted = [dataset[idx] for idx in range(len(dataset))]


    # res = Parallel(n_jobs=50)(delayed(extract_mantis_features_from_window)(
    #     dataset[idx]['eeg'], model) for idx in tqdm(range(len(dataset)), desc='Generating Embeddings'))

    res = Parallel(n_jobs=n_jobs)(delayed(extract_mantis_features_from_window)(
        dataset_extracted[idx]['eeg'], model) for idx in tqdm(range(len(dataset)), desc='Generating Embeddings'))

    for idx in range(len(dataset)):
        sample = dataset_extracted[idx]
        # feature_values, names = extract_dynamix_features_from_window(sample['eeg'], forecaster, horizon=FORECAST_HORIZON)
        feature_values, names = res[idx]

        if feature_names is None:
            feature_names = names
        feature_matrix.append(feature_values)
        sample_rows.append({
            'sample_index': idx,
            'participant_id': sample['participant_id'],
            'condition': sample['condition'],
            'channel_labels': ','.join(sample['channel_labels']),
            'window_start': sample['window_start'],
            'window_stop': sample['window_stop'],
            'fs': sample['fs'],
        })

    sample_meta_df = pd.DataFrame(sample_rows)
    dynamix_feature_df = pd.DataFrame(np.vstack(feature_matrix), columns=feature_names)
    sampled_df = pd.concat([sample_meta_df, dynamix_feature_df], axis=1) # sample_index	participant_id	condition	channel_labels	window_start	window_stop	fs	dynamix_wexp_std_1	dynamix_wexp_std_2	dynamix_wexp_std_3 .....


    # merge with metadata, build X / y / groups, correlation filter, preprocessor (see 0.5)
    bundle = build_model_inputs(
        sampled_df,
        feature_regex=f'{mantis_name}',
        metadata_cols=metadata_cols,
        include_ffi=include_ffi,
        corr_threshold=corr_threshold,
    )
    bundle['settings'].update({
        'encoder': mantis_name,
        'layer': mantis_layer,
        'output_token': mantis_output_token_preference,
        'n_jobs': n_jobs,
    })

    return bundle # keys: X, y, groups, preprocessor, feature_cols, kept_cols, dropped_cols, settings


# ## 3. Setting up the cross validation and ml evaluation pipeline

# In[9]:


## Group CV, which stratifies across subjects and across classes.
def make_group_cv(sample_groups, sample_targets, n_splits, random_state): # this n_splits = 4, because remember train, eval, test. not just train and eval.
    unique_df = pd.DataFrame({
        'participant_id': sample_groups,
        'target': sample_targets,
    }).drop_duplicates('participant_id').reset_index(drop=True)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    cv_splits = []
    sample_groups = sample_groups.reset_index(drop=True)
    for train_group_idx, val_group_idx in splitter.split(unique_df['participant_id'], unique_df['target']):
        train_group_ids = set(unique_df.iloc[train_group_idx]['participant_id'])
        val_group_ids = set(unique_df.iloc[val_group_idx]['participant_id'])
        train_idx = np.flatnonzero(sample_groups.isin(train_group_ids).to_numpy())
        val_idx = np.flatnonzero(sample_groups.isin(val_group_ids).to_numpy())
        cv_splits.append((train_idx, val_idx))
    return cv_splits


# The actual ML pipeline function which takes in the input data X, y labels, and the algorithm such as L1 or L2 Logistic Regression to use for evaluation.

# In[10]:


def MLpipe_SKFold(X, y, groups, preprocessor, ML_algo, param_grid, model_name, eval_metric, num_states=5, do_permutation_test=False):
    '''
    Pipeline with:
        Splitting method -- StratifiedKFold
        Evaluation metric -- Depends on input
    '''

    train_scores = []
    test_scores = []
    best_models = []
    best_params = []
    cv_scores = []
    perm_scores_list = []
    perm_pvalues = []
    baseline_scores = []

    print(f"\n=== Training {model_name} ({eval_metric}) ===")

    for i in tqdm(range(num_states)):
        # define random state
        random_state = 29*(i+1)

        # --- SPLIT ---
        participant_targets = pd.DataFrame({
            'participant_id': groups,
            'target': y,
        }).drop_duplicates('participant_id').reset_index(drop=True)


        train_participants, test_participants = train_test_split(
                participant_targets['participant_id'],
                test_size=0.1,
                stratify=participant_targets['target'],
                random_state=random_state,
            )

        train_mask = groups.isin(set(train_participants))
        test_mask = groups.isin(set(test_participants))

        X_train = X.loc[train_mask].reset_index(drop=True)
        y_train = y.loc[train_mask].reset_index(drop=True)

        train_groups = groups.loc[train_mask].reset_index(drop=True)

        X_test = X.loc[test_mask].reset_index(drop=True)
        y_test = y.loc[test_mask].reset_index(drop=True)






        # construct kfold object
        # kf = StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state)
        cv_splits = make_group_cv(train_groups, y_train, n_splits=4, random_state=random_state)

        # --- PREPROCESS---
        # main preprocessor is fed into function as "preprocessor"
        final_scaler = StandardScaler()

        # --- PIPELINE & GRID SEARCH ---
        pipeline = make_pipeline(preprocessor, ML_algo)
        if eval_metric == "nppv":
            scoring_func = nppv_scorer
        else:
            scoring_func = eval_metric    

        grid = GridSearchCV(pipeline, param_grid=param_grid, cv=cv_splits, scoring=scoring_func, return_train_score=True, n_jobs=NUM_CORES, verbose=0) # 2 CORES
        grid.fit(X_train, y_train)
        results = pd.DataFrame(grid.cv_results_)
        # print("\nGrid search results:\n", results)

        # --- BEST MODEL & SCORES ---
        best_model = grid.best_estimator_
        best_models.append(best_model)
        # print(f"Random state {random_state}: {grid.best_params_}")
        best_params.append(grid.best_params_)

        # train score
        train_score = grid.cv_results_['mean_train_score'][grid.best_index_]
        train_scores.append(train_score)


        majority_class = Counter(y_test).most_common(1)[0][1]
        maj_class_proportion = majority_class / len(y_test)
        positive_class_amount = np.mean(y_test)



        # test score
        y_test_pred = best_model.predict(X_test)
        if eval_metric == "accuracy":
            best_test_score = accuracy_score(y_test, y_test_pred)
            baseline_scores.append(maj_class_proportion)
        elif eval_metric == "precision":
            best_test_score = precision_score(y_test, y_test_pred, average="macro")
            baseline_scores.append(positive_class_amount)
        elif eval_metric == "f1_macro":
            best_test_score = f1_score(y_test, y_test_pred, average="macro")
            baseline_scores.append(maj_class_proportion / (1+maj_class_proportion))
        elif eval_metric == "f1_weighted":
            best_test_score = f1_score(y_test, y_test_pred, average="weighted")
            baseline_scores.append((2 * maj_class_proportion**2) / (1+maj_class_proportion))
        elif eval_metric == "nppv":
            best_test_score = nppv(y_test, y_test_pred)
            tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
            baseline_scores.append(100)

        else:
            raise ValueError("Evaluation metric not handled in this pipeline.") 
        test_scores.append(best_test_score)

        # --- OPTIONAL PERMUTATION TEST ---
        if do_permutation_test:
            cv_score, perm_scores, p_value = permutation_test_score(
                best_model,
                X_other,
                y_other,
                scoring=scoring_func,
                cv=cv_splits,
                n_permutations=1000,
                random_state=random_state,
                n_jobs=-1
            )
            # cv_scores.append(cv_score)
            # perm_scores_list.append(perm_scores)
            # perm_pvalues.append(p_value)
            # print(f"    Permutation CV score: {cv_score:.4f} | p-value: {p_value:.4f}")

    # compute mean baseline
    mean_baseline = np.mean(baseline_scores)

    # --- SAVE RESULTS ---
    # file_path = os.path.join(f'../../results/{conditions}/{model_name}_{eval_metric}_{response_var}.save')
    # with open(file_path, 'wb') as file:
    #     pickle.dump((best_models, test_scores), file)

    return (
        train_scores,
        test_scores,
        best_models,
        best_params,
        mean_baseline,
        cv_scores if do_permutation_test else None,
        perm_scores_list if do_permutation_test else None,
        perm_pvalues if do_permutation_test else None
        ,
    )


# Evaluate function, using L1 and L2 Logistic Regression

# In[11]:


# define model algorithms and parameter grids
models = {
    # 'SimpleLogisticRegression': (
    #     LogisticRegression(solver='saga', class_weight='balanced', max_iter=1000000), {} 
    # ),
    'L1LogisticRegression': (
        LogisticRegression(solver='saga', class_weight='balanced', max_iter=1000000),
        {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
         'logisticregression__l1_ratio': [1]}
    ),
    'L2LogisticRegression': (
        LogisticRegression(solver='saga', class_weight='balanced', max_iter=1000000),
        {'logisticregression__C': [0.001, 0.01, 0.1, 1, 10, 100, 1000],
         'logisticregression__l1_ratio': [0]}
    ),

    # 'ElasticNet': (
    #     LogisticRegression(solver='saga', class_weight='balanced', max_iter=100000000),
    #     {'logisticregression__C': [0.0001, 0.001, 0.01, 0.1, 1],
    #      'logisticregression__l1_ratio': [0.0001, 0.001, 0.01, 0.1, 1]}
    # ),

    # 'SupportVectorClassifier': (
    #     SVC(probability=True),
    #     {'svc__C': [0.0001, 0.001, 0.01, 0.1, 1],
    #      'svc__gamma': [0.001, 0.01, 0.1],
    #      'svc__kernel': ['rbf']
    #     }
    # ),
}

def model_evaluate(name_of_model, mantis_layer=None, mantis_cls_or_combined_output_token=None, models=models, eval_metric='nppv', n_random_states=N_RANDOM_STATES, embedding_kwargs=None):
    embedding_kwargs = embedding_kwargs or {}
    if name_of_model == "mantisv1" or name_of_model == "mantisv2" or name_of_model == "mantisplus":
        bundle = mantis_add_embeddings(name_of_model, mantis_layer, mantis_cls_or_combined_output_token, **embedding_kwargs)
    elif name_of_model == "dynamix":
        bundle = dynamix_add_embeddings(**embedding_kwargs)
    else:
        raise ValueError("You used an incorrect name for the encoder model to extract embeddings from and add it to the metadata table.")
    X, y, preprocessor, groups = bundle['X'], bundle['y'], bundle['preprocessor'], bundle['groups']

    # every setting that produced this run (encoder + embedding settings + classifier hyperparameter grids)
    config = {
        'encoder': name_of_model,
        'layer': mantis_layer,
        'output_token': mantis_cls_or_combined_output_token,
        'eval_metric': eval_metric,
        'n_random_states': n_random_states,
        'classifiers': {model_name: {'estimator': repr(algo), 'param_grid': param_grid} for model_name, (algo, param_grid) in models.items()},
        'embedding_settings': bundle['settings'],
        'kept_cols': bundle['kept_cols'],
        'dropped_cols': bundle['dropped_cols'],
    }
    config_label = f"{name_of_model} | layer {mantis_layer} | {mantis_cls_or_combined_output_token}"

    summary_acc = {}
    perm_plot_data = {}
    per_split = {}
    for model_name, (algo, param_grid) in models.items():
        train_scores, test_scores, best_models, best_params, mean_baseline, cv_scores, perm_scores_list, perm_pvalues = MLpipe_SKFold(X, y, groups, preprocessor, algo, param_grid, model_name, eval_metric, num_states=n_random_states)

        # clean print of scores
        train_scores_clean = [round(float(s), 4) for s in train_scores]
        test_scores_clean = [round(float(s), 4) for s in test_scores]
        # cv_scores_clean = [round(float(s), 4) for s in cv_scores]
        # perm_pvalues_clean = [round(float(p), 4) for p in perm_pvalues]

        print(f"[{config_label} | {model_name}] Train Score: {np.mean(train_scores_clean):.2f} ± {np.std(train_scores_clean):.3f}")
        print(f"[{config_label} | {model_name}] Test Score: {np.mean(test_scores_clean):.2f} ± {np.std(test_scores_clean):.3f}")

        summary_acc[model_name] = (
            np.mean(train_scores),
            np.mean(test_scores),
            np.std(test_scores),
        )

        # the raw per-split outputs of MLpipe_SKFold (one entry per random state)
        per_split[model_name] = {
            'train_scores': train_scores,
            'test_scores': test_scores,
            # 'best_models': best_models, # commented out: the fitted pipelines take up most of the memory (~2 GB+ over the sweep), and the scores above don't need them
            'mean_baseline': mean_baseline,
            'best_params': best_params # C and l1 ratio for plotting or analysis purposes or whatever
        }

        perm_plot_data[model_name] = (cv_scores, perm_scores_list, perm_pvalues)
    return {
        'config': config,
        'summary': summary_acc,         # {classifier: (mean train, mean test, std test)}
        'per_split': per_split,         # {classifier: {train_scores, test_scores, mean_baseline, best_params}}
        'perm_plot_data': perm_plot_data, # perm one if not testing will have None None None for each entry
    }


# Evaluate it now.

# In[12]:


# here's a small test.

if RUN_TEST == True:
    data_one_model = {} # results record for each run, keyed by (model name, layer, token)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
    folder_path = results_path / f'{timestamp}'
    os.makedirs(folder_path, exist_ok=True)


    data_one_model[("mantisv2", 5, "combined")] = model_evaluate(
        "mantisv2",
        5,
        "combined",
        eval_metric=EVAL_METRIC, # nppv
        n_random_states=3, #
        embedding_kwargs=EMBEDDING_KWARGS,
    )
    file_path = os.path.join(folder_path, f'{"mantisv2"}_{5}_{"combined"}')
    with open(f'{file_path}.pkl', "wb") as file:
        pickle.dump(data_one_model[("mantisv2",5, "combined")], file)


# In[13]:


# file_path = os.path.join(folder_path, f'{"mantisv2"}_{5}_{"combined"}')
# with open(f'{file_path}.pkl', "wb") as file:
#     pickle.dump(data_one_model[("mantisv2",5, "combined")], file)


# In[ ]:


# I'm gonna test the different mantises here. for each mantis model, for each layer index, for either cls or combined token strategy output embeddings: evaluate.
# the sweep settings (ENCODERS, LAYERS, OUTPUT_TOKENS, EVAL_METRIC, N_EVAL_RANDOM_STATES, EMBEDDING_KWARGS) are set in the cell above.

if RUN_TEST is not True:
    data_for_the_models = {} # results record for each run, keyed by (model name, layer, token) e.g. data_for_the_models[("mantisv1", 0, "cls_token")]

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") # only if starting a completely new, full sweep
    folder = results_path / f'{timestamp}'
    os.makedirs(folder, exist_ok=True)

    # for name_of_model in ENCODERS:
    #     for mantis_layer in LAYERS: # 0 1 2 3 4 5
    #         for mantis_cls_or_combined_output_token in OUTPUT_TOKENS: # also can be mean token!
    #             data_for_the_models[(name_of_model, mantis_layer, mantis_cls_or_combined_output_token)] = model_evaluate(
    #                 name_of_model,
    #                 mantis_layer,
    #                 mantis_cls_or_combined_output_token,
    #                 eval_metric=EVAL_METRIC,
    #                 n_random_states=N_EVAL_RANDOM_STATES,
    #                 embedding_kwargs=EMBEDDING_KWARGS,
    #             )
    #             file_path = os.path.join(folder_path, f'{name_of_model}_{mantis_layer}_{mantis_cls_or_combined_output_token}')
    #             with open(f'{file_path}.pkl', "wb") as file:
    #                 pickle.dump(data_for_the_models[(name_of_model, mantis_layer, mantis_cls_or_combined_output_token)], file)

    # 1. Add all configs to list, indexed by its CONFIG variable index
    configs = []
    for name_of_model in ENCODERS:
        for mantis_layer in LAYERS: # 0 1 2 3 4 5
            for mantis_cls_or_combined_output_token in OUTPUT_TOKENS: # also can be mean token!
                configs.append((name_of_model, mantis_layer, mantis_cls_or_combined_output_token))

    if CONFIG < len(configs) and CONFIG >= 0:
        the_encoder, the_layer, the_token = configs[CONFIG]

        # folder_path = Path(PATH_RESULT) / f'{the_encoder}_{the_layer}_{the_token}'
        file_path = os.path.join(folder, f'{the_encoder}_{the_layer}_{the_token}')
        if not Path(f'{file_path}.pkl').exists():

            result = model_evaluate(
                                the_encoder,
                                the_layer,
                                the_token,
                                eval_metric=EVAL_METRIC,
                                n_random_states=N_EVAL_RANDOM_STATES,
                                embedding_kwargs=EMBEDDING_KWARGS,
                            )
            with open(f'{file_path}.pkl', "wb") as file:
                pickle.dump(result, file)
        else:
            print(f'Config {the_encoder}_{the_layer}_{the_token} SKIPPED, already exists.')
    else:
        print(f'Config is not from 0 to 53.')







    # I'm not gonna test dynamix here.

