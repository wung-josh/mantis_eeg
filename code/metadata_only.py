## Script for L1 and L2 baselines, ONLY metadata, without the concatenated mantis embeddings. Should be very short in comparison to the full pipeline.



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






# now the code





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

NUM_CORES = 1 # or -1 meaning all cores available for the machine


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

metadata_df = load_metadata()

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




# the embedding/features functions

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



## 2. 


# line up the parameters in order
def metadata(metadata_cols=('age', 'gender', 'BDI_pre'), include_ffi=False, corr_threshold=1, n_jobs=NUM_CORES): # output preference is cls or combined as an str

    # 2 CORES, n_jobs


    # model = load_hf_model('dynamix-6d-alrnn-v1.0')
    # model.eval()
    # forecaster = DynaMixForecaster(model)


    sample_rows = []

    dataset_extracted = [dataset[idx] for idx in range(len(dataset))]


    # res = Parallel(n_jobs=50)(delayed(extract_mantis_features_from_window)(
    #     dataset[idx]['eeg'], model) for idx in tqdm(range(len(dataset)), desc='Generating Embeddings'))


    for idx in range(len(dataset)):
        sample = dataset_extracted[idx]
        # feature_values, names = extract_dynamix_features_from_window(sample['eeg'], forecaster, horizon=FORECAST_HORIZON)
        sample_rows.append({
            'sample_index': idx,
            'participant_id': sample['participant_id'],
            'condition': sample['condition'],
            'channel_labels': ','.join(sample['channel_labels']),
            'window_start': sample['window_start'],
            'window_stop': sample['window_stop'],
            'fs': sample['fs'],
        })

    sampled_df = pd.DataFrame(sample_rows)


    # merge with metadata, build X / y / groups, correlation filter, preprocessor (see 0.5)
    bundle = build_model_inputs(
        sampled_df,
        feature_regex=f'{"Metadata"}',
        metadata_cols=metadata_cols,
        include_ffi=include_ffi,
        corr_threshold=corr_threshold,
    )
    bundle['settings'].update({
        'encoder': "None",
        'layer': "None",
        'output_token': "None",
        'n_jobs': n_jobs,
    })

    return bundle # keys: X, y, groups, preprocessor, feature_cols, kept_cols, dropped_cols, settings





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

def evaluate(eval_metric, n_random_states, embedding_kwargs=None):
    embedding_kwargs = embedding_kwargs or {}
    bundle = metadata(**embedding_kwargs)
    X, y, preprocessor, groups = bundle['X'], bundle['y'], bundle['preprocessor'], bundle['groups']

    # every setting that produced this run (encoder + embedding settings + classifier hyperparameter grids)
    config = {
        'encoder': "Metadata",
        'layer': "None",
        'output_token': "None",
        'eval_metric': eval_metric,
        'n_random_states': n_random_states,
        'classifiers': {model_name: {'estimator': repr(algo), 'param_grid': param_grid} for model_name, (algo, param_grid) in models.items()},
        'embedding_settings': bundle['settings'],
        'kept_cols': bundle['kept_cols'],
        'dropped_cols': bundle['dropped_cols'],
    }
    config_label = f"{"Metadata"}"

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






timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") # only if starting a completely new, full sweep
folder = results_path / f'{timestamp}'
os.makedirs(folder, exist_ok=True)

file_path = os.path.join(folder, f'{"baseline"}')
if not Path(f'{file_path}.pkl').exists():

    result = evaluate(
                        eval_metric=EVAL_METRIC,
                        n_random_states=N_EVAL_RANDOM_STATES,
                        embedding_kwargs=EMBEDDING_KWARGS
                    )
    with open(f'{file_path}.pkl', "wb") as file:
        pickle.dump(result, file)
else:
    print(f'SKIPPED, already exists.')

