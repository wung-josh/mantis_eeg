#!/usr/bin/env python
# coding: utf-8

# # Exploratory Data Analysis (EDA)
# 
# Start with a single subject. Compute PSD, and plot the spectra. Compute other variables as well.
# 
# Then extend it to more subjects.

# ## Part 0: Imports
# Install any dependencies with "pixi add _" where _ is the dependency, in the terminal. Then add it here as an import (such as MNE which I will do).

# In[ ]:


import sys
from pathlib import Path
from datetime import datetime
import pickle

REPO_ROOT = Path.cwd().resolve().parents[0]
sys.path.append(str(REPO_ROOT / 'externals' / 'DynaMix-python'))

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

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

import matplotlib.pyplot as plt

import mne

pd.set_option('display.max_columns', 200)


# ## Part 1: Information

# In[ ]:


## VARIABLES
ALL_CHANNELS_26 = [
    'Fp1', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC3', 'FCz', 'FC4',
    'T7', 'C3', 'Cz', 'C4', 'T8', 'CP3', 'CPz', 'CP4', 'P7', 'P3',
    'Pz', 'P4', 'P8', 'O1', 'Oz', 'O2',
]

EEG_ROOT = Path('/oscar/data/sjones/shared/TDBRAIN_v3/TDBRAIN_Dataset_V3_1')
METADATA_PATH = REPO_ROOT / 'data' / 'TDBRAIN_participants_V3.xlsx'

# eyes closed
ACTIVE_CONDITION = 'ec'

# remitter
RESPONSE_VAR = 'Remitter'

N_RANDOM_WINDOWS = 160 * 10
NUM_CHANNELS = 6
# FIXED_CHANNELS = ['Fz', 'Pz', 'Oz']
FIXED_CHANNELS = ['Fz', 'FCz', 'Pz', 'Oz', 'Cz', 'F7']
# FIXED_CHANNELS = ['FC3', 'FCz', 'FC4']
WINDOW_SAMPLES = 5000
FORECAST_HORIZON = 1000
N_RANDOM_STATES = 100
RNG_SEED = 29


# In[ ]:


## 1. LOAD THE METADATA INFORMATION THAT WE CARE ABOUT.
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


## 2. LOAD THE METADATA THAT WE CARE ABOUT USING THE FUNCTION ABOVE. THERE ARE NOW PATH COLUMNS TO THE NP FILES. REMITTER AND RESPONDER ARE BOTH STILL COLUMNS.
metadata_df = load_metadata()
# just displaying the columns, and a shortened table:
print(metadata_df.columns.tolist())
metadata_df[['TDBRAIN_ID', 'age', 'gender', 'BDI_pre', RESPONSE_VAR]].head()
# loads the metadata table. below are some cols, but it has everything + the direct numpy paths to both ec and eo which i can load in with np.load for each subject


# In[ ]:


first_path = metadata_df['ec_eeg_path'].values[0] # values turns it into an array
#metadata_df['ec_eeg_path'][0] # works too

first_data = np.load(first_path)
first_data.shape #(epochs, channels, time_steps)

num_epochs, num_channels, num_time = first_data.shape
print(first_data.shape)


# In[ ]:


def nppv(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    denom_ppv = tp + fp
    percent_pos = np.mean(y_true == 1)
    if denom_ppv == 0 or percent_pos == 0:
        return 0
    ppv = tp / denom_ppv
    return (ppv / percent_pos) * 100

nppv_scorer = make_scorer(nppv)


# ### Plot 1: Channels vs Time Steps.
# (y-axis is not significant in terms of actual values reflected, but patterns are)

# In[ ]:


scale = 2e-5
epoch_idx = 1
offset = np.arange(0, num_channels).reshape(-1,1) * scale
plt.figure(figsize=(20,10))
_ = plt.plot((first_data[epoch_idx, :, :] + offset).T)
_ = plt.yticks(offset.squeeze(), ALL_CHANNELS_26)


# # Part 2: Mantis
# 
# This applies to any model, but assume that mantis is a feature extractor which produces embeddings for each patient.
# Thus, concatenate the embedding for each patient to the metadata. Then pass into a standard classifier such as a SVM or linear probe.
# 
# The first step is to setup a cross-validated classification pipeline to use mantis (or any model for that fact).

# In[ ]:


## 1. IMPORT MANTIS AND ITS TRAINER
from mantis.architecture import MantisV1, MantisV2, Mantis8M #MANTIS V2
from mantis.trainer import MantisTrainer #TRAINER

# Initialize network
device = 'cpu'
networkV2 = MantisV2(device=device)
networkV2 = networkV2.from_pretrained("paris-noah/MantisV2") # load pre-trained weights (on CauKer)

# Initialize Trainer (e.g. for MantisV2)
model = MantisTrainer(device=device, network=networkV2)


## Use this on both X_train and X_test. Interpolates to seq_len = 512 if seq_len is not a multiple of 32.
def resize(X):
    # F is torch.nn.functional, imported in the imports cell in Part 0.
    X_scaled = F.interpolate(torch.tensor(X, dtype=torch.float), size=512, mode='linear', align_corners=False)
    return X_scaled.numpy()

## The thing is, the table is being used as the data. Training and testing? Training are some subjects (perhaps 0.8 of the total) and testing are other subjects (perhaps 0.2).
## Thus, this function should be used for the EEG data, before pushing it through mantis. Each participants' EEG! Zero-shot feature extraction.


# (EEG) Dataset Class, with a __get_item__ function.

# In[ ]:


## seed, active condition,
class RandomWindowEEGDataset(Dataset):
    def __init__(self, eeg_folder_paths, num_samples, num_channels=6, window_samples=10_000, condition='ec', seed=29):
        if num_channels > 6:
            raise ValueError('num_channels must be <= 6 to match the DynaMix model family used here.')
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
        eeg_dict = np.load(npy_path, allow_pickle=True)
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

        pca_offset = 0
        pca = PCA(n_components=20)
        data = pca.fit_transform(data.T)[:, pca_offset:(pca_offset+NUM_CHANNELS)].T

        # ica_offset = 2
        # ica = PCA(n_components=20)
        # data = ica.fit_transform(data.T)[:, ica_offset:(ica_offset+NUM_CHANNELS)].T

        if data.shape[0] < self.num_channels:
            raise ValueError(f'{participant_id} only has {data.shape[0]} EEG channels after filtering.')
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

# So this dataset has the active condition, but I can still access both ec and eo data from it.
# Num channels, num windows/samples, and eeg folder paths are arguments to the constructor, as well as seed and condition. 
# need to clarify what num channels (picking 6 channels only), num windows/samples, num_samples (random windows), condition, means in the code.
print('EC recordings loaded:', len(dataset.ec_records))
print('EO recordings loaded:', len(dataset.eo_records))
example_sample = dataset[0]
print('Sample participant:', example_sample['participant_id'])
print('Sample EEG shape:', example_sample['eeg'].shape)
print('Sample channels:', example_sample['channel_labels'])


# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# 
# 
# ## PHASE ONE: minimal pipeline
# For all subjects, make a matrix mantis can look at. I have to pick one random epoch from each subject. Then after subjects, I concatenate, so (n_subjects, channels,time_steps)
# and then I can split into train and test or 5-fold cv.
# 
# NOTE: A classification head is fine-tuned on 5-fold Stratified CV 

# In[ ]:


## Create the matrix and make sure that to interpolate the last dimension, seq_len, to 512.
# 1. Make the matrix, and split into train and test.
# 2. interpolate (1) train and (2) test data IN THE CV LOOP


rng = np.random.default_rng(seed=0)

def get_random_epoch(path):
    arr = np.load(path, mmap_mode="r")
    return np.array(arr[rng.integers(arr.shape[0])]) # any random integer picked from however many epochs that subject has

epochs_one_per_subject = [get_random_epoch(path) for path in metadata_df['ec_eeg_path']]

X = np.stack(epochs_one_per_subject, axis=0)
labels = metadata_df[RESPONSE_VAR].to_numpy()
print(labels.shape, np.max(labels), np.min(labels), type(labels))
print(X.shape, type(X))

## SECOND SECTION: fine-tuning a classification head, 5-fold CV with StratifiedKFold (balanced classes)

def init_optimizer(params): return torch.optim.AdamW(
    params, lr=2e-4, betas=(0.9, 0.999), weight_decay=0.05) # Adam is called in the fold loop when fitting the model

fine_tuning_type = 'head'

def StratifiedCVFive(network):
    model_current = MantisTrainer(device=device, network=network)

    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=0) # seed 0 for reproducibility

    acc_list = []
    for fold, (train_idx, val_idx) in enumerate(kfold.split(X,labels)):
        X_train, y_train = X[train_idx], labels[train_idx]
        X_val, y_val = X[val_idx], labels[val_idx]

        X_train, X_val = resize(X_train), resize(X_val) # reshape each one to fit 512.

        # fine-tune the model, CLASSIFICATION HEAD ONLY
        model_current.fit(X_train, y_train, num_epochs=100,
                    fine_tuning_type=fine_tuning_type, init_optimizer=init_optimizer) #X_train, y_train, num_epochs=100, 'head', Adam

        # predict labels
        y_pred = model_current.predict(X_val)
        acc = np.mean(y_pred==y_val)
        acc_list.append(acc)
        print(f'Fold: {fold+1} Accuracy: {acc:.3f}')
        print("X_train dims: ", X_train.shape)
        print("X_test dims: ", X_val.shape)

    print(f'Final accuracy: {np.mean(acc_list):.3f}')


networkV1 = MantisV1(device=device)
networkV1 = networkV1.from_pretrained("paris-noah/Mantis-8M") # original mantis checkpoint

networkPlus = MantisV1(device=device)
networkPlus = networkPlus.from_pretrained("paris-noah/MantisPlus")

networks = [networkV2, networkV1, networkPlus]
network_names = ["MantisV2", "MantisV1", "MantisPlus"]
for network, name in zip(networks, network_names):
    print(f'\n{name} performance:')
    StratifiedCVFive(network)

## now do both output token and output token + mean non-classification token
## also this might be overfitting so add regularization if i can find it crank it up high

## pca reduction on tokens? or not. anyways -> simpel classifier, log reg


# In[ ]:


## 2. Now evaluate accuracy at each layer, Random Forest classifier


results_path = REPO_ROOT / "results"
timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f")
folder_path = results_path / f'{timestamp}'
os.makedirs(folder_path, exist_ok=True)





def evalute_model(network, layer_idx, name, output_token):
    model = MantisTrainer(device=device, network=network) # init trainer


    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=0) # seed 0 for reproducibility
    acc_list = []
    nppv_list = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(X,labels)):
        X_train, y_train = X[train_idx], labels[train_idx]
        X_val, y_val = X[val_idx], labels[val_idx]

        X_train, X_val = resize(X_train), resize(X_val) # reshape each one to fit 512.
        Z_train = model.transform(X_train)
        Z_val = model.transform(X_val)

        # # fine-tune the model, CLASSIFICATION HEAD ONLY
        # model.fit(X_train, y_train, num_epochs=100,
        #             fine_tuning_type=fine_tuning_type, init_optimizer=init_optimizer) #X_train, y_train, num_epochs=100, 'head', Adam

        predictor = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
        predictor.fit(Z_train, y_train)



        y_pred = predictor.predict(Z_val)

        # predict labels
        acc = np.mean(y_pred==y_val)
        acc_list.append(acc)

        nppv_score = nppv(y_val, y_pred)
        nppv_list.append(nppv_score)
        print(f'\nFold: {fold+1} Accuracy: {acc:.3f} nPPV: {nppv_score:.3f}')
        print("X_train dims: ", X_train.shape)
        print("X_test dims: ", X_val.shape)

    print(f'5-Fold CV Accuracy at the layer {layer_idx}: {np.mean(acc_list):.3f}')
    print(f'5-Fold CV Accuracy std at the layer {layer_idx}: {np.std(acc_list):.3f}')
    print(f'5-Fold CV nPPV at the layer {layer_idx}: {np.mean(nppv_list):.3f}')
    print(f'5-Fold CV nPPV std at the layer {layer_idx}: {np.std(nppv_list):.3f}')

    return {
        "accuracy" : np.mean(acc_list),
        "accuracy std" : np.std(acc_list),
        "nppv" : np.mean(nppv_list),
        "nppv std" : np.std(nppv_list)
    }




    # now i want to save it in the files





    # Z_train = model.transform(X_train)
    # Z_test = model.transform(X_test)

    # predictor = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
    # predictor.fit(Z_train, y_train)

    # y_pred = predictor.predict(Z_test)
    # print(f'Accuracy at the layer {layer_idx}: {np.mean(y_test == y_pred)}')

data_for_the_models = {}
def loop_layers(output_token):
    for layer_idx in range(6):
        print("\nMantisV1")
        network = MantisV1(device=device, return_transf_layer=layer_idx, output_token=output_token) # init model
        network = network.from_pretrained("paris-noah/Mantis-8M") # load weights
        data_for_the_models[("MantisV1", layer_idx, output_token)] = evalute_model(network, layer_idx, "MantisV1", output_token)

        file_path = os.path.join(folder_path, f'{"MantisV1"}_{layer_idx}_{output_token}')


        with open(f'{file_path}.pkl', "wb") as file:
            pickle.dump(data_for_the_models[("MantisV1", layer_idx, output_token)], file)
    for layer_idx in range(6):
        print("\nMantisV2")
        network2 = MantisV2(device=device, return_transf_layer=layer_idx, output_token=output_token) # init model
        network2 = network2.from_pretrained("paris-noah/MantisV2") # load weights
        data_for_the_models[("MantisV2", layer_idx, output_token)] = evalute_model(network2, layer_idx, "MantisV2", output_token)


        file_path = os.path.join(folder_path, f'{"MantisV2"}_{layer_idx}_{output_token}')


        with open(f'{file_path}.pkl', "wb") as file:
            pickle.dump(data_for_the_models[("MantisV2", layer_idx, output_token)], file)
    for layer_idx in range(6):
        print("\nMantisPlus")
        networkp = MantisV1(device=device, return_transf_layer=layer_idx, output_token=output_token) # init model
        networkp = networkp.from_pretrained("paris-noah/MantisPlus") # load weights
        data_for_the_models[("MantisPlus", layer_idx, output_token)] = evalute_model(networkp, layer_idx, "MantisPlus", output_token)


        file_path = os.path.join(folder_path, f'{"MantisPlus"}_{layer_idx}_{output_token}')


        with open(f'{file_path}.pkl', "wb") as file:
            pickle.dump(data_for_the_models[("MantisPlus", layer_idx, output_token)], file)

print('\ncls token') # just the CLS token, 256
loop_layers('cls_token')

print('\ncombined token') # CLS token + mean of non-classification tokens (512)
loop_layers('combined')

print('\nmean token')
loop_layers('mean_token')


# ## 3: see if I can just produce mantis embeddings for each one, then train a classifier on the concatenated whole metadata table with the extra array cols
# 
# Start with (b, cols), without the EEG data representations, but with the columns age, gender, BDI_pre. Then add ALL, either CLS or combined.
# So (b, 3). Then either (b, 3+256) or (b, 3+512)
# 

# In[ ]:


metadata_before = metadata_df[['age', 'gender', 'BDI_pre']]

# extract features WITHOUT an adapter

# def extract_features(network):
#     # for a random subject's epoch in the list that selects only one random epoch for each subject
#     mantis_extracted = for random_subject in epochs_one_per_subject



# FYI: The CV will have to be fixed to stratify by both groups and subjects.
