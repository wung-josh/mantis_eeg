# mantis_eeg

1. does a time series foundation model improve classification performance?


Firstly, I built and ran an exploratory data analysis pipeline, which serves as a first attempt at classification nPPV evaluation using 5-fold CV. This does not include the metadata.

Secondly, I extend a cross-validated pipeline to the Mantis time series foundation model and obtain L1 and L2 logistic regression scores on NPPV (normalized positive predictive value, > 100% is better than chance) using k-fold cross validation, on the TD-BRAIN dataset for remitters (remission). I implement a full sweep of all three Mantis models (V1, V2, Plus), and all 6 layers for each model, as well as all token strategies (cls token, mean token, and combined). Mantis embeddings are concatenated with the metadata before classification. Metadata only is the baseline.


[Results](notebooks/plotting.ipynb)