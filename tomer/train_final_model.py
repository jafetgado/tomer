"""
Prepare final improved model (TOMER)
""" 






# Imports
#============#

import numpy as np
import pandas as pd
import joblib
import os

import sklearn
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
import tomer.resreg as resreg

import warnings
warnings.filterwarnings("ignore")






# Function to retrain TOMER
#===============================#

def retrain_tomer(verbose=False):
    '''Retrain TOMER ensemble and store new object in respective paths.'''
    
    # Paths
    #==========#
    this_dir, this_filename = os.path.split(__file__)
    csv_data = os.path.join(this_dir, 'data', 'sequence_ogt_topt.csv')
    rebagg_store_path = os.path.join(this_dir, 'final_model', 'tomer_rebagg.pkl')
    standard_scaler_path = os.path.join(this_dir, 'final_model', 'standard_scaler.pkl')
    
    
    # Get data and features
    aalist = list('ACDEFGHIKLMNPQRSTVWY')
    def getAAC(seq):
        aac = np.array([seq.count(x) for x in aalist])/len(seq)
        return aac
    
    data = pd.read_csv(csv_data, index_col=0)
    aac = np.array([getAAC(seq) for seq in data['sequence']])
    ogt = data['ogt'].values.reshape((data.shape[0],1))
    X = np.append(aac, ogt, axis=1)
    sc = StandardScaler()
    X = sc.fit_transform(X)
    y = data['topt'].values
    
    
    # Fit TOMER with Rebagg ensemble to all 2,917 sequences
    base_reg = DecisionTreeRegressor(random_state=0)
    rebagg = resreg.Rebagg(m=100, s=600, base_reg=base_reg)
    relevance = resreg.sigmoid_relevance(y, cl=None, ch=72.2)
    rebagg.fit(X, y, relevance=relevance, relevance_threshold=0.5, 
               sample_method='random_oversample', size_method='variation', random_state=0)
    
    
    # Save final model
    joblib.dump(rebagg, rebagg_store_path)
    joblib.dump(sc, standard_scaler_path)
    
    if verbose:
        print(f'Successfully retrained TOMER on data in {csv_data}')
        print(f'TOMER object pickled as {rebagg_store_path}')
        print(f'Standard scaler for data preprocessing pickled as {standard_scaler_path}')
        print(f'Retraining was done with Joblib v{joblib.__version__} and '
              f'sklearn v{sklearn.__version__}')
        
    