"""
tomer: A Python package to predict the optimum catalytic temperature (Topt) of proteins
with machine learning
""" 

from .train_final_model import retrain_tomer
from .tomer import *
from . import resreg
__version__ = '0.3'
