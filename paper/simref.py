"""Exact oracle AUC of the simulated panel and the error of the reference sample (computed once)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'sim'))
import simpanel as sp
_X, _pi = sp.reference_sample()
ORACLE = sp.ORACLE_AUC
REF_ERR = abs(sp.population_auc(_X @ sp.BETA, _pi) - ORACLE)
