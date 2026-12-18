import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from src.common import split, processor
from src.metrics import gain, gmean
from src.models import BalancedGB


def test_split():
    data = pd.DataFrame({'transaction_id':range(100),'is_fraud':[0]*90+[1]*10,
                         'is_ai_generated_scam_attempt':False,'amount_usd':range(100)})
    X,T,y,t = split(data)
    assert (len(X),len(T),t.sum()) == (80,20,2)
    assert X.index.intersection(T.index).empty and list(X)==['amount_usd']


def test_unknown():
    X = pd.DataFrame({'amount':[1,2], 'channel':['POS','ATM']})
    pre = processor(X).fit(X)
    assert np.array_equal(pre.transform(pd.DataFrame({'amount':[3],'channel':['New']})),[[3,0,0]])


def test_gain():
    tree = DecisionTreeClassifier(criterion='entropy').fit([[0],[0],[1],[1]],[0,0,1,1])
    assert np.isclose(gain(tree),1)


def test_gmean():
    assert np.isclose(gmean(np.array([[9,1],[6,4]])),.6)


def test_balance():
    gb = BalancedGB(n_estimators=2,random_state=42).fit(np.zeros((10,1)),np.array([0]*9+[1]))
    assert np.isclose(gb.predict_proba([[0]])[0,1],.5)
