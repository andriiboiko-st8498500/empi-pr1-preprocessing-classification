from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
from utilities import plt, OUT

def find_TP(a,b): return int(np.sum((a==1)&(b==1)))
def find_FN(a,b): return int(np.sum((a==1)&(b==0)))
def find_FP(a,b): return int(np.sum((a==0)&(b==1)))
def find_TN(a,b): return int(np.sum((a==0)&(b==0)))
def boiko_confusion_matrix(a,b): return np.array([[find_TN(a,b),find_FP(a,b)],[find_FN(a,b),find_TP(a,b)]])
def boiko_accuracy_score(a,b): return (find_TP(a,b)+find_TN(a,b))/len(a)
def boiko_recall_score(a,b):
    n=find_TP(a,b)+find_FN(a,b)
    return find_TP(a,b)/n if n else 0.
def boiko_precision_score(a,b):
    n=find_TP(a,b)+find_FP(a,b)
    return find_TP(a,b)/n if n else 0.
def boiko_f1_score(a,b):
    n=2*find_TP(a,b)+find_FP(a,b)+find_FN(a,b)
    return 2*find_TP(a,b)/n if n else 0.
if __name__=='__main__':
    df=pd.read_csv(Path(__file__).parent/'data'/'data_metrics.csv')
    y=df.actual_label.to_numpy()
    fig,ax=plt.subplots(figsize=(7,5))
    for name in ('RF','LR'):
        prob=df['model_'+name].to_numpy()
        for threshold in (.5,.25):
            pred=(prob>=threshold).astype(int)
            assert np.array_equal(boiko_confusion_matrix(y,pred),metrics.confusion_matrix(y,pred))
            print(name,'threshold',threshold,'confusion matrix',boiko_confusion_matrix(y,pred).tolist())
            for own,ref in [(boiko_accuracy_score,metrics.accuracy_score),(boiko_precision_score,metrics.precision_score),(boiko_recall_score,metrics.recall_score),(boiko_f1_score,metrics.f1_score)]:
                assert np.isclose(own(y,pred),ref(y,pred))
                print(own.__name__,own(y,pred))
        fpr,tpr,_=metrics.roc_curve(y,prob); auc=metrics.roc_auc_score(y,prob)
        print(name,'AUC',auc)
        ax.plot(fpr,tpr,label=f'{name} AUC {auc:.4f}')
    ax.plot([0,1],[0,1],'k--',label='Random'); ax.plot([0,0,1],[0,1,1],'g:',label='Perfect')
    ax.set(xlabel='False Positive Rate',ylabel='True Positive Rate',title='ROC curves')
    ax.legend();fig.tight_layout();fig.savefig(OUT/'roc.png',dpi=160);plt.close(fig)
