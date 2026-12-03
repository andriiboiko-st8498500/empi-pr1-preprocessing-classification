from pathlib import Path
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import accuracy_score, classification_report
from utilities import visualize_classifier
DATA=Path(__file__).parent/'data'/'data_multivar_nb.txt'
def evaluate():
    data=np.loadtxt(DATA,delimiter=','); X,y=data[:,:-1],data[:,-1].astype(int)
    model=GaussianNB().fit(X,y)
    print('Samples:',len(y),'Classes:',np.unique(y))
    print('Training accuracy:',accuracy_score(y,model.predict(X)))
    visualize_classifier(model,X,y,'nb_full.png','Gaussian NB on all data')
    for seed in (3,7):
        a,b,c,d=train_test_split(X,y,test_size=.2,random_state=seed)
        m=GaussianNB().fit(a,c); pred=m.predict(b)
        print('Split seed',seed,'train',len(c),'test',len(d))
        print(classification_report(d,pred,digits=4,zero_division=0))
        visualize_classifier(m,b,d,f'nb_test_{seed}.png',f'Gaussian NB test split seed {seed}')
    scores=cross_validate(GaussianNB(),X,y,cv=3,scoring=['accuracy','precision_weighted','recall_weighted','f1_weighted'])
    for k,v in scores.items():
        if k.startswith('test_'): print(k, v, 'mean',v.mean())
if __name__=='__main__': evaluate()
