from pathlib import Path
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split,cross_validate,StratifiedKFold
from sklearn.metrics import classification_report,confusion_matrix
from utilities import visualize_classifier
if __name__=='__main__':
    d=np.loadtxt(Path(__file__).parent/'data'/'data_multivar_nb.txt',delimiter=',')
    X,y=d[:,:-1],d[:,-1].astype(int)
    a,b,c,e=train_test_split(X,y,test_size=.2,random_state=3)
    cv=StratifiedKFold(3,shuffle=True,random_state=3)
    for name,model in [('NB',GaussianNB()),('SVM',make_pipeline(StandardScaler(),SVC(kernel='rbf',C=1,gamma='scale')))]:
        model.fit(a,c);pred=model.predict(b)
        print(name,classification_report(e,pred,digits=4,zero_division=0))
        print('Confusion matrix:',confusion_matrix(e,pred))
        scores=cross_validate(model,X,y,cv=cv,scoring=['accuracy','precision_weighted','recall_weighted','f1_weighted'])
        for k,v in scores.items():
            if k.startswith('test_'): print(name,k,v,'mean',v.mean())
        visualize_classifier(model,b,e,f'{name.lower()}_comparison.png',name+' on identical test data')
