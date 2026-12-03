import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import accuracy_score
from utilities import visualize_classifier
if __name__ == '__main__':
    X=np.array([[3.1,7.2],[4,6.7],[2.9,8],[5.1,4.5],[6,5],[5.6,5],[3.3,.4],[3.9,.9],[2.8,1],[.5,3.4],[1,4],[.6,4.9]])
    y=np.repeat(np.arange(4),3)
    # Explicit OvR preserves the original liblinear multiclass behavior.
    model=OneVsRestClassifier(LogisticRegression(solver='liblinear',C=1))
    model.fit(X,y)
    print('Training accuracy:',accuracy_score(y,model.predict(X)))
    print('Predictions:',model.predict(X))
    visualize_classifier(model,X,y,'logistic.png','Logistic regression with one vs rest')
