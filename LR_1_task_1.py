from preprocessing_common import *
if __name__ == '__main__':
    x = np.array([[5.1,-2.9,3.3],[-1.2,7.8,-6.1],[3.9,0.4,2.1],[7.3,-9.9,-4.5]])
    process(x, 2.1)
    labels = ['red','black','red','green','black','yellow','white']
    encoder = preprocessing.LabelEncoder().fit(labels)
    print('Label mapping:', dict(zip(encoder.classes_, range(len(encoder.classes_)))))
    print('Encoded:', encoder.transform(['green','red','black']))
    print('Decoded:', encoder.inverse_transform([3,0,4,1]))
