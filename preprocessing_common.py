from pathlib import Path
import numpy as np
from sklearn import preprocessing
np.set_printoptions(precision=6, suppress=True)
def process(x, threshold):
    results = {
        'Input': x,
        'Binarized': preprocessing.Binarizer(threshold=threshold).transform(x),
        'Mean before': x.mean(axis=0), 'Std before': x.std(axis=0),
        'Standardized': preprocessing.scale(x),
        'MinMax': preprocessing.MinMaxScaler().fit_transform(x),
        'L1': preprocessing.normalize(x, norm='l1'),
        'L2': preprocessing.normalize(x, norm='l2'),
    }
    for name, value in results.items(): print(name, '\n', value)
    assert np.allclose(results['Standardized'].mean(axis=0), 0)
    assert np.allclose(results['Standardized'].std(axis=0), 1)
    assert np.allclose(abs(results['L1']).sum(axis=1), 1)
    assert np.allclose((results['L2']**2).sum(axis=1), 1)
    return results
