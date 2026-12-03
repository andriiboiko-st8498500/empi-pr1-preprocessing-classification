from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT = Path(__file__).parent / 'results'
OUT.mkdir(exist_ok=True)
def visualize_classifier(model, X, y, filename, title):
    a,b = np.meshgrid(np.linspace(X[:,0].min()-1,X[:,0].max()+1,350), np.linspace(X[:,1].min()-1,X[:,1].max()+1,350))
    z = model.predict(np.c_[a.ravel(),b.ravel()]).reshape(a.shape)
    fig, ax = plt.subplots(figsize=(7,5))
    ax.contourf(a,b,z,alpha=.22,cmap='viridis')
    ax.scatter(X[:,0],X[:,1],c=y,cmap='viridis',edgecolors='black',s=30)
    ax.set(xlabel='Feature 1',ylabel='Feature 2',title=title)
    fig.tight_layout(); fig.savefig(OUT/filename,dpi=160); plt.close(fig)
