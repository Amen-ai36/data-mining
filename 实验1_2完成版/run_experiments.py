from pathlib import Path
import json, numpy as np, pandas as pd
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score, confusion_matrix, classification_report, accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.svm import OneClassSVM
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt

ROOT=Path('work/data'); OUT=Path('work/results'); OUT.mkdir(parents=True,exist_ok=True)

def feat(path, size=32):
    im=Image.open(path).convert('RGB').resize((size,size),Image.Resampling.BILINEAR)
    a=np.asarray(im,dtype=np.float32)/255.0
    # low-frequency spatial appearance, normalized per channel
    small=a[::2,::2].reshape(-1)
    # color histograms and grayscale gradient statistics
    gray=(0.299*a[:,:,0]+0.587*a[:,:,1]+0.114*a[:,:,2])
    gx=np.diff(gray,axis=1); gy=np.diff(gray,axis=0)
    hist=[]
    for c in range(3): hist.extend(np.histogram(a[:,:,c],bins=16,range=(0,1),density=True)[0])
    hist.extend(np.histogram(np.sqrt(gx[:-1,:]**2+gy[:,:-1]**2),bins=16,range=(0,.5),density=True)[0])
    return np.r_[small, hist].astype(np.float32)

# ---------- Task 1 clustering ----------
labels=json.load(open(ROOT/'Cluster/cluster_labels.json'))
paths=sorted((ROOT/'Cluster/dataset').glob('*.png'))
X=np.vstack([feat(p) for p in paths]); y=np.array([labels[p.name] for p in paths])
sc=StandardScaler(); Xs=sc.fit_transform(X); pca=PCA(n_components=50,random_state=0); Z=pca.fit_transform(Xs)
km=KMeans(n_clusters=6,n_init=20,random_state=42).fit(Z); pred=km.labels_
ari=adjusted_rand_score(y,pred); nmi=normalized_mutual_info_score(y,pred); sil=silhouette_score(Z,pred)
# map clusters to majority class for readable confusion matrix
classes=sorted(set(y)); mapping={}
for c in range(6):
 vals=y[pred==c]; mapping[c]=max(classes,key=lambda q: np.sum(vals==q)) if len(vals) else classes[0]
yp=np.array([mapping[i] for i in pred]); cm=confusion_matrix(y,yp,labels=classes)
np.savetxt(OUT/'task1_confusion.csv',cm,fmt='%d',delimiter=',',header=','.join(classes),comments='')
with open(OUT/'task1_metrics.txt','w') as f: f.write(f'n={len(y)} feature_dim={X.shape[1]} pca_dim={Z.shape[1]} explained_variance={pca.explained_variance_ratio_.sum():.4f}\nARI={ari:.4f}\nNMI={nmi:.4f}\nSilhouette={sil:.4f}\n')
plt.figure(figsize=(6,4)); plt.scatter(Z[:,0],Z[:,1],c=pred,cmap='tab10',s=10,alpha=.7); plt.xlabel('PCA-1'); plt.ylabel('PCA-2'); plt.title('Task 1: K-means clusters'); plt.tight_layout(); plt.savefig(OUT/'task1_clusters.png',dpi=180); plt.close()

# ---------- Task 2 anomaly detection ----------
lab=json.load(open(ROOT/'Image_Anomaly_Detection/image_anomaly_labels.json'))
rows=[]; metrics=[]
for category in ['hazelnut','zipper']:
    train_good=sorted((ROOT/'Image_Anomaly_Detection'/category/'train/good').glob('*.png'))
    train_bad=sorted((ROOT/'Image_Anomaly_Detection'/category/'train/bad').glob('*.png'))
    test=sorted((ROOT/'Image_Anomaly_Detection'/category/'test').glob('*.png'))
    Xg=np.vstack([feat(p) for p in train_good]); Xt=np.vstack([feat(p) for p in test])
    scaler=StandardScaler(); Xgs=scaler.fit_transform(Xg); Xts=scaler.transform(Xt)
    pc=PCA(n_components=80,random_state=0); G=pc.fit_transform(Xgs); T=pc.transform(Xts)
    # one-class SVM trained solely on normal training samples; nu is an upper bound on train outliers
    model=OneClassSVM(kernel='rbf',gamma=0.01,nu=0.10).fit(G)
    score=-model.decision_function(T).ravel() # larger = more anomalous
    yy=np.array([1 if lab[f'{category}/test/{p.name}']['label']=='bad' else 0 for p in test])
    # threshold selected from normal training score at 95th percentile
    train_score=-model.decision_function(G).ravel(); thr=np.quantile(train_score,.95)
    pred=(score>=thr).astype(int)
    pr,rc,f1,_=precision_recall_fscore_support(yy,pred,average='binary',zero_division=0)
    auc=roc_auc_score(yy,score); acc=accuracy_score(yy,pred)
    tn,fp,fn,tp=confusion_matrix(yy,pred,labels=[0,1]).ravel()
    metrics.append(dict(category=category,n_train_good=len(train_good),n_test=len(test),n_bad=int(yy.sum()),threshold=thr,accuracy=acc,precision=pr,recall=rc,f1=f1,auc=auc,tn=tn,fp=fp,fn=fn,tp=tp,variance=float(pc.explained_variance_ratio_.sum())))
    pd.DataFrame({'path':[str(p) for p in test],'label':yy,'score':score,'pred':pred}).to_csv(OUT/f'task2_{category}_scores.csv',index=False)
    rows.extend([(category,float(s),int(y0)) for s,y0 in zip(score,yy)])
# overall pooled metrics
allscore=np.array([r[1] for r in rows]); ally=np.array([r[2] for r in rows]);
# category-specific predictions are used in metrics above
metrics.append(dict(category='pooled',n_train_good='',n_test=len(ally),n_bad=int(ally.sum()),threshold='',accuracy='',precision='',recall='',f1='',auc=roc_auc_score(ally,allscore),tn='',fp='',fn='',tp='',variance=''))
pd.DataFrame(metrics).to_csv(OUT/'task2_metrics.csv',index=False)
with open(OUT/'task2_metrics.txt','w') as f:
 for m in metrics: f.write(str(m)+'\n')
plt.figure(figsize=(6,4));
for cat in ['hazelnut','zipper']:
 d=pd.read_csv(OUT/f'task2_{cat}_scores.csv');
 plt.hist(d.loc[d.label==0,'score'],bins=12,alpha=.55,label=f'{cat} good'); plt.hist(d.loc[d.label==1,'score'],bins=12,alpha=.55,label=f'{cat} bad')
plt.xlabel('Anomaly score (higher is more anomalous)'); plt.ylabel('Count'); plt.legend(fontsize=8); plt.tight_layout(); plt.savefig(OUT/'task2_scores.png',dpi=180); plt.close()
print('TASK1',ari,nmi,sil)
print(pd.DataFrame(metrics).to_string(index=False))
