import json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from scipy.spatial import ConvexHull
try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261106") + "/"
    plt.rcParams.update({"font.family":"serif","font.size":7})
    d=json.load(open(R+"f2_heatmap.json")); enc=d["encoder_order"]; iu=np.triu_indices(16,1)
    S=np.array(d["procrustes"],float); S=(S+S.T)/2; np.fill_diagonal(S,np.nan)
    C=np.array([[np.corrcoef(np.delete(S[i],[i,j]),np.delete(S[j],[i,j]))[0,1] if i!=j else 1 for j in range(16)] for i in range(16)])
    D=np.sqrt(np.clip(2*(1-C),0,None)); np.fill_diagonal(D,0)
    X=MDS(n_components=2,dissimilarity="precomputed",metric=True,n_init=50,random_state=0,max_iter=5000).fit_transform(D)
    Y=np.sqrt(((X[:,None]-X[None])**2).sum(-1))[iu]; s1=np.sqrt(((D[iu]-Y)**2).sum()/(D[iu]**2).sum())
    fam={"ResNet50":"convolutional","ConvNeXt-B":"convolutional","SD-DIFT":"encoder–decoder"}
    col={"transformer":"#1f4e79","convolutional":"#b5472f","encoder–decoder":"#3a7d44"}
    fig,a=plt.subplots(figsize=(4.8,4.4)); H=ConvexHull(X)
    a.fill(X[H.vertices,0],X[H.vertices,1],color="#888",alpha=0.08,lw=0)
    a.plot(np.r_[X[H.vertices,0],X[H.vertices[0],0]],np.r_[X[H.vertices,1],X[H.vertices[0],1]],color="#888",lw=0.6,ls="--")
    for i,e in enumerate(enc): a.scatter(*X[i],s=18,color=col[fam.get(e,"transformer")],zorder=3)
    T=[a.text(X[i,0],X[i,1],e,fontsize=6) for i,e in enumerate(enc)]
    for f,c in col.items(): a.scatter([],[],color=c,s=18,label=f)
    a.plot([],[],color="#888",ls="--",lw=0.6,label="convex hull of the 16 encoders")
    a.legend(fontsize=5.5,loc="lower left",frameon=False); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("MDS dimension 1"); a.set_ylabel("MDS dimension 2")
    a.set_title("Second-order MDS of the 16 encoders (distance between their Procrustes agreement profiles)\nFETAL PLANES, 12,058 frames, PRE-TAG. Kruskal stress-1 = %.3f, permutation null 0.285 [5th pct 0.265]"%s1,fontsize=6)
    fig.tight_layout()
    if adjust_text is not None:
        adjust_text(T, x=X[:, 0], y=X[:, 1], ax=a, expand=(1.3, 1.6))
    fig.savefig(HERE / "real_mds_second_order_pretag.png", dpi=200)

if __name__ == "__main__":
    main()
