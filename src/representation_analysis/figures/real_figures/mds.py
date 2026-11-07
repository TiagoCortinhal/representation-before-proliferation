import json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from scipy.spatial import ConvexHull

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261106") + "/"
    plt.rcParams.update({"font.family":"serif","font.size":7})
    d=json.load(open(R+"f2_heatmap.json")); enc=d["encoder_order"]
    S=np.array(d["procrustes"],float); S=(S+S.T)/2; np.fill_diagonal(S,1.0)
    D=np.sqrt(np.clip(2*(1-S),0,None))
    m=MDS(n_components=2,dissimilarity="precomputed",metric=True,n_init=50,random_state=0,max_iter=3000,normalized_stress="auto")
    X=m.fit_transform(D)
    off=D[np.triu_indices(16,1)]; Y=np.sqrt(((X[:,None]-X[None])**2).sum(-1))[np.triu_indices(16,1)]
    stress1=np.sqrt(((off-Y)**2).sum()/(off**2).sum())
    fam={"ResNet50":"convolutional","ConvNeXt-B":"convolutional","SD-DIFT":"encoder–decoder"}
    col={"transformer":"#1f4e79","convolutional":"#b5472f","encoder–decoder":"#3a7d44"}
    fig,a=plt.subplots(figsize=(4.6,4.2))

    H=ConvexHull(X); a.plot(np.r_[X[H.vertices,0],X[H.vertices[0],0]],np.r_[X[H.vertices,1],X[H.vertices[0],1]],color="#888",lw=0.6,ls="--"); a.fill(X[H.vertices,0],X[H.vertices,1],color="#888",alpha=0.07,lw=0)
    for i,e in enumerate(enc):
        f=fam.get(e,"transformer"); a.scatter(*X[i],s=18,color=col[f],zorder=3)
        a.annotate(e,X[i],xytext=(3,3),textcoords="offset points",fontsize=6)
    for f,c in col.items(): a.scatter([],[],color=c,s=18,label=f)

    a.plot([],[],color="#888",ls="--",lw=0.6,label="convex hull of the 16 encoders")
    a.legend(fontsize=5.5,loc="best",frameon=False); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_xlabel("MDS dimension 1"); a.set_ylabel("MDS dimension 2")
    a.set_title("Model-level MDS of the 16 encoders, Procrustes distance\nFETAL PLANES, 12,058 frames — PRE-TAG panel-only preview (Kruskal stress-1 = %.3f)"%stress1,fontsize=6.5)
    fig.tight_layout(); fig.savefig(HERE / "real_mds_panel_pretag.png",dpi=200); print(stress1)

if __name__ == "__main__":
    main()
