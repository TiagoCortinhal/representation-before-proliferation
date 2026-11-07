import json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.manifold import MDS
from scipy.spatial import ConvexHull
from matplotlib.lines import Line2D

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261106") + "/"
    plt.rcParams.update({"font.family":"sans-serif","font.size":7})
    d=json.load(open(R+"f2_heatmap.json")); enc=d["encoder_order"]; iu=np.triu_indices(16,1); rng=np.random.default_rng(0)
    def prof(S):
        P=S.copy(); np.fill_diagonal(P,np.nan)
        C=np.array([[np.corrcoef(np.delete(P[i],[i,j]),np.delete(P[j],[i,j]))[0,1] if i!=j else 1 for j in range(16)] for i in range(16)])
        D=np.sqrt(np.clip(2*(1-C),0,None)); np.fill_diagonal(D,0); return D
    def fit(D,n_init):
        X=MDS(n_components=2,dissimilarity="precomputed",metric=True,n_init=n_init,random_state=0,max_iter=5000).fit_transform(D)
        Y=np.sqrt(((X[:,None]-X[None])**2).sum(-1))[iu]; return X,np.sqrt(((D[iu]-Y)**2).sum()/(D[iu]**2).sum())
    S=np.array(d["procrustes"],float); S=(S+S.T)/2; np.fill_diagonal(S,1)
    X,s=fit(prof(S),64)
    nul=[]
    for _ in range(100):
        v=S[iu].copy(); rng.shuffle(v); Sp=np.eye(16); Sp[iu]=v; Sp=Sp+Sp.T-np.eye(16); nul.append(fit(prof(Sp),8)[1])
    nul=np.array(nul); z=(s-nul.mean())/nul.std(); p=(1+(nul<=s).sum())/(1+len(nul))
    fig,a=plt.subplots(figsize=(8.2,7.4))
    H=ConvexHull(X); a.fill(X[H.vertices,0],X[H.vertices,1],color="#1f4e79",alpha=0.08,ec="#1f4e79",lw=0.4)
    # Labels as recorded in the HPC registry, 6 Nov 2026
    OBJ={"FetalCLIP":"language–image","CLIP-LAION-B":"language–image","BiomedCLIP":"language–image",
     "DINOv2":"self-distillation","DINOv2-B":"self-distillation","RAD-DINO":"self-distillation",
     "MAE-B":"masked image modelling","USFM":"masked image modelling",
     "Sup-ViT-B":"supervised classification","ResNet50":"supervised classification","ConvNeXt-B":"supervised classification",
     "SAM":"segmentation","MedSAM":"segmentation","UltraSAM":"segmentation","MOFO":"segmentation","SD-DIFT":"denoising"}
    DOM={"FetalCLIP":"fetal ultrasound","MOFO":"fetal ultrasound","UltraSAM":"ultrasound","USFM":"ultrasound","BiomedCLIP":"biomedical","RAD-DINO":"biomedical","MedSAM":"biomedical"}
    OC={"language–image":"#d08c1f","self-distillation":"#1f4e79","masked image modelling":"#3a7d44",
     "supervised classification":"#7a4fa0","segmentation":"#2a9bb5","denoising":"#c2185b"}
    MK={"natural images":"o","biomedical":"s","ultrasound":"^","fetal ultrasound":"*"}
    for i,e in enumerate(enc):
        o=OBJ[e]; dm=DOM.get(e,"natural images")
        a.scatter(*X[i],s=70 if MK[dm]=="*" else 40,marker=MK[dm],color=OC[o],zorder=3,ec="white",lw=0.4)
        a.annotate(e,X[i],xytext=(6,4),textcoords="offset points",fontsize=6.5,color=OC[o])
    h1=[Line2D([],[],marker="o",ls="",color=c,label=k) for k,c in OC.items() if True]
    h2=[Line2D([],[],marker=m,ls="",color="#555",label=k) for k,m in MK.items() if True]
    L1=a.legend(handles=h1,title="pretraining objective",loc="lower left",fontsize=6,title_fontsize=6.5,frameon=False); a.add_artist(L1)
    L2=a.legend(handles=h2,title="pretraining domain",loc="lower right",fontsize=6,title_fontsize=6.5,frameon=False); a.add_artist(L2)
    # MOCK rungs: illustrative positions only, awaiting P2
    span=X.max(0)-X.min(0); top=X[:,1].max()+0.35*span[1]
    rx=np.linspace(X[:,0].min(),X[:,0].max(),8); ry=top-np.linspace(0,0.25*span[1],8)
    R2=np.c_[rx,ry]; a.fill(np.r_[R2[:,0],R2[::-1,0]],np.r_[R2[:,1]+0.03*span[1],R2[::-1,1]-0.03*span[1]],color="#b5472f",alpha=0.07,lw=0)
    a.scatter(R2[:,0],R2[:,1],marker="D",s=34,color="#b5472f",zorder=3,label="autoencoder rung (n=8), MOCK position")
    for (x,y),bn in zip(R2,[2,4,8,16,32,64,128,256]): a.annotate("AE%d"%bn,(x,y),xytext=(6,4),textcoords="offset points",fontsize=6.5,color="#b5472f")
    a.scatter([],[],s=0,label="rungs placed out of sample; they do not enter the stress")
    a.legend(handles=[h for h in a.get_legend_handles_labels()[0]],loc="upper right",fontsize=6.5,frameon=False)
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel("MDS dimension 1"); a.set_ylabel("MDS dimension 2")
    for sp in ["top","right"]: a.spines[sp].set_visible(False)
    fig.tight_layout(); fig.savefig(HERE / "mds_like_before_mock.png",dpi=200); print(s,nul.mean(),nul.std(),z,p)

if __name__ == "__main__":
    main()
