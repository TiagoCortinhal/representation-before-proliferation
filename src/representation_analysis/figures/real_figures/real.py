import json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261106") + "/"
    plt.rcParams.update({"font.family":"serif","font.size":7})
    d=json.load(open(R+"f2_heatmap.json")); enc=d["encoder_order"]; lab=d["labels_in_seriation_order"]
    P=np.array(d["procrustes"]); K=np.array(d["mutual_knn"]); ix=[enc.index(l) for l in lab]
    P=P[np.ix_(ix,ix)]; K=K[np.ix_(ix,ix)]; n=len(lab)
    fig,ax=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw=dict(width_ratios=[1,1]))
    for a,M,t,cm in [(ax[0],P,"Procrustes",'Blues'),(ax[1],K,"mutual k-NN (k = 49, chance 0.0041)",'Oranges')]:
        M=M.copy(); np.fill_diagonal(M,np.nan)
        im=a.imshow(M,cmap=cm); a.set_xticks(range(n)); a.set_yticks(range(n)); a.set_xticklabels(lab,rotation=90,fontsize=5.5); a.set_yticklabels(lab,fontsize=5.5)
        a.set_title(t); fig.colorbar(im,ax=a,fraction=0.046,pad=0.02)
    fig.suptitle("Agreement between the 16 encoders, FETAL PLANES, 12,058 frames, native pooling — PRE-TAG (seriation order, cophenetic r = %.2f)"%d["cophenetic_correlation"],fontsize=7)
    fig.tight_layout(); fig.savefig(HERE / "real_heatmap_pretag.png",dpi=200)

    co=[("FETAL_PLANES","FETAL PLANES"),("HC18","HC18"),("UCL","UCL"),("AFRICAN_PLANES","African")]
    ms=[("debiased_cka","debiased CKA"),("procrustes","Procrustes"),("mutual_knn","mutual k-NN"),("cknna","CKNNA")]
    E={c:json.load(open(R+"e21_pixels_%s.json"%c)) for c,_ in co}
    order=sorted(E["FETAL_PLANES"]["per_encoder"],key=lambda e:-E["FETAL_PLANES"]["per_encoder"][e]["debiased_cka"])
    fig,ax=plt.subplots(1,4,figsize=(7.2,3.2),sharey=True); cols=["#1f4e79","#3a7d44","#b5472f","#d08c1f"]
    y=np.arange(len(order))
    for a,(m,mt) in zip(ax,ms):
        for (c,cn),col,off in zip(co,cols,[-0.27,-0.09,0.09,0.27]):
            a.scatter([E[c]["per_encoder"][e][m] for e in order],y+off,s=7,color=col,label=cn)
        a.set_title(mt); a.grid(axis="x",lw=0.3)
    ax[0].set_yticks(y); ax[0].set_yticklabels(order); ax[0].invert_yaxis(); fig.legend(*ax[0].get_legend_handles_labels(),loc="lower center",ncol=4,fontsize=6,frameon=False)
    fig.suptitle("Agreement of each encoder with the pixel reference (E21), four cohorts — measured, JSONs written, awaiting tag-1 hash check",fontsize=7)
    fig.tight_layout(rect=(0,0.06,1,1)); fig.savefig(HERE / "real_pixel_reference.png",dpi=200)

if __name__ == "__main__":
    main()
