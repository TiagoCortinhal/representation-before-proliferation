import json, pathlib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
try:
    from adjustText import adjust_text
except ImportError:
    adjust_text = None

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261106") + "/"
    plt.rcParams.update({"font.family":"serif","font.size":7})
    d=json.load(open(R+"f2_heatmap.json")); enc=d["encoder_order"]
    E=json.load(open(R+"e21_pixels_FETAL_PLANES.json"))["per_encoder"]
    fig,ax=plt.subplots(1,2,figsize=(7.6,3.6))
    for a,(m,t) in zip(ax,[("procrustes","Procrustes"),("mutual_knn","mutual k-NN, k = 49 (chance 0.0041)")]):
        M=np.array(d[m],float); M=(M+M.T)/2; np.fill_diagonal(M,np.nan)
        y=np.nanmean(M,1); x=np.array([E[e][m] for e in enc])
        lo=min(x.min(),y.min())*0.9; hi=max(x.max(),y.max())*1.05
        a.plot([lo,hi],[lo,hi],color="#888",lw=0.6,ls="--"); a.text(hi*0.98,hi*0.96,"equal",fontsize=5.5,color="#888",va="top",ha="right")
        a.scatter(x,y,s=55,color="#1f4e79",zorder=3)
        T=[a.text(xi,yi,str(i+1),fontsize=5.5,ha='center',va='center',color='white',fontweight='bold',zorder=4) for i,(xi,yi) in enumerate(zip(x,y))]
        a.set_xlabel("agreement with the pixel reference"); a.set_ylabel("mean agreement with the other 15 encoders")
        a.set_xlim(lo,hi); a.set_ylim(lo,hi); a.set_aspect("equal"); a.set_title(t)
    fig.suptitle("Each encoder: agreement with the raw image against agreement with the other encoders — FETAL PLANES, 12,058 frames\n(pixel reference measured; encoder–encoder values pre-tag. Above the line: an encoder shares more with the other encoders than with the image)",fontsize=6.5)
    key='\n'.join('%d  %s'%(i+1,e) for i,e in enumerate(enc))
    fig.text(0.885,0.5,key,fontsize=6,va='center',family='serif')
    fig.tight_layout(rect=(0,0,0.88,1))
    fig.savefig(HERE / "real_pixel_vs_panel.png",dpi=200)

if __name__ == "__main__":
    main()
