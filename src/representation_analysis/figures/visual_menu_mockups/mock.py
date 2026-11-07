import json, pathlib, numpy as np, matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["figure.max_open_warning"]=0
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Ellipse, Polygon
from scipy.spatial import ConvexHull
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    D = str(HERE / "../data/figdata_20261105") + "/"
    O = str(HERE) + "/"
    L=lambda f: json.load(open(D+f+".json"))
    rng=np.random.default_rng(7)
    plt.rcParams.update({"font.family":"serif","font.size":8,"axes.linewidth":0.6,"legend.frameon":False,
                         "legend.fontsize":6.5,"figure.dpi":170})
    ACC="#1f5c8b"; NUL="#a8a8a8"; WARN="#b3472f"; INK="#1b1b1b"; GRN="#3c8a4f"; PUR="#7a4fa0"
    ENC=L("F2_heatmap_matrices")["encoder_order"]
    SAM={"SAM","MedSAM","UltraSAM"}; CNN={"ResNet50","ConvNeXt-B"}; UNET={"SD-DIFT"}
    fam=lambda e: "CNN" if e in CNN else ("UNet" if e in UNET else "ViT")
    PAIRS=[(i,j) for i in range(16) for j in range(i+1,16)]
    COH=["FETAL PLANES","HC18","UCL","African"]; DN=[0.0124,0.1502,0.3538,0.3333]
    PLANES=["brain","thorax","cervix","femur","abdomen","other"]; PCOL=["#1f5c8b","#b3472f","#3c8a4f","#d08c1e","#7a4fa0","#9a9a9a"]
    figs=[]

    def page(vid,title,kind,w=7.1,h=3.0,nr=1,nc=1,**kw):
        global _H; _H=h
        fig,ax=plt.subplots(nr,nc,figsize=(w,h),**kw)
        tag={"mock":("MOCK-UP · synthetic values, not results",WARN),
             "draft":("DRAFT · pre-tag data, will be recomputed",ACC),
             "mixed":("DRAFT + MOCK-UP · real pre-tag panels and synthetic panels, see caption",PUR)}[kind]
        fig.text(0.01,0.995,"%s — %s"%(vid,title),ha="left",va="top",fontsize=8.5,fontweight="bold",wrap=True)
        fig.text(0.01,0.995-0.30/h,tag[0],ha="left",va="top",fontsize=6.8,color=tag[1],fontweight="bold")
        figs.append((vid,fig)); return fig,ax

    def done(fig): fig.tight_layout(rect=(0,0,1,1-0.55/_H))

    # ---------- V1 real
    fig,ax=page("V1","Sharedness spectra, four cohorts, with permutation null","draft",h=2.3,nc=4,sharey=True)
    for a,key,name,dn in zip(ax,["FETAL_PLANES","HC18","UCL","AFRICAN"],COH,DN):
        d=L("F1_spectrum_"+key); o=np.array(d["sharedness_observed"]); n=np.array(d["sharedness_null_mean"]); x=np.arange(1,len(o)+1)
        a.plot(x,o,color=ACC,lw=1); a.plot(x,n,color=NUL,ls="--",lw=0.9); a.axhline(0.5,color=INK,lw=0.4,ls=":")
        a.set_xscale("log"); a.set_title("%s, d/n=%.4f"%(name,dn),fontsize=7); a.set_xlabel("direction")
    ax[0].set_ylabel("sharedness"); done(fig)

    # ---------- V2 real
    fig,a=page("V2","Excess of direction-1 sharedness over the null, against d/n","draft",w=3.5,h=2.6)
    ex=[];
    for key in ["FETAL_PLANES","HC18","UCL","AFRICAN"]:
        d=L("F1_spectrum_"+key); ex.append(d["sharedness_observed"][0]-d["sharedness_null_mean"][0])
    a.plot(DN,ex,"o",color=ACC)
    for x,y,c in zip(DN,ex,COH): a.annotate(c,(x,y),xytext=(4,3),textcoords="offset points",fontsize=6.5)
    a.set_xscale("log"); a.set_xlabel("d/n"); a.set_ylabel("excess over null, direction 1"); a.set_ylim(0,1); done(fig)

    # ---------- matrices
    f2=L("F2_heatmap_matrices"); P=np.array(f2["procrustes"]); K=np.array(f2["mutual_knn"])
    base=(P-P[np.triu_indices(16,1)].mean())
    def syn(scale,off,noise):
        M=off+scale*base+rng.normal(0,noise,(16,16)); M=(M+M.T)/2; np.fill_diagonal(M,1); return M
    CKA=syn(1.4,0.484,0.03); CKNNA=syn(1.1,0.21,0.03)
    lab=f2["labels_in_seriation_order"]; od=[ENC.index(l) for l in lab]
    def heat(a,M,t,cm):
        Mm=M[np.ix_(od,od)].copy(); np.fill_diagonal(Mm,np.nan); im=a.imshow(Mm,cmap=cm)
        a.set_xticks(range(16)); a.set_yticks(range(16)); a.set_xticklabels(lab,rotation=90,fontsize=4.6); a.set_yticklabels(lab,fontsize=4.6)
        a.set_title(t,fontsize=7); plt.colorbar(im,ax=a,fraction=0.046,pad=0.02).ax.tick_params(labelsize=5)
    fig,ax=page("V3","Agreement matrices, four measures, one shared seriation","mixed",h=2.5,nc=4)
    for a,M,t,cm in zip(ax,[CKA,P,K,CKNNA],["debiased CKA (mock)","Procrustes (draft)","mutual k-NN (draft)","CKNNA (mock)"],["viridis","viridis","magma","magma"]): heat(a,M,t,cm)
    done(fig)
    fig,ax=page("V4","Mutual k-NN matrices on the external cohorts (supplement)","mock",h=2.5,nc=3)
    for a,c in zip(ax,COH[1:]): heat(a,syn(0.8,0.07,0.04),c,"magma")
    done(fig)

    # ---------- V5
    fig,a=page("V5","Global against local agreement, one point per pair","mock",w=3.6,h=3.0)
    kx=np.array([K[i,j] for i,j in PAIRS]); cy=np.array([CKA[i,j] for i,j in PAIRS])
    cross=np.array([fam(ENC[i])!=fam(ENC[j]) for i,j in PAIRS]); lin=np.array([ENC[i] in SAM and ENC[j] in SAM for i,j in PAIRS])
    a.scatter(kx[~cross],cy[~cross],s=9,color=NUL,label="within family"); a.scatter(kx[cross],cy[cross],s=11,color=ACC,label="cross family")
    a.scatter(kx[lin],cy[lin],s=30,facecolor="none",edgecolor=WARN,lw=1,label="shared lineage")
    a.axvline(0.00406,color=INK,ls=":",lw=0.6); a.text(0.0055,cy.min(),"chance",fontsize=6)
    a.set_xlabel("mutual k-NN, k=49"); a.set_ylabel("debiased CKA"); a.legend(loc="lower right"); done(fig)

    # ---------- V6 real dendrogram
    fig,a=page("V6","Dendrogram of the sixteen encoders, Procrustes","draft",w=3.6,h=2.6)
    Dm=np.sqrt(np.clip(2*(1-P),0,None)); np.fill_diagonal(Dm,0)
    dendrogram(linkage(squareform(Dm,checks=False),"average"),labels=ENC,ax=a,leaf_font_size=5.5,color_threshold=0)
    a.set_ylabel("Procrustes distance"); done(fig)

    # ---------- V7
    fig,ax=page("V7","Raw against permutation-calibrated value, per measure and cohort","mock",h=2.4,nc=4,sharey=True)
    for a,m in zip(ax,["CKA","Procrustes","mutual k-NN","CKNNA"]):
        raw=rng.uniform(0.2,0.6,4); cal=raw*np.array([0.95,0.7,0.45,0.5])*rng.uniform(0.9,1.1,4)
        for i in range(4): a.plot([0,1],[raw[i],cal[i]],"-o",ms=3,color=plt.cm.viridis(i/3.5),label=COH[i])
        a.set_xticks([0,1]); a.set_xticklabels(["raw","calibrated"]); a.set_title(m,fontsize=7)
    ax[0].set_ylabel("mean agreement"); ax[0].legend(fontsize=5); done(fig)

    # ---------- V8
    f4=L("F4_knn_curves"); ks=f4["ks"]; sp=f4["spaces"]["unwhitened"]["ks"]
    fig,ax=page("V8","k-curves, mutual k-NN and CKNNA, per cohort","mixed",h=2.3,nc=4,sharey=True)
    for ci,(a,c) in enumerate(zip(ax,COH)):
        if ci==0:
            y=[sp[str(k)]["mutual_knn"]["cross_architecture"]["mean"] for k in ks]
            yc=[sp[str(k)]["cknna"]["cross_architecture"]["mean"] for k in ks if isinstance(sp[str(k)]["cknna"],dict)]
            a.plot(ks,y,color=ACC,label="mutual k-NN"); a.plot(ks[1:],yc,color=WARN,label="CKNNA"); a.set_title(c+" (draft)",fontsize=7)
        else:
            y=0.05+0.08*(1-np.exp(-np.array(ks)/15))*rng.uniform(0.6,1); a.plot(ks,y,color=ACC); a.plot(ks,y*2,color=WARN); a.set_title(c+" (mock)",fontsize=7)
        a.set_xlabel("k")
    ax[0].set_ylabel("mean agreement"); ax[0].legend(); done(fig)

    # ---------- V9
    fig,ax=page("V9","Cross-family against within-family pairs, per measure","mock",h=2.3,nc=4)
    for a,(m,M) in zip(ax,[("CKA",CKA),("Procrustes",P),("mutual k-NN",K),("CKNNA",CKNNA)]):
        v=np.array([M[i,j] for i,j in PAIRS]); a.violinplot([v[cross],v[~cross]],showmedians=True)
        a.set_xticks([1,2]); a.set_xticklabels(["cross\n41","within\n79"],fontsize=6); a.set_title(m,fontsize=7)
    done(fig)

    # ---------- V10
    fig,ax=page("V10","Granularity: RSA per grouping level against the shuffled control","mock",h=2.4,nc=3,sharey=True)
    lv={"FETAL PLANES":["frame","patient","plane","scanner×plane"],"UCL":["frame","patient"],"African":["frame","patient","plane","centre×plane"]}
    real=[0.468,0.594,0.614,0.664]; shuf=[0.468,0.486,0.644,0.512]
    for a,c in zip(ax,lv):
        n=len(lv[c]); x=np.arange(n)
        if c=="FETAL PLANES": r=np.array(real); s=np.array(shuf)
        else: r=np.array(real[:n])*rng.uniform(0.85,1.05,n); s=np.array(shuf[:n])*rng.uniform(0.9,1.05,n)
        a.fill_between(x,s-0.02,s+0.02,color=NUL,alpha=0.5,label="shuffled ±spread"); a.plot(x,r,"-o",color=ACC,ms=3,label="real grouping")
        a.set_xticks(x); a.set_xticklabels(lv[c],rotation=30,fontsize=6); a.set_title(c,fontsize=7)
    ax[0].set_ylabel("RSA"); ax[0].legend(fontsize=5.5); done(fig)

    # ---------- V11
    fig,a=page("V11","Single-plane test: HC18 against twenty matched brain-plane draws","mock",w=3.4,h=2.4)
    dr=rng.normal(0.47,0.012,20); a.scatter(np.zeros(20)+rng.uniform(-0.05,0.05,20),dr,s=10,color=NUL,label="FETAL PLANES brain, 20 draws")
    a.scatter([0.4],[0.43],s=40,color=WARN,label="HC18"); a.set_xlim(-0.3,0.7); a.set_xticks([]); a.set_ylabel("mean debiased CKA"); a.legend(fontsize=6); done(fig)

    # ---------- V12
    fig,a=page("V12","Enrichment over chance across restriction rungs","mock",w=3.6,h=2.4)
    rungs=["none","scanner","operator","plane","all three"]; e=[31.6,24,22,12,8.25]
    a.plot(range(5),e,"-o",color=ACC); a.set_xticks(range(5)); a.set_xticklabels(rungs,rotation=20,fontsize=6.5); a.set_ylabel("enrichment over chance (×)"); done(fig)

    # ---------- V13
    fig,a=page("V13","Share of mutual neighbours from the same patient, against k","mock",w=3.6,h=2.4)
    kk=np.arange(1,50,2)
    for c,s in zip(["FETAL PLANES","UCL","African"],[0.6,0.75,0.68]): a.plot(kk,s*np.exp(-kk/25)+0.05,label=c)
    a.set_xlabel("k"); a.set_ylabel("same-patient share"); a.legend(); done(fig)

    # ---------- V14
    fig,ax=page("V14","Ladder agreement against competence, both ladders (old values withdrawn)","mock",h=2.4,nc=2)
    for a,(name,n) in zip(ax,[("latent ladder, 8 rungs",8),("parameter ladder, 5 rungs",5)]):
        c=np.sort(rng.uniform(0.5,0.85,n)); g=0.2+0.4*(c-0.5)+rng.normal(0,0.02,n); a.plot(c,g,"-o",color=ACC,ms=3)
        a.set_xlabel("weaker rung's plane-probe accuracy"); a.set_title(name,fontsize=7)
    ax[0].set_ylabel("pairwise agreement"); done(fig)

    # ---------- V15 real
    full=L("F3a_capability_latent"); cap=full["capability"]; cells=sp["49"]["cells"]
    import collections; part=collections.defaultdict(list)
    for pr,v in cells.items():
        x,y=pr.split("|"); part[x].append(v["mutual_knn"]); part[y].append(v["mutual_knn"])
    agg={e:np.nanmin(part[e]) for e in cap}
    fig,ax=page("V15","Panel capability against agreement, with and without MOFO","draft",h=2.4,nc=2,sharey=True)
    for a,drop in zip(ax,[None,"MOFO"]):
        es=[e for e in cap if e!=drop]; xs=np.array([cap[e] for e in es]); ys=np.array([agg[e] for e in es])
        a.scatter(xs,ys,s=12,color=ACC); b,m=np.polynomial.polynomial.polyfit(xs,ys,1); xx=np.linspace(xs.min(),xs.max(),5); a.plot(xx,b+m*xx,"k--",lw=0.7)
        a.set_title("all 16" if drop is None else "MOFO removed",fontsize=7); a.set_xlabel("plane-probe balanced accuracy")
    ax[0].set_ylabel("minimum mutual k-NN"); done(fig)

    # ---------- V16 forest
    fig,ax=page("V16","Jackknife forest plot: correlation with each encoder removed","mock",h=3.4,nc=3,sharey=True)
    rows=["none"]+ENC
    for a,c in zip(ax,["FETAL PLANES","UCL","African"]):
        r=rng.normal(0.25,0.08,17); r[0]=0.59 if c=="FETAL PLANES" else 0.3
        if c=="FETAL PLANES": r[1+ENC.index("MOFO")]=0.12
        lo=r-0.25; hi=r+0.25
        for i in range(17):
            a.plot([lo[i],hi[i]],[i,i],color=NUL,lw=1); a.plot(r[i],i,"o",ms=3,color=WARN if rows[i]=="MOFO" else ACC)
        a.axvline(0,color=INK,lw=0.5); a.set_title(c,fontsize=7); a.set_xlabel("Spearman, pair level")
    ax[0].set_yticks(range(17)); ax[0].set_yticklabels(["removed: "+r for r in rows],fontsize=5.3); ax[0].invert_yaxis(); done(fig)

    # ---------- V17
    fig,a=page("V17","Remaining capability range against the jackknifed correlation","mock",w=3.6,h=2.6)
    rr=rng.uniform(0.11,0.21,17); rr[1+ENC.index("MOFO")]=0.115; cc=0.5*rr*4-0.1+rng.normal(0,0.05,17); cc[1+ENC.index("MOFO")]=0.12
    a.scatter(rr,cc,s=12,color=ACC); a.annotate("MOFO removed",(0.115,0.12),xytext=(5,5),textcoords="offset points",fontsize=6,color=WARN)
    a.set_xlabel("capability range remaining"); a.set_ylabel("correlation"); done(fig)

    # ---------- V18
    fig,a=page("V18","Inside-share against effective rank, with rank-matched null","mock",w=3.6,h=2.6)
    er=rng.uniform(20,120,16); ins=0.2+0.003*er+rng.normal(0,0.03,16); xs=np.linspace(15,125,30)
    a.fill_between(xs,0.1+0.0018*xs,0.16+0.0018*xs,color=NUL,alpha=0.5,label="rank-matched null")
    a.scatter(er,ins,s=12,color=ACC,label="encoders"); a.set_xlabel("effective rank"); a.set_ylabel("inside-share"); a.legend(); done(fig)

    # ---------- V19 / V20 MDS with hulls
    def mds_panel(a,title,seed):
        r=np.random.default_rng(seed); pan=r.normal(0,0.35,(16,2)); lat=np.c_[np.linspace(2.2,1.0,8),np.linspace(-0.9,-0.2,8)]+r.normal(0,0.05,(8,2))
        par=np.c_[np.linspace(2.0,1.2,5),np.linspace(1.0,0.5,5)]+r.normal(0,0.05,(5,2))
        for pts,col,name in [(pan,ACC,"panel"),(lat,WARN,"latent ladder"),(par,GRN,"parameter ladder")]:
            h=ConvexHull(pts); a.add_patch(Polygon(pts[h.vertices],closed=True,fc=col,alpha=0.12,ec=col,lw=0.8))
            a.scatter(pts[:,0],pts[:,1],s=10,color=col,label=name,zorder=3)
            for p in pts: a.add_patch(Ellipse(p,0.12,0.08,angle=r.uniform(0,180),fc="none",ec=col,lw=0.4,alpha=0.7))
        a.plot(lat[:,0],lat[:,1],color=WARN,lw=0.6); a.plot(par[:,0],par[:,1],color=GRN,lw=0.6)
        for p,e in zip(pan,ENC): a.text(p[0],p[1]+0.06,e,fontsize=4.2,ha="center")
        a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(title,fontsize=7)
    fig,a=page("V19","Model-level MDS, Procrustes, with convex hulls and bootstrap ellipses","mock",w=4.6,h=3.4)
    mds_panel(a,"stress-1 = 0.xx against null 0.xx",1); a.legend(loc="lower left",fontsize=6); done(fig)
    fig,ax=page("V20","The same map under each of the four measures","mock",h=2.4,nc=4)
    for a,m,s in zip(ax,["CKA","Procrustes","mutual k-NN","CKNNA"],[2,1,3,4]): mds_panel(a,m,s)
    done(fig)

    # ---------- V21 Shepard
    fig,a=page("V21","Shepard plot of the model-level map (supplement)","mock",w=3.4,h=2.6)
    dd=rng.uniform(0.3,1.2,120); a.scatter(dd,dd*rng.normal(1,0.12,120),s=6,color=ACC); a.plot([0.3,1.2],[0.3,1.2],"k--",lw=0.7)
    a.set_xlabel("Procrustes distance"); a.set_ylabel("map distance"); done(fig)

    # ---------- V22-24 E17
    EC=syn(0.9,0.35,0.05)
    fig,a=page("V22","Error-consistency matrix, same seriation as V3","mock",w=3.8,h=3.3); heat(a,EC,"Cohen's kappa error consistency","cividis"); done(fig)
    fig,ax=page("V23","Representational agreement against error consistency, one point per pair","mock",h=2.4,nc=3,sharey=True)
    ec=np.array([EC[i,j] for i,j in PAIRS])
    for a,c in zip(ax,["FETAL PLANES","UCL","African"]):
        a.scatter(cy,ec+rng.normal(0,0.02,120),s=6,color=ACC); a.set_title(c+",  Spearman = 0.xx, p = 0.xx",fontsize=6.5); a.set_xlabel("debiased CKA")
    ax[0].set_ylabel("error consistency"); done(fig)
    fig,a=page("V24","Probe accuracy against error consistency","mock",w=3.4,h=2.6)
    acc=np.array([min(cap[ENC[i]],cap[ENC[j]]) for i,j in PAIRS]); a.scatter(acc,ec,s=6,color=ACC); a.set_xlabel("lower accuracy in the pair"); a.set_ylabel("error consistency"); done(fig)

    # ---------- V25 real
    wl=L("width_vs_n_ladder")["ladder"]; ns=sorted(int(k) for k in wl)
    fig,a=page("V25","Shared-subspace dimension against d/n, composition matched","draft",w=3.6,h=2.6)
    a.plot([wl[str(n)]["d_over_n"] for n in ns],[wl[str(n)]["width_mean"] for n in ns],"-o",color=ACC,ms=3)
    a.set_xscale("log"); a.set_xlabel("d/n"); a.set_ylabel("shared-subspace dimension"); done(fig)

    # ---------- V26
    fig,a=page("V26","Shared-subspace dimension under pooling × cohort","draft",w=3.2,h=2.6)
    G=np.array([[38,41],[42,45]]); im=a.imshow(G,cmap="Blues",vmin=30,vmax=50)
    for i in range(2):
        for j in range(2): a.text(j,i,G[i,j],ha="center",va="center",fontsize=11)
    a.set_xticks([0,1]); a.set_xticklabels(["native","mean-pooled"]); a.set_yticks([0,1]); a.set_yticklabels(["12,058","holdout*"])
    a.set_xlabel("*old positional 4,878; recomputed on the 4,654 holdout",fontsize=5.5); done(fig)

    # ---------- V27 real
    fig,a=page("V27","Mean mutual k-NN under each pair-set definition","draft",w=4.2,h=2.6)
    ps=[("all 120",0.128555),("independent 117",0.129048),("lineage 3",0.109337),("BACKBONE 116",0.128457),("ViT-B/16 111",0.126835),("registry coarse 41",0.151074)]
    a.barh(range(6),[v for _,v in ps],color=[ACC,ACC,WARN,NUL,NUL,PUR]); a.set_yticks(range(6)); a.set_yticklabels([n for n,_ in ps],fontsize=6.5)
    a.set_xlabel("mutual k-NN, k=49"); a.invert_yaxis(); done(fig)

    # ---------- V28
    fig,a=page("V28","How far each convention moves the headline, against the effects the paper reports","mixed",w=4.4,h=2.8)
    items=[("sample size, 12,058 → 400\n(dimension)",216,PUR),("pair-set definition\n(mutual k-NN)",17.5,PUR),("cohort\n(dimension)",10.5,PUR),("pooling\n(dimension)",7.9,PUR),
           ("lineage stratum\n(CKA, an effect)",0.3,ACC),("cross-family contrast\n(an effect, mock)",4,ACC)]
    a.barh(range(len(items)),[v for _,v,_ in items],color=[c for *_,c in items]); a.set_xscale("log")
    a.set_yticks(range(len(items))); a.set_yticklabels([n for n,_,_ in items],fontsize=6); a.invert_yaxis(); a.set_xlabel("change in the reported value (%)"); done(fig)

    # ---------- V29
    fig,ax=page("V29","Per-encoder frame MDS, 387 frames, coloured by plane","mock",h=2.6,nc=7)
    for a,e in zip(ax,["FetalCLIP","DINOv2-B","RAD-DINO","SAM","USFM","MOFO","ResNet50"]):
        for pi,(p,c) in enumerate(zip(PLANES,PCOL)):
            cen=rng.normal(0,1.2,2); pts=cen+rng.normal(0,0.5,(60,2)); a.scatter(pts[:,0],pts[:,1],s=2,color=c,label=p)
        a.set_title(e,fontsize=6.5); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal")
    ax[0].legend(fontsize=4.5,markerscale=3,loc="lower left"); done(fig)

    # ---------- V30
    fig,a=page("V30","Procrustes overlay of two encoders' frame maps","mock",w=3.8,h=3.3)
    A=rng.normal(0,1,(120,2)); B=A+rng.normal(0,0.35,(120,2)); cols=[PCOL[i%6] for i in range(120)]
    a.scatter(A[:,0],A[:,1],s=5,c=cols); 
    for p,q in zip(A,B): a.annotate("",xy=q,xytext=p,arrowprops=dict(arrowstyle="-",lw=0.4,color="#777"))
    a.set_title("FetalCLIP → DINOv2-B after rotation; line = frame displacement",fontsize=6.5); a.set_xticks([]); a.set_yticks([]); a.set_aspect("equal"); done(fig)

    with PdfPages(O+"MIDL_figure_mockups.pdf") as pdf:
        for vid,fig in figs:
            fig.savefig(O+vid+".png",dpi=170); pdf.savefig(fig); plt.close(fig)
    print(len(figs),"figures")

if __name__ == "__main__":
    main()
