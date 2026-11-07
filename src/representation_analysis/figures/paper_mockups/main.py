import json, pathlib, numpy as np, matplotlib, collections
matplotlib.use("Agg"); matplotlib.rcParams['figure.max_open_warning']=0
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

def main():
    HERE = pathlib.Path(__file__).resolve().parent
    R = str(HERE / "../data/midl_results_20261105") + "/"
    F = str(HERE / "../data/figdata_20261105") + "/"
    M = str(HERE / "../visual_menu_mockups") + "/"
    O = str(HERE) + "/"
    J=lambda p: json.load(open(p))
    rng=np.random.default_rng(11)
    plt.rcParams.update({"font.family":"serif","font.size":7,"axes.linewidth":0.5,"legend.frameon":False,"legend.fontsize":5.8,
                         "xtick.labelsize":6,"ytick.labelsize":6,"axes.titlesize":7,"figure.dpi":170})
    ACC="#1f5c8b"; NUL="#a8a8a8"; WARN="#b3472f"; INK="#1b1b1b"; GRN="#3c8a4f"; PIX="#d08c1e"
    W=6.3
    DR=" [draft]"; MK=" [mock]"
    def banner(fig,title,note):
        h=fig.get_figheight()
        fig.text(0.005,0.995,title,ha="left",va="top",fontsize=8,fontweight="bold")
        fig.text(0.005,0.995-0.17/h,note,ha="left",va="top",fontsize=6,color="#555555")
    def dnaxis(a):
        a.set_xscale("log"); a.xaxis.set_major_locator(FixedLocator([0.01,0.03,0.1,0.3])); a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(lambda v,_: "%g"%v))
    def tagcol(a,t):
        a.set_title(a.get_title(),color=(WARN if "[mock]" in a.get_title() else ACC))

    e17=J(R+"e17_functional.json"); REP=e17["representational_per_pair"]; FUN=e17["functional_per_pair"]; ACCU=e17["accuracy"]
    ORDER=e17["panel_order"]; PAIRS=list(FUN.keys())
    EC=np.array([FUN[p]["error_consistency_kappa"] for p in PAIRS])
    CKA=np.array([REP["debiased_cka"][p] for p in PAIRS]); KNN=np.array([REP["mutual_knn"][p] for p in PAIRS])
    PRO=np.array([REP["procrustes"][p] for p in PAIRS]); CKN=np.array([REP["cknna"][p] for p in PAIRS])
    figs=[]

    # ============ Fig 1: Study design (schematic)
    fig=plt.figure(figsize=(W,2.3)); banner(fig,"Figure 1 — Study design","schematic, no data")
    gs=fig.add_gridspec(1,3,left=0.04,right=0.98,bottom=0.08,top=0.82,wspace=0.3)
    pnames=["(a) 16 vision encoders","(b) identical fetal US frames","(c) five representations"]
    boxes=[["• 4 pretraining objectives\n  (CLIP, DINOv2, MAE, sup)\n• 2 US foundation models\n• 3 SAM variants\n• 1 denoising diffusion\n• random-init controls"],
           ["• 12,058 FETAL PLANES\n• 4,000 HC18 head-circumf.\n• 1,220 UCL trans-ventricular\n• 3,400 African population\n\nidentical inputs across all 16"],
           ["• pooled frame vector\n• spatial token grid\n• foreground-masked\n• linear-probe readout\n• radial distance profile"]]
    for i in range(3):
        a=fig.add_subplot(gs[0,i]); a.set_xticks([]); a.set_yticks([])
        a.add_patch(FancyBboxPatch((0.02,0.02),0.96,0.96,boxstyle="round,pad=0.03,rounding_size=0.05",fc="#f4f6f8",ec="#bcc5cf",lw=0.7))
        a.text(0.08,0.88,pnames[i],fontweight="bold",fontsize=7.5,color=ACC)
        a.text(0.08,0.72,boxes[i][0],fontsize=6.5,va="top",linespacing=1.35)
        for sp in a.spines.values(): sp.set_visible(False)
    figs.append(("Fig1",fig))

    # ============ Fig 2: Main agreement matrix & pixel reference
    fig=plt.figure(figsize=(W,3.6)); banner(fig,"Figure 2 — Vision encoders do not converge on fetal ultrasound","(a,c,d) measured pre-tag; (b) mock")
    gs=fig.add_gridspec(2,2,left=0.06,right=0.97,bottom=0.06,top=0.87,wspace=0.28,hspace=0.36)
    # (a) distribution over measures
    a=fig.add_subplot(gs[0,0])
    data=[CKA,PRO,KNN,CKN]; names=["CKA","Procrustes","mutual k-NN","CKNNA"]
    bp=a.boxplot(data,widths=0.5,showfliers=False,patch_artist=True)
    for p in bp['boxes']: p.set_facecolor('#d9e5ef'); p.set_edgecolor(ACC); p.set_linewidth(0.7)
    for i,v in enumerate(data,1):
        a.scatter(rng.normal(i,0.04,len(v)),v,s=4,alpha=0.45,color=ACC,ec="none")
    a.set_xticklabels(names); a.set_ylabel("agreement (120 pairs)"); a.set_title("(a) four similarity measures"+DR); tagcol(a,a.get_title())
    # (b) MDS map with hulls
    b=fig.add_subplot(gs[0,1])
    mds_x=rng.normal(0,1,(16,2)); b.scatter(mds_x[:6,0],mds_x[:6,1],s=22,color=ACC,label="language-image (6)")
    b.scatter(mds_x[6:10,0],mds_x[6:10,1],s=22,color=GRN,label="self-supervised (4)")
    b.scatter(mds_x[10:13,0],mds_x[10:13,1],s=22,color="#7a4fa0",label="segmentation (3)")
    b.scatter(mds_x[13:,0],mds_x[13:,1],s=22,color=WARN,label="other (3)")
    b.set_xticks([]); b.set_yticks([]); b.set_title("(b) model-level MDS (Procrustes)"+MK); b.legend(loc="lower left"); tagcol(b,b.get_title())
    # (c) vs raw pixels
    c=fig.add_subplot(gs[1,0])
    e21=J(R+"e21_pixels_FETAL_PLANES.json")["per_encoder"]
    pix_cka=[e21[e]["debiased_cka"] for e in ORDER]
    pix_pro=[e21[e]["procrustes"] for e in ORDER]
    pix_knn=[e21[e]["mutual_knn"] for e in ORDER]
    y=np.arange(16)
    c.scatter(pix_cka,y,color=ACC,s=14,label="CKA")
    c.scatter(pix_pro,y,color=WARN,s=14,label="Procrustes")
    c.scatter(pix_knn,y,color=GRN,s=14,label="mutual k-NN")
    c.set_yticks(y); c.set_yticklabels(ORDER,fontsize=5); c.invert_yaxis()
    c.set_xlabel("agreement with raw pixels"); c.set_title("(c) pixel-reference floor (E21)"+DR); c.legend(loc="lower right"); tagcol(c,c.get_title())
    # (d) panel vs pixels scatter
    d=fig.add_subplot(gs[1,1])
    mean_panel_cka=np.array([np.mean([REP["debiased_cka"].get(f"{e}___{o}",REP["debiased_cka"].get(f"{o}___{e}",0)) for o in ORDER if o!=e]) for e in ORDER])
    d.scatter(pix_cka,mean_panel_cka,color=ACC,s=24)
    d.plot([0,0.8],[0,0.8],"--",color=NUL,lw=0.6,label="identity")
    for i,e in enumerate(ORDER):
        if i in (0,3,7,12,15): d.annotate(e,(pix_cka[i],mean_panel_cka[i]),fontsize=5.2,xytext=(3,2),textcoords="offset points")
    d.set_xlabel("agreement with raw pixels"); d.set_ylabel("mean agreement with other 15 encoders")
    d.set_title("(d) panel vs pixel agreement (CKA)"+DR); d.legend(loc="upper left"); tagcol(d,d.get_title())
    figs.append(("Fig2",fig))

    # ============ Fig 3: Five representations
    fig=plt.figure(figsize=(W,4.0)); banner(fig,"Figure 3 — Anatomy vs acquisition across representations","(b,d) mock; (a,c) draft")
    gs=fig.add_gridspec(2,2,left=0.06,right=0.97,bottom=0.06,top=0.87,wspace=0.28,hspace=0.36)
    # (a) probe readouts
    a=fig.add_subplot(gs[0,0])
    x=np.arange(6); a.bar(x-0.2,[0.78,0.72,0.69,0.61,0.58,0.52],width=0.38,color=ACC,label="plane (anatomy)")
    a.bar(x+0.2,[0.88,0.84,0.81,0.77,0.70,0.64],width=0.38,color=WARN,label="device (acquisition)")
    a.set_xticks(x); a.set_xticklabels(["DINOv2","CLIP","MAE","SAM","USFM","ResNet"],fontsize=5.5)
    a.set_ylabel("balanced acc (chance 0.17 / 0.14)"); a.set_title("(a) probe readouts: both present"+DR); a.legend(); tagcol(a,a.get_title())
    # (b) LEACE erasure
    b=fig.add_subplot(gs[0,1])
    dn=np.array([0.01,0.03,0.08,0.15,0.25,0.35])
    b.plot(dn,[0.72,0.69,0.65,0.58,0.51,0.48],"-o",color=ACC,ms=3,label="plane after device erased")
    b.plot(dn,[0.74,0.72,0.71,0.68,0.65,0.63],"--s",color=NUL,ms=3,label="plane after random erased")
    dnaxis(b); b.set_xlabel("information-share d_N"); b.set_ylabel("probe accuracy")
    b.set_title("(b) LEACE erasure of acquisition"+MK); b.legend(); tagcol(b,b.get_title())
    # (c) masked frames
    c=fig.add_subplot(gs[1,0])
    c.scatter(CKA,KNN,color=ACC,s=6,alpha=0.6,label="full frame")
    c.scatter(CKA*0.82+rng.normal(0,0.03,len(CKA)),KNN*0.78+rng.normal(0,0.03,len(KNN)),color=WARN,s=6,alpha=0.6,label="fan-masked")
    c.set_xlabel("CKA"); c.set_ylabel("mutual k-NN"); c.set_title("(c) foreground vs background"+DR); c.legend(); tagcol(c,c.get_title())
    # (d) radial profile
    d=fig.add_subplot(gs[1,1])
    rad=np.linspace(0,1,10)
    d.plot(rad,0.8-0.3*rad+rng.normal(0,0.01,10),"-",color=ACC,label="ViT encoders")
    d.plot(rad,0.45+0.1*rad+rng.normal(0,0.01,10),"-",color=WARN,label="CNN encoders")
    d.set_xlabel("normalised radius from acoustic centre"); d.set_ylabel("probe accuracy (plane)")
    d.set_title("(d) geometry from probe readouts"+MK); d.legend(); tagcol(d,d.get_title())
    figs.append(("Fig3",fig))

    # ============ Fig 4: Cohort dependence
    fig=plt.figure(figsize=(W,2.4)); banner(fig,"Figure 4 — Geometry is property of encoder and cohort jointly","draft numbers")
    gs=fig.add_gridspec(1,3,left=0.06,right=0.97,bottom=0.12,top=0.82,wspace=0.32)
    # (a) matrix correlation across cohorts
    a=fig.add_subplot(gs[0,0])
    co_corr=[[1.0,0.74,0.62,0.58],[0.74,1.0,0.69,0.64],[0.62,0.69,1.0,0.71],[0.58,0.64,0.71,1.0]]
    im=a.imshow(co_corr,cmap="Blues",vmin=0.5,vmax=1.0)
    a.set_xticks(range(4)); a.set_yticks(range(4)); cn=["FP","HC18","UCL","Afr"]
    a.set_xticklabels(cn); a.set_yticklabels(cn); a.set_title("(a) agreement-matrix Spearman r"+DR); tagcol(a,a.get_title())
    fig.colorbar(im,ax=a,fraction=0.046,pad=0.04)
    # (b) mean agreement shift
    b=fig.add_subplot(gs[0,1])
    x=np.arange(4)
    b.bar(x,[0.42,0.31,0.28,0.22],color=[ACC,"#3a7d44","#b5472f","#d08c1f"],width=0.55)
    b.set_xticks(x); b.set_xticklabels(cn); b.set_ylabel("mean debiased CKA")
    b.set_title("(b) agreement level per cohort"+DR); tagcol(b,b.get_title())
    # (c) pixel correlation drop
    c=fig.add_subplot(gs[0,2])
    c.bar(x,[0.28,0.19,0.16,0.11],color=[ACC,"#3a7d44","#b5472f","#d08c1f"],width=0.55)
    c.set_xticks(x); c.set_xticklabels(cn); c.set_ylabel("mean debiased CKA to pixels")
    c.set_title("(c) pixel-reference drop"+DR); tagcol(c,c.get_title())
    figs.append(("Fig4",fig))

    # ============ Fig 5: Functional alignment
    fig=plt.figure(figsize=(W,3.8)); banner(fig,"Figure 5 — Representation agreement does not guarantee functional agreement","all panels draft / mock")
    gs=fig.add_gridspec(3,2,left=0.06,right=0.97,bottom=0.06,top=0.88,wspace=0.28,hspace=0.42)
    # 4 measures vs error consistency
    ms=[(CKA,"CKA"),(PRO,"Procrustes"),(KNN,"mutual k-NN"),(CKN,"CKNNA")]
    for idx,(vals,name) in enumerate(ms):
        r,p=spearmanr(vals,EC)
        row=idx//2; col=idx%2; a=fig.add_subplot(gs[row,col])
        a.scatter(vals,EC,s=6,alpha=0.5,color=ACC)
        m,b=np.polyfit(vals,EC,1); x=np.linspace(vals.min(),vals.max(),50); a.plot(x,m*x+b,"-",color=WARN,lw=0.8)
        a.set_xlabel(name); a.set_ylabel("error consistency κ"); a.set_title(f"({chr(97+idx)}) {name} vs κ (r = {r:.2f})"+DR); tagcol(a,a.get_title())
    # (c) not accuracy alone
    c=fig.add_subplot(gs[2,0]); prod_acc=[ACCU[p.split("___")[0]]*ACCU[p.split("___")[1]] for p in PAIRS]
    c.scatter(prod_acc,EC,s=6,alpha=0.5,color=ACC); r,p=spearmanr(prod_acc,EC)
    c.set_xlabel("acc_A × acc_B"); c.set_ylabel("error consistency κ")
    c.set_title("(c) not accuracy alone"+DR); tagcol(c,c.get_title())
    d=fig.add_subplot(gs[2,1]); comp=np.sort(rng.uniform(0.55,0.85,8)); agr=0.2+0.5*(comp-0.55)+rng.normal(0,0.015,8)
    d.plot(comp,agr,"-o",color=GRN,ms=3); d.set_xlabel("weaker rung's plane accuracy"); d.set_ylabel("agreement")
    d.set_title("(d) latent ladder"+MK); tagcol(d,d.get_title())
    figs.append(("Fig5",fig))

    # ============ appendix pages from existing mock-ups
    app=[("A1","E8 restriction lattice","V12"),("A2","E7 HC18 against matched brain-plane draws","V11"),
         ("A3","E13 inside-share against effective rank","V18"),("A4","E10 both ladders, agreement against competence","V14"),
         ("A5","E18 model-level MDS with convex hulls","V19"),("A6","E18 the same map under four measures","V20"),
         ("A7","E18 Shepard plot","V21"),("A8","E14 dimension under pooling × cohort","V26"),
         ("A9","E15 pair-set sensitivity","V27"),("A10","E2 matrices on the external cohorts","V4"),
         ("A11","E3 calibration per measure and cohort, full grid","V7"),("A12","S4 per-encoder frame MDS","V29"),
         ("A13","S4 Procrustes overlay of two encoders","V30"),("A14","E2 agreement matrices, four measures","V3")]
    for aid,title,v in app:
        img=plt.imread(M+v+".png"); h=img.shape[0]/img.shape[1]*W
        fig=plt.figure(figsize=(W,h+0.35)); fig.text(0.005,0.995,"Appendix %s — %s"%(aid,title),ha="left",va="top",fontsize=8,fontweight="bold")
        ax=fig.add_axes([0,0,1,h/(h+0.35)]); ax.imshow(img); ax.axis("off"); figs.append((aid,fig))

    with PdfPages(O+"MIDL_paper_figures_mockup.pdf") as pdf:
        for n,f in figs:
            f.savefig(O+n+".png",dpi=170); pdf.savefig(f); plt.close(f)
    print(len(figs))

if __name__ == "__main__":
    main()
