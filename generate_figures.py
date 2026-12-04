"""Generate manuscript Figures 2–7 from the analysed experimental results.
Inputs: CSV summaries from analyse_results.py (default: analysis/).
Outputs: PNG (300 dpi) and vector PDF figures (default: figures/).
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

BLUE='#2b6ca3'; ORANGE='#dc792b'; GREY='#666666'; LIGHT_BLUE='#82a8c9'
CLASSES=['N','SVEB','VEB']


def style(ax):
    ax.set_axisbelow(True); ax.grid(True,alpha=.25,linewidth=.65)


def save(fig,out,num):
    for ext in ['png','pdf']:
        fig.savefig(out/f'Figure_{num}.{ext}',dpi=300,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def bars(ax,frame,labels):
    x=np.arange(len(labels)); width=.36
    for protocol,dx,color,name in [('intra',-width/2,BLUE,'Intra-patient'),('inter',width/2,ORANGE,'Inter-patient')]:
        ax.bar(x+dx,frame[f'{protocol}_mean'],width,yerr=frame[f'{protocol}_sd'],capsize=2,color=color,label=name,error_kw={'elinewidth':.8,'capthick':.8})
    ax.set_xticks(x,labels); style(ax)


def figure2(a,out):
    t=pd.read_csv(a/'table3_global.csv'); fig,ax=plt.subplots(figsize=(9.2,4.1))
    bars(ax,t,['Acc','B-Acc','Ma-Pre','Ma-Sp','Ma-F1','W-F1','MCC'])
    for i,row in t.iterrows():
        ax.text(i,max(row.intra_mean+row.intra_sd,row.inter_mean+row.inter_sd)+.035,f'Δ={row.delta:.3f}',ha='center',fontsize=8,color=GREY)
    ax.set_ylim(0,1.16); ax.set_ylabel('Score'); ax.legend(loc='lower left',fontsize=8)
    fig.tight_layout(); save(fig,out,2)


def figure3(a,out):
    t=pd.read_csv(a/'table4_classwise.csv').set_index('metric'); fig,axes=plt.subplots(1,4,figsize=(11,4.0),sharey=True)
    for ax,(m,title) in zip(axes,[('Se','Sensitivity (Se)'),('P','Positive predictivity (+P)'),('Sp','Specificity (Sp)'),('F1','F1-score')]):
        bars(ax,t.loc[[f'{m}_{c}' for c in CLASSES]],CLASSES); ax.set_title(title,fontsize=10); ax.set_ylim(0,1.07)
    axes[0].set_ylabel('Score'); handles,labels=axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.11,1,1)); save(fig,out,3)


def figure4(a,out):
    fig,axes=plt.subplots(1,2,figsize=(8.8,4.2),layout='constrained')
    for ax,protocol,title in zip(axes,['intra','inter'],['(a) Intra-patient','(b) Inter-patient (DS1→DS2)']):
        cm=pd.read_csv(a/f'figure4_{protocol}_row_normalised.csv')[CLASSES].to_numpy()
        im=ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
        for i in range(3):
            for j in range(3): ax.text(j,i,f'{cm[i,j]*100:.2f}%',ha='center',va='center',color='white' if cm[i,j]>.55 else 'black',fontsize=10)
        ax.set_xticks(range(3),CLASSES); ax.set_yticks(range(3),CLASSES); ax.set_title(title); ax.set_xlabel('Predicted')
    axes[0].set_ylabel('True'); fig.colorbar(im,ax=axes,shrink=.86); save(fig,out,4)


def figure5(a,out):
    t=pd.read_csv(a/'table6_leakage.csv'); x=t.nominal_pct.to_numpy(); fig,axes=plt.subplots(1,2,figsize=(9.8,4.0))
    for ax in axes:
        ax.set_xscale('symlog',linthresh=.5,linscale=.35,base=10); ax.set_xlim(0,110); ax.xaxis.set_major_locator(FixedLocator(x)); ax.xaxis.set_major_formatter(FixedFormatter([f'{p:g}' for p in x])); ax.tick_params(axis='x',labelsize=8); ax.set_xlabel('Nominal contamination-pool fraction (%)'); style(ax)
    for m,label,color in [('F1_SVEB','F1-score (SVEB)',ORANGE),('macro_f1','Macro-F1',BLUE),('accuracy','Overall accuracy',GREY)]:
        axes[0].errorbar(x,t[m+'_mean'],yerr=t[m+'_sd'],color=color,marker='o',ms=4,capsize=2,label=label)
    axes[0].set_ylim(0,1.05); axes[0].set_ylabel('Score'); axes[0].set_title('(a) Dose-response'); axes[0].legend(loc='lower right',fontsize=8)
    y=t.gap_recovered_pct.to_numpy(); axes[1].plot(x,y,color=ORANGE,marker='s',ms=4)
    for p in [1,5]:
        idx=np.where(x==p)[0][0]; axes[1].scatter(x[idx],y[idx],facecolors='none',edgecolors=ORANGE,s=65); axes[1].annotate(f'{p}%: {y[idx]:.1f}%',(x[idx],y[idx]),xytext=(6,-14),textcoords='offset points',fontsize=8)
    axes[1].set_ylim(-3,105); axes[1].set_ylabel('Recovered fraction of the E1\nSVEB F1 gap (%)'); axes[1].set_title('(b) Fraction of the gap recovered')
    fig.tight_layout(); save(fig,out,5)


def figure6(a,out):
    t=pd.read_csv(a/'E2_03_by_fold_12.csv'); fig,axes=plt.subplots(1,2,figsize=(9.3,4.0))
    for ax,m,title in zip(axes,['Macro F1','F1 (SVEB)'],['(a) Macro-F1','(b) F1-score (SVEB)']):
        x=t[m+' intra'].to_numpy(); y=t[m+' inter'].to_numpy()
        for v,w in zip(x,y): ax.plot([0,1],[v,w],color='#a0a0a0',lw=1,alpha=.8,zorder=1)
        ax.plot([0,1],[x.mean(),y.mean()],color='black',lw=2.2,zorder=2)
        ax.scatter(np.zeros(len(x)),x,color=BLUE,s=30,zorder=3,label='Intra-patient'); ax.scatter(np.ones(len(y)),y,color=ORANGE,s=30,zorder=3,label='Inter-patient')
        ax.text(.5,.065,f'Δ = {(x-y).mean():.3f}\n{(x>y).sum()}/{len(x)} folds',ha='center',transform=ax.transAxes,color=GREY,fontsize=9)
        ax.set_xlim(-.55,1.35); ax.set_ylim(0,1.05); ax.set_xticks([0,1],['Intra','Inter']); ax.set_ylabel('Score'); ax.set_title(title); style(ax)
    axes[0].legend(loc='lower left',fontsize=8,frameon=False,bbox_to_anchor=(0,.19)); fig.tight_layout(); save(fig,out,6)


def figure7(a,out):
    t=pd.read_csv(a/'figure7_per_record.csv',dtype={'record':str}); t=t[t.n_SVEB>0].copy(); tab=pd.read_csv(a/'table8_per_record.csv'); x=np.arange(len(t)); colors=[ORANGE if r=='232' else LIGHT_BLUE for r in t.record]
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.2))
    axes[0].bar(x,t.n_SVEB,color=colors); axes[0].set_yscale('log'); axes[0].set_ylim(.7,2000); axes[0].set_ylabel('SVEB beats in DS2 (log)'); axes[0].set_title('(a) SVEB support per record'); axes[0].text(2,310,f'232: {t.loc[t.record=="232","share_pct"].iloc[0]:.1f}% of all\nSVEB beats in DS2',color=ORANGE,fontsize=8)
    axes[1].bar(x,t.sensitivity_mean,yerr=t.sensitivity_sd,color=colors,capsize=2,error_kw={'elinewidth':.9}); axes[1].set_ylim(0,.8); axes[1].set_ylabel('Se (SVEB)'); axes[1].set_title('(b) SVEB sensitivity per record')
    for label,color,linestyle in [('Pooled','black','--'),('Pooled excluding 232',BLUE,':')]:
        v=tab.loc[tab.record==label,'sensitivity_mean'].iloc[0]; axes[1].axhline(v,color=color,linestyle=linestyle,lw=1); axes[1].text(len(t)-.5,v+.012,f'{"pooled Se" if label=="Pooled" else "excluding 232"} = {v:.4f}',ha='right',color=color,fontsize=8)
    for ax in axes: ax.set_xticks(x,t.record,rotation=90); ax.tick_params(axis='x',labelsize=8); ax.set_xlabel('Record'); style(ax)
    fig.tight_layout(); save(fig,out,7)


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--analysis',type=Path,default=Path('analysis')); parser.add_argument('--out',type=Path,default=Path('figures')); args=parser.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':True,'axes.spines.right':True,'pdf.fonttype':42})
    for fn in [figure2,figure3,figure4,figure5,figure6,figure7]: fn(args.analysis,args.out)
    print(f'Figures 2–7 saved as PNG (300 dpi) and PDF in {args.out}')

if __name__=='__main__': main()
