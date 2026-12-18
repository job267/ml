import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import json,numpy as np
from pathlib import Path
def read(p):return json.loads(Path(p+'.json').read_bytes())
def make():
    stats=read('analysis')['stats']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    fig,axes=plt.subplots(1,2,figsize=(8,3.15),layout='constrained')
    for ax,key,caption in zip(axes,['continued','dpo'],['SFT + SFT','SFT + DPO']):
        m=np.array(stats[key]['matrix'])
        frac=m/m.sum(1)[:,None]
        ax.imshow(frac,cmap='Blues',vmin=0,vmax=1)
        for i,j in np.ndindex(m.shape):
            if m[i,j]:
                ax.text(j,i,m[i,j],va='center',ha='center',fontsize=9,color='white' if frac[i,j]>.5 else '#152f43')
        ax.set(xticks=range(8),yticks=range(8),xticklabels=list('ABCDEFGH'),yticklabels=list('ABCDEFGH'),title=caption)
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.savefig('confusion.png',dpi=240)
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8.4,2.65),layout='constrained')
    for ax,h,color,caption in zip(axes,read('results/history'),['#315675','#008172','#a45625'],['SFT','Continued SFT','DPO']):
        x=np.array(h['losses'])
        ax.plot(np.arange(1,len(x)+1),x,color=color,alpha=.18,lw=1)
        ax.plot(np.arange(20,len(x)+1),np.convolve(x,np.ones(20)/20,'valid'),color=color,lw=1.8)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylim(bottom=0)
        ax.set_title(caption)
        ax.grid(axis='y',alpha=.18)
        ax.set_xlabel('Step')
    fig.savefig('loss.png',dpi=240)
    plt.close(fig)
if __name__=='__main__':make()
