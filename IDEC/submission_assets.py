"""Build report tables and scientific figures from verified archived evidence."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from idec_final.utils import ROOT

LABELS = {'uniform':'Ordinary IDEC', 'fixed':'Fixed Gaussian', 'adaptive':'Adaptive Gaussian',
          'adaptive_product':r'Gaussian $\times$ saliency'}
ARMS = tuple(LABELS)
COLORS = ['#66727C', '#BC7135', '#255795', '#629D89']


def read(path):
    with path.open(encoding='utf-8') as file:
        return list(csv.DictReader(file))


def write(path, text):
    path.write_text(text+'\n', encoding='utf-8', newline='\n')


def save_figure(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=190, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    plt.close(fig)


def build(evidence, output):
    output.mkdir(parents=True, exist_ok=True)
    summary = {(r['dataset'],r['arm']): r for r in read(evidence/'summary.csv')}
    rows = read(evidence/'per_seed.csv')
    paired = read(evidence/'paired.csv')
    def val(dataset, arm, metric='test_hungarian_acc_pct', digits=2):
        row = summary[dataset,arm]
        return f"{float(row[metric+'_mean']):.{digits}f} $\\pm$ {float(row[metric+'_sd']):.{digits}f}"
    table = [r'\begin{tabular}{llrrr}\toprule', r'Dataset & Method & ACC (\%) & NMI & ARI\\\midrule']
    for dataset in ('mnist','svhn'):
        for arm in ARMS:
            table.append(' & '.join([dataset.upper(), LABELS[arm], val(dataset,arm), val(dataset,arm,'nmi',3),
                                     val(dataset,arm,'ari',3)])+r'\\')
        if dataset=='mnist': table.append(r'\midrule')
    table += [r'\bottomrule\end{tabular}']
    write(output/'metrics.tex','\n'.join(table))
    table = [r'\begin{tabular}{lrr}\toprule', r'Method & MNIST ACC (\%) & SVHN ACC (\%)\\\midrule']
    for arm in ARMS:
        table.append(' & '.join([LABELS[arm],val('mnist',arm),val('svhn',arm)])+r'\\')
    table.append(r'\bottomrule\end{tabular}')
    write(output/'accuracy.tex','\n'.join(table))
    table = [r'\begin{tabular}{llrrrr}\toprule',r'Dataset & Contrast & Seed 0 & Seed 1 & Seed 2 & Mean\\\midrule']
    for dataset in ('mnist','svhn'):
        for second, name in [('uniform','Adaptive $-$ IDEC'), ('fixed','Adaptive $-$ fixed')]:
            items = sorted([r for r in paired if r['dataset']==dataset and r['first']=='adaptive' and r['second']==second],key=lambda r:int(r['seed']))
            values = [float(r['test_hungarian_acc_pct']) for r in items]
            table.append(' & '.join([dataset.upper(),name,*[f'{v:+.2f}' for v in values],f'{np.mean(values):+.2f}'])+r'\\')
    table.append(r'\bottomrule\end{tabular}')
    write(output/'paired.tex','\n'.join(table))
    macros=[]
    for dataset in ('mnist','svhn'):
        for arm, macro in [('uniform','IDEC'),('fixed','Fixed'),('adaptive','Adaptive'),('adaptive_product','Product')]:
            macros.append('\\newcommand{\\'+dataset.upper()+macro+'ACC}{'+f"{float(summary[dataset,arm]['test_hungarian_acc_pct_mean']):.2f}"+'}')
    write(output/'numbers.tex','\n'.join(macros))
    plt.rcParams.update({'font.size':11, 'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.labelcolor':'#19344C', 'text.color':'#19344C'})
    fig,axes=plt.subplots(1,2,figsize=(9.6,3.1),layout='constrained')
    for ax,dataset in zip(axes,('mnist','svhn')):
        for j,arm in enumerate(ARMS):
            values=[float(r['test_hungarian_acc_pct']) for r in sorted(rows,key=lambda r:int(r['seed'])) if r['dataset']==dataset and r['arm']==arm]
            ax.scatter(np.full(3,j)+[-.09,0,.09],values,s=32,color=COLORS[j],zorder=3)
            ax.errorbar(j,np.mean(values),yerr=np.std(values,ddof=1),fmt='D',color=COLORS[j],capsize=5,markersize=6)
        ax.set_xticks(range(4),['IDEC','Fixed G','Adaptive G',r'G $\times$ S'])
        ax.set_title(dataset.upper(),weight='bold'); ax.set_ylabel('Test clustering ACC (%)')
        ax.grid(axis='y',alpha=.18)
    save_figure(fig, output/'results')
    fig,axes=plt.subplots(1,2,figsize=(9.6,2.8),layout='constrained')
    for ax,dataset in zip(axes,('mnist','svhn')):
        for j,second in enumerate(('uniform','fixed')):
            values=[float(r['test_hungarian_acc_pct']) for r in paired if r['dataset']==dataset and r['first']=='adaptive' and r['second']==second]
            ax.scatter(values,[j-.10,j,j+.10],s=42,color='#255795')
            ax.scatter(np.mean(values),j,marker='D',color='#BC7135',s=60)
        ax.axvline(0,color='#777777',linewidth=.8)
        ax.set_yticks([0,1],['Adaptive - IDEC','Adaptive - fixed']); ax.invert_yaxis()
        ax.set_title(dataset.upper(),weight='bold'); ax.set_xlabel('Within-seed ACC difference (pp)')
        ax.grid(axis='x',alpha=.18)
    save_figure(fig, output/'paired')
    with np.load(ROOT/'mnist_gaussian/results/preview.npz') as d: mnist=dict(d)
    with np.load(ROOT/'svhn_saliency/results/preview.npz') as d: svhn=dict(d)
    with np.load(ROOT/'svhn_gaussian/results/preview.npz') as d: svhn_g=dict(d)
    for source in (mnist,svhn): np.testing.assert_array_equal(source['ids'],np.arange(16))
    fig,axes=plt.subplots(2,8,figsize=(9.5,2.6))
    for j in range(8):
        axes[0,j].imshow(mnist['images'][j],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
        axes[1,j].imshow(svhn['images'][j].transpose(1,2,0),interpolation='nearest')
        for row in range(2): axes[row,j].set_xticks([]); axes[row,j].set_yticks([])
    axes[0,0].set_ylabel('MNIST',weight='bold'); axes[1,0].set_ylabel('SVHN',weight='bold')
    fig.subplots_adjust(wspace=.05,hspace=.12)
    save_figure(fig,output/'examples')
    fig,axes=plt.subplots(2,4,figsize=(8.8,4),layout='constrained')
    titles=['Observed image','Contrast saliency','Fixed Gaussian','Adaptive Gaussian']
    for j,title in enumerate(titles): axes[0,j].set_title(title,fontsize=11)
    for i,(name,source,gs) in enumerate([('MNIST',mnist,mnist),('SVHN',svhn,svhn_g)]):
        side=28 if i==0 else 32
        pixels=source['images'][0] if i==0 else source['images'][0].transpose(1,2,0)
        axes[i,0].imshow(pixels,cmap='gray',interpolation='nearest')
        axes[i,1].imshow(source['saliency'][0].reshape(side,side),cmap='magma',interpolation='nearest')
        yy,xx=np.mgrid[:side,:side]
        fixed=np.exp(-((xx-(side-1)/2)**2+(yy-(side-1)/2)**2)/(2*(side/4)**2))
        fixed=.25+.75*fixed/fixed.mean()
        adaptive=gs['adaptive'][0].reshape(side,side)
        maximum=max(fixed.max(),adaptive.max())
        for j,weights in [(2,fixed),(3,adaptive)]:
            axes[i,j].imshow(weights,cmap='viridis',vmin=.25,vmax=maximum,interpolation='nearest')
            center=((side-1)/2,(side-1)/2) if j==2 else gs['centers'][0]
            axes[i,j].plot(*center,marker='+',color='white',markersize=11)
        axes[i,0].set_ylabel(name,weight='bold')
        for ax in axes[i]: ax.set_xticks([]); ax.set_yticks([])
    save_figure(fig,output/'weights')
    print(f'Wrote 4 tables and 4 figure pairs to {output}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,default=ROOT/'gaussian_center')
    parser.add_argument('--output',type=Path,default=ROOT/'submission')
    args=parser.parse_args(); build(args.evidence,args.output)
