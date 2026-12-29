from report import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
mpl.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.titleweight':'bold','axes.titlelocation':'left','axes.labelcolor':'#19364c','text.color':'#19364c','axes.edgecolor':'#8a9ca9','axes.titlesize':11,'figure.dpi':130,'savefig.dpi':330,'legend.frameon':False})
navy='#183858';teal='#007c76';red='#bb431e';blue='#2863ab';gold='#ae7217'
def savefig(s):
    plt.savefig('figures/'+s+'.png',bbox_inches='tight',pad_inches=.05,facecolor='white');plt.close()
def basemap(g,ax):
    m=g.s.reshape(g.z['shape']);im=ax.imshow(m,cmap='YlGnBu',vmin=3,vmax=15,interpolation='nearest')
    ax.imshow(np.ma.masked_where(g.usable.reshape(m.shape),np.ones(m.shape)),cmap=ListedColormap(['#363944']),interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])
    ax.plot([3,13],[m.shape[0]-4]*2,c='black',lw=2)
    ax.text(8,m.shape[0]-6,'1 km',ha='center',fontsize=8,color='black',bbox=dict(fc='white',ec='none',alpha=.8,pad=.2))
    return im
def draw(g,p,ax,col,w=2,style='-'):
    a,b=np.divmod(p,g.c)
    ax.plot(b,a,style,c=col,lw=w)
    ax.scatter(b[[0,-1]],a[[0,-1]],s=24,c=['white','black'],zorder=6,edgecolors='black')
def mapsplot():
    d=read('all').query('city=="FT" and W==25 and eps==.01')
    ps=np.load('results/pathsFT25.npz')
    f=d.pivot(index='od',columns='method',values='path').dropna()
    od=int(f.nunique(axis=1).idxmax());print('illustration',od)
    g=Grid('FT',25,full=False);fig,axes=plt.subplots(1,2,figsize=(8,3.5),gridspec_kw={'width_ratios':[1.6,1]})
    im=basemap(g,axes[0]);axes[0].set_title('a   Futian, Shenzhen')
    for m,col,w,style in [('short',red,2.6,'-'),('entry','#0d1114',1.6,'--')]:draw(g,ps[f.loc[od,m]],axes[0],col,w,style)
    k=Grid('HK',25,full=False);basemap(k,axes[1]);axes[1].set_title('b   Kowloon, Hong Kong')
    h=read('all').query('city=="HK" and W==25 and eps==.01 and method=="entry"').dropna(subset=['path']).iloc[0]
    draw(k,np.load('results/pathsHK25.npz')[h.path],axes[1],'black',1.7,'--')
    fig.subplots_adjust(wspace=.05)
    fig.colorbar(im,ax=axes,shrink=.72,aspect=16,label='Axis SD (m)',extend='max',pad=.02)
    savefig('map')
    fig,axes=plt.subplots(3,3,figsize=(10,8.2),layout='constrained')
    for a,m,l in zip(axes.ravel(),['short','constant_cost','pen.05','pen.1','pen.2','adapt','point','rice','entry'],['Shortest','Constant cost','Fixed 0.05','Fixed 0.10','Fixed 0.20','Adaptive','Pointwise','Moving Rice','Entry']):
        row=d[(d.od==od)&(d.method==m)].iloc[0]
        basemap(g,a); draw(g,ps[row.path],a,red,2)
        a.set_title(l+'   +%.1f%%'%abs(row.detour),fontsize=10)
    savefig('atlas')
def real():
    f=pd.read_csv('data/private.csv');f=f[f.area=='MK']
    fig,a=plt.subplots(2,1,figsize=(7.5,3.5),height_ratios=[1,1.2],sharex=True,layout='constrained')
    for ax,ch in zip(a,['GGAB','SPPB']):
        d=f[f.ch==ch];x=(d.t-d.t.min())/60
        ax.axhline(25,color=red,ls='--',lw=1)
        if ch=='GGAB':
            ax.plot(x,d.r,c=teal,lw=1.2);ax.set_ylim(0,37);ax.set_title('a   Receiver B  •  native solution')
            ax.scatter(x[d.r>25],d.r[d.r>25],s=8,c=red)
        else:
            ax.scatter(x,d.r,s=4,c=blue,alpha=.75);ax.set_yscale('log');ax.set_yticks([1,10,100,1000],labels=['1','10','100','1,000']);ax.set_title('b   Same recording  •  single-point reprocessing')
        ax.set_ylabel('Error (m)');ax.set_xlim(0,39)
    a[1].set_xlabel('Minutes from first reference epoch');savefig('real')
def risk():
    d=read('mc');r=read('rare');fig,axs=plt.subplots(1,2,figsize=(8,3.7),layout='constrained')
    for j,a in enumerate(axs):
        a.set_xscale('log');a.set_yscale('log');a.grid(True,alpha=.2)
        a.plot([1e-14,1],[1e-14,1],lw=1,c=navy,ls='--')
        a.set_xlim(1e-14,2);a.set_xlabel('Model upper bound')
        a.set_xticks(10.**np.arange(-12,1,4))
    a,b=axs;v=d[d.k>0]
    a.scatter(v.R,v.mc,s=6,c=teal,alpha=.4,label='k / 20,000')
    u=d[d.k==0];a.scatter(u.R,np.full(len(u),1-.05**(1/20000)),s=12,marker='v',c=red,label='Zero, 95% upper')
    a.set_ylim(1e-5,2);a.legend(loc='upper left',fontsize=9);a.set_ylabel('Event frequency');a.set_title('a   Direct simulation')
    b.scatter(r.R,r.estimate,s=13,c=blue);b.set_ylim(1e-60,2);b.set_yticks(10.**np.arange(-60,1,12));b.set_ylabel('Union estimate');b.set_title('b   Importance sampling')
    savefig('risk')
def detour():
    d=read('all').query("city=='FT' and eps==.01 and W==25");m=['short','pen.05','pen.1','pen.2','adapt','point','rice','entry']
    fig,a=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
    for j,k in enumerate(m):
        x=d[d.method==k].dropna(subset=['path']);p,q,r=np.quantile(np.maximum(x.detour,0),[.25,.50,.75])
        a[0].plot([p,r],[j,j],lw=3,color=blue);a[0].scatter(q,j,s=29,c=navy,clip_on=False,zorder=4)
        a[1].barh(j,x.mcmiss.mean()*100,color=teal,height=.6)
        a[1].text(x.mcmiss.mean()*100+1,j,str(sum(x.mcmiss))+'/'+str(len(x)),va='center',fontsize=9)
    a[0].set_yticks(range(8),labels=['Shortest','Fixed .05','Fixed .10','Fixed .20','Adaptive','Pointwise','Moving Rice','Entry'])
    a[1].set_yticks([]);a[1].set_xlim(0,105);a[0].set_xlim(left=0);a[0].set_xlabel('Detour (%)');a[1].set_xlabel('Share of returns above 1% (%)')
    for k in a:k.invert_yaxis();k.grid(axis='x',alpha=.2)
    a[0].set_title('a   Median and middle half');a[1].set_title('b   Direct simulation');savefig('detour')
if __name__=='__main__':mapsplot();real();risk();detour()
