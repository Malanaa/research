import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.integrate import solve_ivp
plt.rcParams.update({'font.family':'Liberation Serif','pdf.fonttype':42,'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'axes.edgecolor':'black','xtick.major.width':.6,'ytick.major.width':.6,'text.color':'black','hatch.linewidth':.45,'lines.solid_capstyle':'butt'})
ink='black'
def save(fig,n):
    fig.savefig('figure%d.png'%n,dpi=450,facecolor='white')
    fig.savefig('check%d.png'%n,dpi=125,facecolor='white')
    plt.close(fig)
def tissue(x,y,w,h,pattern):
    ax.add_patch(Rectangle((x,y),w,h,ec=ink,fc='white',hatch=pattern,lw=.65))
fig,ax=plt.subplots(figsize=(6.5,2.12))
fig.subplots_adjust(left=.003,right=.995,top=.996,bottom=.002); ax.axis('off');ax.set_xlim(0,650);ax.set_ylim(0,211)
for k,(cap,bb,hh,short) in enumerate([('Reference',0,0,'No displacement'),('Cartilage loss',25,-25,'Bone advances alone'),('Coupled growth',25,0,'Both boundaries advance')]):
    x=18+k*220
    ax.text(x-12,196,chr(65+k),fontsize=11,fontweight='bold',va='center')
    ax.text(x+85,196,cap,ha='center',va='center',fontsize=10.6,fontweight='bold')
    w=164
    tissue(x,58,w,31+bb,'///')
    tissue(x,89+bb,w,13,'xxxxx')
    tissue(x,102+bb,w,44+hh,'')
    ax.plot([x,x+w],[146+bb+hh]*2,c=ink,lw=2.0)
    ax.text(x+w/2,42,short,ha='center',va='center',fontsize=9.5)
    if k==0:
        for yy,st in zip([89,102,146],'BMS'):ax.text(x+w+6,yy,st,fontsize=9,va='center',fontstyle='italic',color=ink)
ax.plot([201,645],[146,146],lw=1,c=ink,linestyle=(0,(1,2)))
ax.annotate('',xy=(635,172),xytext=(635,145),arrowprops=dict(arrowstyle='<->',color=ink,lw=.9))
for x,pat,txt in [(25,'///','Bone'),(133,'xxxxx','Calcified cartilage'),(309,'','Unmineralized cartilage'),(515,None,'Joint surface')]:
    if pat is None:
        ax.plot([x,x+19],[12,12],c=ink,lw=2.)
    else:
        tissue(x,6,19,12,pat)
    ax.text(x+25,12,txt,va='center',fontsize=9.5)
save(fig,1)
# Kinetic example with loss and retained matrix measured in equivalent axial depth.
def sol(t,r):
    t=np.asarray(t)
    a=np.minimum(t,1)
    h=a*np.exp(-t);c=(a*t-a*a/2)*np.exp(-t);Q=1-np.exp(-a)
    b=r*(Q-h-c)
    return np.vstack((h,c,b,h+c+b))
def integrate(r):
    x=np.zeros(3)
    for start,end,q in [(0,1,True),(1,8,False)]:
        def fun(t,y):
            h,c,b=y;return [(np.exp(-t) if q else 0.)-h,h-c,r*c]
        t=np.linspace(start,end,501)
        ans=solve_ivp(fun,(start,end),x,t_eval=t,rtol=1e-11,atol=1e-13)
        assert ans.success
        x=ans.y[:,-1]
        yield np.max(np.abs(ans.y-sol(t,r)[:3]))
rg=[0,.5,1]
print('Maximum discrepancy',max(e for r in rg for e in integrate(r)))
for z in (1.,8.):print(z,sol(z,1).ravel())
t=np.linspace(0,8,801)
fig,axs=plt.subplots(1,2,figsize=(6.54,2.42))
fig.subplots_adjust(left=.088,right=.989,top=.826,bottom=.25,wspace=.235)
for j,ax in enumerate(axs):
    ax.set_xlim((0,8));ax.set_ylim((-.01,.71));ax.set_xticks([0,2,4,6,8]);ax.set_yticks([0,.2,.4,.6])
    ax.tick_params(labelsize=9,length=3)
    ax.axvspan(0,1,fc='white',hatch='///',lw=0,ec=ink)
    ax.text(-.13,1.12,chr(65+j),transform=ax.transAxes,fontweight='bold',fontsize=10.8)
    ax.text(.49,1.12,['Excess cartilage depth','Joint surface displacement'][j],transform=ax.transAxes,ha='center',fontsize=10.5,fontweight='bold')
    if j==0:
        ax.set_ylabel('Scaled distance',fontsize=9.5)
        h,c,b,s=sol(t,1);ax.plot(t,h+c,c=ink,lw=1.4)
        ax.text(2.3,.5,'All three models',fontsize=9.5,color=ink)
    else:
        for r,col,style in [(1,ink,'-'),(.5,ink,'--'),(0,ink,':')]:
            ax.plot(t,sol(t,r)[3],c=col,lw=1.5,ls=style)
        for r,ty,col in [(1,.667,ink),(.5,.36,ink),(0,.061,ink)]:
            ax.text(5.9,ty,'r = '+str(r),color=col,fontsize=9.25,fontweight='bold')
fig.text(.54,.046,'Scaled time',fontsize=10,ha='center')
save(fig,2)
