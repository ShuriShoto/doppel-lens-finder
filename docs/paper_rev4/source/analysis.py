import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
R='/mnt/user-data/uploads/gravitational_lensing_cnn/reports/'
t=pd.read_csv(R+'theta_predictions.csv'); m=pd.read_csv(R+'mass_predictions.csv')
q=1-t.ellipticity; f=t.residual/t.theta_e
print('n',len(t),'q range',q.min(),q.max(),'frac disp',f.std(),'rmse',np.sqrt((t.residual**2).mean()))
out={}
for p,name in[(0.5,'area'),(1.0,'major')]:
    x=(q**p).mean()/q**p-1
    A=np.c_[np.ones(len(x)),x]; coef,res,_,_=np.linalg.lstsq(A,f,rcond=None)
    # bootstrap
    rng=np.random.default_rng(0); bs=[]
    for _ in range(2000):
        i=rng.integers(0,len(x),len(x)); bs.append(np.linalg.lstsq(A[i],f.values[i],rcond=None)[0][1])
    r=np.corrcoef(x,f)[0,1]
    print(name,'mean q^p',(q**p).mean(),'a',coef[0],'lambda',coef[1],'+-',np.std(bs),'r',r,'zero e',1-((q**p).mean())**(1/p))
    out[name]=dict(lam=float(coef[1]),lam_sd=float(np.std(bs)),a=float(coef[0]),r=float(r))
# with theta control
x=(q**0.5).mean()/q**0.5-1; A=np.c_[np.ones(len(x)),x,(t.theta_e-t.theta_e.mean())/t.theta_e.mean()]
c=np.linalg.lstsq(A,f,rcond=None)[0]; print('with theta control',c)
# binned
bins=np.linspace(0.05,0.6,7); t['b']=np.digitize(t.ellipticity,bins)
g=t.groupby('b').apply(lambda d: pd.Series(dict(e=d.ellipticity.mean(),fb=(d.residual/d.theta_e).mean(),se=(d.residual/d.theta_e).std()/np.sqrt(len(d)),n=len(d),ab=d.residual.mean())))
print(g)
# retention
s=t.sort_values('theta_sigma'); ret={}
for fr in(0.25,0.5,0.8,1.0):
    d=s.iloc[:int(round(fr*len(s)))]; ret[fr]=float(np.sqrt((d.residual**2).mean())); print('retain',fr,ret[fr],len(d))
print('spearman sigma vs |res|',stats.spearmanr(t.theta_sigma,abs(t.residual)))
z=t.residual/t.theta_sigma; print('zstd',z.std(),[(abs(z)<k).mean() for k in(1,2,3)])
fm=m.frac_mass_err; print('mass rms',np.sqrt((fm**2).mean()),'mean',fm.mean(),'skew',stats.skew(fm),'ratio',np.sqrt((fm**2).mean())/f.std())
json.dump(dict(fit=out,ret=ret),open('src/analysis.json','w'))
# FIG A: bias vs e with shrinkage model
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,3,figsize=(10.5,3.1))
ee=np.linspace(0.05,0.6,100); mq=(q**0.5).mean()
ax[0].errorbar(g.e,100*g.fb,100*g.se,fmt='o',color='#1f5fa8',ms=4,capsize=2,label='measured (binned mean)')
ax[0].plot(ee,100*(mq/np.sqrt(1-ee)-1),'--',color='0.5',label=r'$q$-blind limit ($\lambda=1$)')
lam=out['area']['lam']; ax[0].plot(ee,100*(out['area']['a']+lam*(mq/np.sqrt(1-ee)-1)),color='#d1622b',label=rf'fit, $\lambda={lam:.2f}$')
ax[0].axhline(0,color='k',lw=.5,ls=':'); ax[0].set_xlabel('lens ellipticity $e=1-q$'); ax[0].set_ylabel(r'fractional $\theta_{\rm E}$ bias (%)'); ax[0].legend(frameon=False,fontsize=7.5); ax[0].set_title('(a) Ellipticity bias and shrinkage model',fontsize=9,loc='left')
fr=np.linspace(0.1,1,46); rr=[np.sqrt((s.iloc[:int(round(x*len(s)))].residual**2).mean()) for x in fr]
ax[1].plot(100*fr,rr,color='#1f5fa8'); ax[1].set_xlabel('fraction retained, most confident first (%)'); ax[1].set_ylabel(r'$\theta_{\rm E}$ RMSE of retained (arcsec)'); ax[1].set_title('(b) Retention curve',fontsize=9,loc='left'); ax[1].set_ylim(0,None)
osm,osr=stats.probplot(fm,dist='norm',fit=False); sd=np.percentile(fm,[16,84]); sc=(sd[1]-sd[0])/2
ax[2].plot(osm,(np.sort(fm)-np.median(fm))/sc,'.',ms=3,color='#1f5fa8'); ax[2].plot([-3.2,3.2],[-3.2,3.2],'--',color='0.5',lw=1); ax[2].set_xlabel('Gaussian quantile'); ax[2].set_ylabel('mass-residual quantile (robust $\\sigma$ units)'); ax[2].set_title('(c) Q–Q plot, fractional mass error',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig('paper/figs/figA.pdf')
# FIG 8 regenerated calibration
fig,ax=plt.subplots(1,2,figsize=(8.2,3.2))
ax[0].hist(z,bins=40,range=(-4,4),density=True,color='#1f5fa8',label='observed'); xx=np.linspace(-4,4,200); ax[0].plot(xx,stats.norm.pdf(xx),'--',color='0.4',label='unit Gaussian'); ax[0].set_xlabel(r'standardised residual $z$'); ax[0].set_ylabel('density'); ax[0].legend(frameon=False,fontsize=8); ax[0].set_title(f'(a) std($z$) = {z.std():.3f}',fontsize=9,loc='left')
lv=np.linspace(0.02,0.997,80); cov=[(abs(z)<stats.norm.ppf(0.5+l/2)).mean() for l in lv]
ax[1].plot(lv,cov,color='#d1622b',label='observed coverage'); ax[1].plot([0,1],[0,1],'--',color='0.5',label='perfect calibration')
for k in(1,2):
    l=2*stats.norm.cdf(k)-1; c=(abs(z)<k).mean(); ax[1].plot(l,c,'o',color='#d1622b'); ax[1].annotate(f'{k}$\\sigma$: {100*c:.1f}%',(l,c),xytext=(-52,4),textcoords='offset points',fontsize=8)
ax[1].set_xlabel('nominal confidence level'); ax[1].set_ylabel('observed fraction inside interval'); ax[1].legend(frameon=False,fontsize=8,loc='lower right'); ax[1].set_title('(b) Coverage',fontsize=9,loc='left')
fig.tight_layout(); fig.savefig('paper/figs/fig8.pdf')
