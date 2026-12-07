"""Render print figures from the saved forecasts and observations."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from forecast import read, pd, np
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#9ba8b4','axes.linewidth':.6,'pdf.fonttype':42})
navy, teal, red = '#243e5b','#007c78','#b74621'
m = pd.read_csv('metrics.csv')
fig, axes = plt.subplots(1,2,figsize=(3.5,1.85),layout='constrained')
for ax,key,title in zip(axes,['pinball','headroom'],['Upper loss','Mean headroom']):
    for variant,c,offset,name in [('upper',navy,-.17,'Raw'),('adjusted',teal,.17,'Corrected')]:
        rows = m[(m.group=='all')&(m.variant==variant)].set_index('model').loc[['Weekly','Bolt','Load','Weather']]
        ax.barh(np.arange(4)+offset,rows[key],height=.31,color=c,label=name)
    ax.set_yticks(range(4),rows.index if ax==axes[0] else ['']*4)
    ax.invert_yaxis()
    ax.set_title(title,fontsize=9)
    ax.tick_params(length=0,pad=3)
    ax.set_xticks([0,500,1000] if key=='pinball' else [0,2000,4000])
axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.12),ncol=2,frameon=False)
fig.savefig('comparison.pdf')
total = read().iloc[:,-3:].sum(axis=1)/1000
p = pd.read_csv('forecasts.csv',parse_dates=['date'])
for month,days,method,file in [(5,[26,27],'Weekly','pilot'),(6,[27,28],'Weather','miss')]:
    fig, axes = plt.subplots(2,1,figsize=(3.5,2.75),sharex=True,sharey=True,layout='constrained')
    for ax,d in zip(axes,days):
        day = pd.Timestamp(2017,month,d)
        h = np.arange(144)/6
        for dt,c,label in [(day-pd.Timedelta(days=7),navy,'Prior week'),(day,teal,'Observed')]:
            s = total.loc[str(dt.date())]
            ax.plot(h,s,color=c,lw=1.1,label=label)
        limit = p[(p.date==day)&(p.model==method)].upper.iloc[0]/1000
        ax.axhline(limit,color=red,ls='--',lw=1,label=method+' upper')
        ax.scatter(s.argmax()/6,s.max(),color=teal,s=11,zorder=4)
        ax.set_title(day.strftime('%B %d'),loc='left',fontsize=8,pad=2)
        ax.set_xticks(range(0,25,4))
        ax.set_xlim(0,24)
        ax.set_ylim(32,114)
        ax.set_yticks([40,70,100])
    fig.supylabel('Combined load (thousands)',fontsize=8)
    axes[-1].set_xlabel('Hour on the source clock')
    axes[0].legend(loc='lower center',bbox_to_anchor=(.46,1.21),ncol=3,
                   columnspacing=.85,handlelength=1.45,fontsize=7,frameon=False)
    fig.savefig(file+'.pdf')
