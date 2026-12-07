"""Evaluate identical dates, with paired moving-block uncertainty."""
from forecast import read, features, loss, TEST, np, pd


def summary(g):
    e = g.actual-g.bound
    ok = e.dropna()
    return dict(n=len(ok), fallback=int(g.fallback.sum()), unscored=int(e.isna().sum()),
                pinball=loss(e).mean(), mae=(g.mid-g.actual).abs().mean(),
                coverage=(ok<=0).mean(), headroom=(g.bound-g.mid).mean(),
                excess=(-e).clip(lower=0).mean(), shortfall=e.clip(lower=0).mean(),
                max_miss=e.max(), relative_loss_pct=100*(loss(e)/g.reference).mean(),
                margin_pct=100*((g.bound-g.mid)/g.reference).mean())


def intervals(g):
    diff = g.pivot(columns='model',values='cost')
    delta = (diff.Weather-diff.Load).to_numpy()
    hot = g[g.model=='Load'].sort_index().hot.to_numpy()
    n = len(delta)
    starts = np.random.default_rng(507).integers(0,n-6,(10000,(n+6)//7))
    ids = (starts[:,:,None]+np.arange(7)).reshape(10000,-1)[:,:n]
    for group, mask in [('all',np.ones(n,bool)), ('hot',hot), ('other',~hot)]:
        samples = np.where(mask,delta,0)[ids].sum(1)/np.maximum(mask[ids].sum(1),1)
        yield [group,mask.sum(),delta[mask].mean(),
               *np.quantile(samples[mask[ids].any(1)],[.025,.975])]


def analyze():
    df = pd.read_csv('forecasts.csv',index_col='date',parse_dates=True)
    df = df[df.index>=TEST]
    rows, ci = [], []
    for kind in ['upper','adjusted']:
        df['bound'] = df[kind]
        df['cost'] = loss(df.actual-df.bound)
        ci.extend([[kind]+row for row in intervals(df)])
        for name,g in df.groupby('model'):
            groups = [('all',g),('hot',g[g.hot]),('other',g[~g.hot])]
            groups.extend(g.groupby(g.index.strftime('%Y-%m')))
            for label, part in groups:
                rows.append(dict(model=name,variant=kind,group=label,**summary(part)))
    metrics = pd.DataFrame(rows)
    metrics.to_csv('metrics.csv',index=False)
    bounds = pd.DataFrame(ci,columns=['variant','group','n','delta','lo','hi'])
    bounds.to_csv('paired.csv',index=False)
    print(metrics[metrics.group.isin(['all','hot'])].round(3).to_string(index=False))
    print(bounds)
    w = df[df.model=='Weather']
    day = (w.actual-w.upper).idxmax()
    x = read()
    y,f,_ = features(x)
    print(w.loc[day], f.loc[day])
    zones = x.iloc[:,-3:]
    total = zones.sum(axis=1)
    records = []
    for date in [pd.Timestamp('2017-05-26'),pd.Timestamp('2017-05-27'),
                 day-pd.Timedelta(days=1),day]:
        s = total.loc[str(date.date())]
        peak = s.idxmax()
        ref = peak-pd.Timedelta(days=7)
        previous = total.loc[str(ref.date())]
        records.append(dict(date=date,peak=peak,actual=s.max(),week=previous.max(),
             growth=100*(s.max()/previous.max()-1),temp=x.Temperature.loc[str(date.date())].max(),
             higher_hours=int((s.resample('h').mean().values>previous.resample('h').mean().values).sum()),
             **dict(zip(['zone1','zone2','zone3'],zones.loc[peak]-zones.loc[ref]))))
    cases = pd.DataFrame(records)
    print(cases.to_string(index=False))
    cases.to_csv('cases.csv',index=False)
    print(df.loc[day].to_string())


if __name__ == '__main__':
    analyze()
