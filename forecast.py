"""Day-ahead peak forecasts, in the source clock and load scale."""
import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

START = '2017-04-01'
TEST = '2017-06-01'
WEATHER = ['temp', 'humidity', 'trend']


def read():
    x = pd.read_csv('tet.zip', index_col=0, parse_dates=True).sort_index()
    if x.index.has_duplicates or not x.index.equals(x.index.floor('10min')):
        raise ValueError('Duplicate or off-grid observation')
    grid = pd.date_range(x.index.min().normalize(), x.index.max().normalize()
                         + pd.Timedelta('23h50min'), freq='10min')
    return x.reindex(grid)


def features(x):
    zones = x.iloc[:, -3:]
    total = zones.sum(axis=1, min_count=3)
    def daily(s, method):
        g = s.resample('D')
        return g.agg(method).where(g.count() == 144)
    y = daily(total, 'max')
    t = daily(x.Temperature, 'max')
    h = daily(x.Humidity, 'mean')
    lag = y.shift()
    f = pd.DataFrame(dict(dow=y.index.dayofweek, month=y.index.month,
                          yesterday=lag, week=y.shift(7), avg=lag.rolling(7).mean(),
                          spread=lag.rolling(7).std(), high=lag.rolling(7).max(),
                          temp=t.shift(), humidity=h.shift(), trend=t.shift()-t.shift(3)))
    hot = t > t.shift().rolling(60).quantile(.9, interpolation='lower')
    return y, f, hot


def weekly(y):
    w = y.shift(7)
    r = (y/w-1).loc['2017-02':'2017-03'].dropna()
    margin = np.sort(r)[int(np.ceil(.9*len(r)))-1]
    return pd.DataFrame({'mid': w, 'upper': w*(1+margin)}).loc[START:]


def boost(y, f, depth):
    """Model changes relative to yesterday. Refit at each month boundary."""
    out = []
    for date, block in f.loc[START:].groupby(pd.Grouper(freq='MS')):
        train = (f.index < date) & f.notna().all(axis=1) & y.notna()
        valid = block.dropna()
        pred = pd.DataFrame(index=block.index, columns=['mid','upper'], dtype=float)
        for q, name in [(.5,'mid'), (.9,'upper')]:
            reg = GradientBoostingRegressor(loss='quantile', alpha=q, max_depth=depth,
                    min_samples_leaf=6, learning_rate=.05, n_estimators=60, random_state=507)
            reg.fit(f[train], (y/f.yesterday-1)[train])
            if len(valid):
                pred.loc[valid.index,name] = valid.yesterday*(1+reg.predict(valid))
        out.append(pred)
    return pd.concat(out)


def bolt(y):
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2)
    model = BaseChronosPipeline.from_pretrained(
        os.getenv('BOLT','amazon/chronos-bolt-small'), device_map='cpu',
        torch_dtype=torch.float32)
    dates = y.loc[START:].index
    histories = [torch.tensor(y[y.index < d].values, dtype=torch.float32) for d in dates]
    tic = time.perf_counter()
    q, _ = model.predict_quantiles(histories, prediction_length=1, quantile_levels=[.5,.9])
    print('CPU inference seconds', time.perf_counter()-tic)
    p = pd.DataFrame(q[:,0,:].numpy(), index=dates, columns=['mid','upper'])
    return p.where(y.shift().reindex(dates).notna(), axis=0)


def loss(error):
    return np.maximum(.9*error, -.1*error)


def score(y, p, base):
    p = p.copy()
    p['fallback'] = p.isna().any(axis=1) & base.notna().all(axis=1)
    p.loc[p.fallback, ['mid','upper']] = base.loc[p.fallback]
    p['upper'] = np.maximum(p.mid, p.upper)
    errors = y.reindex(p.index)-p.upper
    adj = errors.shift().rolling(42).quantile(.9, interpolation='higher')
    p['adjusted'] = np.maximum(p.mid, p.upper+adj)
    return p


def run(x, cached=None):
    y, f, hot = features(x)
    base = weekly(y)
    grid, trials = {}, []
    for depth in [1,2]:
        for name, data in [('Load',f.drop(columns=WEATHER)),('Weather',f)]:
            p = boost(y.loc[:'2017-05'], data.loc[:'2017-05'], depth)
            grid[depth,name] = loss(y.reindex(p.index)-p.upper).mean()
            trials.append([depth, name, grid[depth,name]])
    depth = min([1,2], key=lambda d: grid[d,'Load']+grid[d,'Weather'])
    models = {'Weekly':base, 'Load':boost(y,f.drop(columns=WEATHER),depth),
              'Weather':boost(y,f,depth), 'Bolt':bolt(y) if cached is None else cached}
    frames = []
    for name, p in models.items():
        s = score(y,p,base)
        s['model'],s['actual'],s['hot'],s['reference'] = name,y,hot,f.week
        frames.append(s)
    return pd.concat(frames).rename_axis('date'), pd.DataFrame(trials,columns=['depth','model','loss'])


if __name__ == '__main__':
    data = read()
    predictions, search = run(data)
    print(search)
    predictions.to_csv('forecasts.csv')
    search.to_csv('development.csv',index=False)
    features(data)[1].to_csv('features.csv',index_label='date')
