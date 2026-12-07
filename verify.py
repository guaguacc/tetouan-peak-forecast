"""Independent arithmetic and replay checks. Run after forecast.py."""
from forecast import read, features, run, weekly, score, pd, np

x = read()
assert x.shape == (52416, 8) and x.notna().all().all()
y, f, hot = features(x)
base = weekly(y)
for m, counts in [('2017-04',(20,2)),('2017-05',(27,5))]:
    assert tuple(base.loc[m].lt(y.loc[m],axis=0).sum()) == counts
p = pd.read_csv('forecasts.csv',index_col='date',parse_dates=True)
assert p.groupby('model').size().eq(274).all()
assert not p.fallback.any()
assert p.loc[p.index>='2017-06-01','adjusted'].notna().all()
for date in ['2017-06-15','2017-06-28','2017-12-30']:
    day = pd.Timestamp(date)
    past = x[x.index<day]
    assert past.index[-1] == day-pd.Timedelta(minutes=10)
    peaks = [max(sum(row[-3:]) for row in past.iloc[-144*i:][:144].values)
             for i in range(1,8)]
    np.testing.assert_allclose(f.loc[day,['yesterday','week','avg','high','temp']],
                   [peaks[0],peaks[-1],np.mean(peaks),max(peaks),max(past.Temperature.tail(144))])
    for _,g in p.groupby('model'):
        residuals = (g.actual-g.upper).loc[g.index<day].tail(42)
        expected = max(g.loc[day,'mid'],g.loc[day,'upper']+sorted(residuals)[37])
        assert np.isclose(expected,g.loc[day,'adjusted'])
    print(date, past.index[-1], np.round(peaks,2))
cut = '2017-06-15'
changed = x.copy()
changed.loc[cut:] = 1e8
replayed,_ = run(changed)
cols = ['mid','upper','adjusted']
np.testing.assert_allclose(p.loc[cut,cols].to_numpy(),replayed.loc[cut,cols].to_numpy(),
                           rtol=1e-6)
missing = x.copy()
missing.loc['2017-06-14 23:50'] = np.nan
ym,fm,_ = features(missing)
assert fm.loc[cut,['yesterday','temp','avg']].isna().all()
mock = base.copy()
mock.loc[cut] = np.nan
assert score(ym,mock,weekly(ym)).loc[cut,'fallback']
print('Pilot, origin arithmetic, quantile correction, future replacement and fallback passed.')
