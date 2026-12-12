"""Build the offline forecast explorer and check its inputs."""
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = date(2017, 6, 1)
DAYS = [(START + timedelta(days=i)).isoformat() for i in range(213)]
MODELS = ['Weather', 'Load', 'Bolt', 'Weekly']
GROUPS = ['all', 'hot', 'other'] + sorted({d[:7] for d in DAYS})


def read(name):
    with (ROOT / name).open(newline='') as stream:
        return list(csv.DictReader(stream))


def build():
    series = {model: {} for model in MODELS}
    observed = {}
    for row in read('forecasts.csv'):
        day = row['date']
        if day < DAYS[0]:
            continue
        model = row['model']
        points = series[model]
        if day in points or row['hot'] not in ('True', 'False'):
            raise ValueError(f'Invalid or duplicate record: {model} {day}')
        observation = [float(row['actual']), row['hot'] == 'True']
        if observed.setdefault(day, observation) != observation:
            raise ValueError(f'Inconsistent observations: {day}')
        points[day] = {k: float(row[k]) for k in ('mid', 'upper', 'adjusted')}

    scores = {}
    for model, points in series.items():
        if set(points) != set(DAYS):
            raise ValueError(f'Incomplete or unexpected dates for {model}')
        for group in GROUPS:
            dates = [d for d in DAYS if group in
                     ('all', d[:7], 'hot' if observed[d][1] else 'other')]
            for variant in ('upper', 'adjusted'):
                errors = [observed[d][0] - points[d][variant] for d in dates]
                n = len(errors)
                scores[model, group, variant] = dict(
                    n=n, coverage=sum(e <= 0 for e in errors) / n,
                    pinball=sum(max(.9 * e, -.1 * e) for e in errors) / n,
                    headroom=sum(points[d][variant] - points[d]['mid']
                                 for d in dates) / n)
    for row in read('metrics.csv'):
        key = row['model'], row['group'], row['variant']
        for field, value in scores.pop(key).items():
            if not math.isclose(value, float(row[field]), abs_tol=1e-8):
                raise ValueError(f'Metric mismatch: {key} {field}')
    if scores:
        raise ValueError(f'Missing metrics: {list(scores)}')
    data = json.dumps(dict(series=series, observed=observed, groups=GROUPS),
                      allow_nan=False, separators=(',', ':'))
    return (ROOT / 'dashboard.template.html').read_text().replace('/*DATA*/', data)


if __name__ == '__main__':
    (ROOT / 'index.html').write_text(build())
