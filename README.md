# Does recent weather improve day-ahead peak load forecasts in Tetouan?

**Yuhao Cao** · DATASCI 507 · Fall 2026

[Read the three-page IEEE report](report.pdf) · [Daily predictions](forecasts.csv) · [Monthly and subgroup results](metrics.csv) · [Paired uncertainty estimates](paired.csv) · [Dashboard](#explore-the-forecasts-offline-optional)

## Model comparison

On 213 days from June 1 to December 30, 2017, lagged weather reduced mean headroom by **5.8%** and covered **one additional daily peak**. The raw loss difference (Weather minus Load) was −10.42, with a seven-day block bootstrap interval of [−26.79, 6.10]. The gain is uncertain. On June 28, a narrow forecast missed a rebound across all three zones.

<p align="center">
  <a href="comparison.pdf"><img src="docs/images/comparison.png" width="420" alt="Raw and corrected loss and mean headroom for Weekly, Bolt, Load and Weather"></a>
</p>

| Raw model | 0.90 loss ↓ | Coverage | Mean headroom | Largest shortfall |
|---|---:|---:|---:|---:|
| Weekly + 2.886% | 1039.9 | 80.8% | 2954 | 13545 |
| Chronos-Bolt-Small | 521.2 | 87.3% | 3119 | 6398 |
| Load | 534.1 | 91.1% | 3485 | 4905 |
| Weather | 523.6 | 91.5% | 3281 | 5092 |

## The June 28 miss

The Weather upper forecast covered June 27 but fell short by **5,092** the next evening. The teal line shows observed load, and the dashed line marks the raw upper forecast.

<p align="center">
  <a href="miss.pdf"><img src="docs/images/miss.png" width="400" alt="June 27 and 28 load curves compared with the prior week and the Weather upper forecast"></a>
</p>

## Explore the forecasts offline (optional)

**[Download the interactive dashboard](https://github.com/guaguacc/tetouan-peak-forecast/raw/refs/heads/feature/forecast-explorer/index.html)** · Open the saved HTML file in your browser. No installation required.

<p align="center">
  <a href="docs/images/dashboard.png"><img src="docs/images/dashboard.png" width="380" alt="Forecast dashboard showing the Weather model’s raw upper forecast and 18 missed peaks across 213 days"></a>
</p>

The dashboard includes the test predictions and runs without a server or network connection. Switch between raw and corrected forecasts, then select a month or temperature group. The chart starts at the largest signed error. Hover, tap or use the arrow keys to inspect a date. The introductory finding always describes the full raw test period.

After updating the CSV files, run `python3 dashboard.py` from the repository root. This standard-library script checks the test calendar and shared observations, then recomputes counts, coverage, pinball loss and headroom for all 80 rows in metrics.csv before rebuilding the page. The study narrative is fixed to the submitted results.

## Reproduce the study

Run from the repository root with Python 3.11. CPU inference is sufficient. The first full run downloads the public [Amazon checkpoint](https://huggingface.co/amazon/chronos-bolt-small) from Hugging Face (about 183 MiB). No GPU or private data are required.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python forecast.py
python evaluate.py
python figures.py
python verify.py
```

To reproduce the tables and figures offline from saved predictions, run only evaluate.py and figures.py. For a fully offline replay with installed packages, set BOLT to a directory containing the checkpoint config.json and model.safetensors. The tested weights have SHA-256 06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd. CPU inference timing is printed separately from loading. Small numerical differences across platforms are possible.

The PDF is included. To rebuild it after regenerating figures, run `tectonic report.tex` with Times New Roman available. The paper uses IEEEtran conference mode. Numerical narrative and tables are fixed to the submitted run.

## Audit trail

- **forecast.py** checks the ten-minute grid, sums the zones before taking maxima, constructs lagged predictors (features.csv), selects a common depth on April–May (development.csv) and refits monthly. Each row in forecasts.csv contains a central forecast, raw upper, corrected upper, realized peak, weekly reference, fallback indicator and retrospective heat label. The first 42 correction values per model are intentionally empty.
- **evaluate.py** scores the same 213 dates per model. Excess and shortfall include zero days. Relative scores use the prior week's peak as denominator. Paired intervals use 10,000 moving-block draws with seed 507. Warm days exceed rank 54 of 60 prior maxima. The observed label never enters the models.
- **figures.py** produces [May pilot](pilot.pdf), [model comparison](comparison.pdf) and [June miss](miss.pdf). In cases.csv the three zone columns compare the peak timestamp with the same clock time seven days earlier. The paper also compares June 28 with June 27 at 20:40.
- **verify.py** checks the pilot counts, three forecast origins, 42-day corrections, missing readings and fallback. It replaces all readings beginning June 15 with extreme values and reruns all four models to test for future leakage.

## Data and attribution

A. Salam and A. El Hibaoui (2018), [Power Consumption of Tetouan City](https://doi.org/10.24432/C5B034), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original archive is included as tet.zip. Daily summaries, forecasts and figures are derived here. Source load units are unspecified. The final observation is December 30 at 23:50. Headroom is a forecast spread, not a physical reserve requirement.

Generative AI assisted with Python implementation, debugging and English report drafting. The repository includes executable checks and the underlying outputs for review.
