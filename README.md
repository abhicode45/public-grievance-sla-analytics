# Public Grievance & e-Governance SLA Analytics

End-to-end Data Analytics & Management Information System (MIS) project analyzing **11,940** cleaned public grievance tickets across **8 government departments**, **15 districts**, and **4 intake channels**.

> **Note:** Built with a reproducible synthetic civic grievance dataset (`src/generate_dataset.py`) modeled on real-world e-Governance SLA tracking, SQLite MIS querying, non-parametric statistical testing, and TF-IDF complaint routing.

## Project Structure

```text
public-grievance-sla-analytics/
├── dashboard/
│   └── index.html              # Interactive MIS dashboard
├── data/
│   ├── grievances_raw.csv      # Raw dirty dataset (12,085 rows)
│   ├── grievances_clean.csv    # Cleaned dataset (11,940 rows)
│   ├── grievances.db           # SQLite database
│   └── sql_*.csv               # SQL query outputs
├── figures/                    # High-DPI analytical charts
├── notebooks/
│   └── grievance_sla_analysis.ipynb
├── sql/
│   └── analytics_queries.sql   # CTEs, RANK(), LAG() window functions
├── src/
│   ├── generate_dataset.py
│   └── run_pipeline.py
├── analysis_summary.json
├── REPORT.md
├── README.md
└── requirements.txt
```

## Key Findings (Verified)

| Metric | Value |
| --- | --- |
| Raw / Clean Records | 12,085 raw → **11,940** clean (85 duplicates removed) |
| Overall SLA Compliance | **63.48%** (36.52% breach rate) |
| Median Resolution Time | **71.0 hours** |
| Average Citizen CSAT | **3.48 / 5.0** |
| Highest-SLA Department | **Digital Portal & E-District** (**82.48%** compliance, 51.4h avg) |
| Top Bottleneck Department | **Transport & Road Infrastructure** (**45.38%** compliance, 143.3h avg) |
| CSC vs. Web Portal Resolution | **88.1h** vs. **63.2h** median (Mann-Whitney $U = 8,005,773$, $p = 1.71 \times 10^{-63}$) |
| Resolution Time vs. CSAT | Spearman $\rho = -0.5219$ ($p < 0.001$) |
| TF-IDF Department Auto-Routing | **100.0%** test accuracy on 2,388 held-out tickets (206-term vocabulary) |

## How to Run

```bash
pip install -r requirements.txt
python src/run_pipeline.py
```

Open `dashboard/index.html` in any browser to explore the interactive MIS dashboard.
