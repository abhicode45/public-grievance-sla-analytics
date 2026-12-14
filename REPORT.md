# e-Governance Public Grievance & SLA Bottleneck Report

## 1. Objective
Identify department-level and intake-channel Service Level Agreement (SLA) bottlenecks, quantify the relationship between resolution latency and citizen satisfaction (CSAT), and evaluate automated TF-IDF routing for unstructured grievance descriptions.

## 2. ETL & SQLite Data Warehouse
- **Raw ingestion:** `12,085` ticket records with injected real-world data issues (inconsistent casing/whitespace, missing CSAT scores, missing resolution times, and `85` duplicate ticket IDs).
- **Cleaning:** Standardized categorical fields, removed duplicates and invalid rows, imputed missing CSAT scores using department medians, and loaded `11,940` clean records into `data/grievances.db`.
- **SQL Analytics (`sql/analytics_queries.sql`):** Executed CTEs and window functions (`RANK() OVER`, `LAG() OVER`) to rank department bottlenecks, track month-over-month intake deltas, and isolate high-risk District × Department hotspots.

## 3. Statistical Hypothesis Testing
1. **CSC Centre vs. Web Portal Latency:** Mann-Whitney U test confirms CSC Centre tickets take significantly longer (`88.1 hrs` median vs. `63.2 hrs` median, $U = 8,005,773.0$, $p = 1.71 \times 10^{-63}$).
2. **Channel Independence:** Chi-square test confirms SLA breach rates depend strongly on intake channel ($\chi^2 = 553.52$, $df = 3$, $p = 1.20 \times 10^{-119}$).
3. **Latency vs. Citizen Satisfaction:** Spearman rank correlation confirms slower resolution significantly degrades CSAT ($\rho = -0.5219$, $p < 0.001$).

## 4. Recommendations for MIS Operations
- Prioritize workflow digitization and tehsil/RTO queue triage in **Transport & Road Infrastructure** (45.38% SLA compliance) and **Land Records & Revenue** (top SLA-breach keyword drivers: `pending`, `office`, `land`, `revenue`, `tehsil`, `demarcation`).
- Deploy automated TF-IDF pre-routing at CSC Centres to cut manual triage lag and close the 24.9-hour median gap vs. Web Portal submissions.
