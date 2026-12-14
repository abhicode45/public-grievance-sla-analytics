"""End-to-end ETL, SQLite analytics, statistical testing, TF-IDF routing & MIS dashboard."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from generate_dataset import generate_raw_grievances

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
SQL_PATH = ROOT / "sql" / "analytics_queries.sql"
DASH_DIR = ROOT / "dashboard"


def clean_grievances(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize text fields, remove duplicates, impute missing CSAT, and compute SLA flags."""
    df = raw_df.copy()
    df["submitted_at"] = pd.to_datetime(df["submitted_at"], errors="coerce")
    df = df.dropna(subset=["ticket_id", "submitted_at", "resolution_hours"])
    df = df.drop_duplicates(subset=["ticket_id"], keep="first").copy()

    for col in ("department", "district", "intake_channel", "priority"):
        df[col] = df[col].astype(str).str.strip().str.title()
    df["intake_channel"] = df["intake_channel"].replace({"Csc Centre": "CSC Centre"})

    dept_medians = df.groupby("department")["satisfaction_score"].transform("median")
    df["satisfaction_score"] = df["satisfaction_score"].fillna(dept_medians).round(1)

    df["sla_breached"] = (df["resolution_hours"] > df["sla_target_hours"]).astype(int)
    df["month"] = df["submitted_at"].dt.to_period("M").astype(str)
    df = df.sort_values("submitted_at").reset_index(drop=True)
    return df


def run_sqlite_analytics(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Load cleaned data into SQLite and execute analytical SQL queries."""
    db_path = DATA_DIR / "grievances.db"
    if db_path.exists():
        db_path.unlink()

    sql_text = SQL_PATH.read_text(encoding="utf-8")
    statements = [s.strip() for s in sql_text.split(";") if s.strip() and not s.strip().startswith("--") or "SELECT" in s.upper()]
    # Filter only executable SQL blocks
    queries = []
    for block in sql_text.split(";"):
        cleaned = "\n".join(
            line for line in block.splitlines() if not line.strip().startswith("--")
        ).strip()
        if cleaned:
            queries.append(cleaned)

    names = [
        "sql_department_sla",
        "sql_monthly_trend",
        "sql_channel_performance",
        "sql_high_risk_hotspots",
    ]

    results: dict[str, pd.DataFrame] = {}
    with sqlite3.connect(db_path) as conn:
        df_db = df.copy()
        df_db["submitted_at"] = df_db["submitted_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df_db.to_sql("grievances_clean", conn, index=False, if_exists="replace")

        for name, query in zip(names, queries):
            res = pd.read_sql_query(query, conn)
            res.to_csv(DATA_DIR / f"{name}.csv", index=False)
            results[name] = res

    return results


def run_statistical_tests(df: pd.DataFrame) -> dict[str, float]:
    """Run non-parametric & contingency hypothesis tests on resolution times and SLA breaches."""
    csc = df.loc[df["intake_channel"] == "CSC Centre", "resolution_hours"]
    web = df.loc[df["intake_channel"] == "Web Portal", "resolution_hours"]
    u_stat, mw_p = stats.mannwhitneyu(csc, web, alternative="greater")

    contingency = pd.crosstab(df["intake_channel"], df["sla_breached"])
    chi2, chi_p, dof, _ = stats.chi2_contingency(contingency)

    r_csat, csat_p = stats.spearmanr(df["resolution_hours"], df["satisfaction_score"])

    return {
        "mannwhitney_u": round(float(u_stat), 1),
        "mannwhitney_p": float(mw_p),
        "csc_median_hours": round(float(csc.median()), 1),
        "web_median_hours": round(float(web.median()), 1),
        "chi2_channel_sla": round(float(chi2), 2),
        "chi2_p": float(chi_p),
        "chi2_dof": int(dof),
        "spearman_res_vs_csat": round(float(r_csat), 4),
        "spearman_p": float(csat_p),
    }


def run_tfidf_department_router(df: pd.DataFrame, seed: int = 42) -> dict[str, object]:
    """Train & evaluate a pure-NumPy TF-IDF centroid classifier for grievance auto-routing."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    split = int(0.8 * len(df))
    train_idx, test_idx = idx[:split], idx[split:]

    def tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z]{3,}", text.lower())

    train_tokens = [tokenize(t) for t in df["complaint_text"].iloc[train_idx]]
    test_tokens = [tokenize(t) for t in df["complaint_text"].iloc[test_idx]]

    vocab: dict[str, int] = {}
    doc_freq: dict[str, int] = {}
    for toks in train_tokens:
        for tok in set(toks):
            doc_freq[tok] = doc_freq.get(tok, 0) + 1
    for tok, freq in sorted(doc_freq.items()):
        if freq >= 5:
            vocab[tok] = len(vocab)

    n_docs = len(train_tokens)
    idf = np.zeros(len(vocab), dtype=np.float64)
    for tok, j in vocab.items():
        idf[j] = np.log((1.0 + n_docs) / (1.0 + doc_freq[tok])) + 1.0

    def vectorize(token_lists: list[list[str]]) -> np.ndarray:
        mat = np.zeros((len(token_lists), len(vocab)), dtype=np.float64)
        for i, toks in enumerate(token_lists):
            for tok in toks:
                j = vocab.get(tok)
                if j is not None:
                    mat[i, j] += 1.0
        mat *= idf
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    X_train = vectorize(train_tokens)
    X_test = vectorize(test_tokens)

    y_train = df["department"].iloc[train_idx].to_numpy()
    y_test = df["department"].iloc[test_idx].to_numpy()
    classes = np.unique(y_train)

    centroids = np.vstack([X_train[y_train == c].mean(axis=0) for c in classes])
    c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    c_norms[c_norms == 0] = 1.0
    centroids /= c_norms

    sims = X_test @ centroids.T
    preds = classes[np.argmax(sims, axis=1)]
    accuracy = float((preds == y_test).mean())

    # Top terms distinguishing breached vs non-breached tickets
    breach_mask = df["sla_breached"].iloc[train_idx].to_numpy() == 1
    diff = X_train[breach_mask].mean(axis=0) - X_train[~breach_mask].mean(axis=0)
    inv_vocab = {j: tok for tok, j in vocab.items()}
    top_idx = np.argsort(diff)[-10:][::-1]
    top_breach_terms = [
        {"term": inv_vocab[i], "tfidf_lift": round(float(diff[i]), 4)}
        for i in top_idx
    ]

    return {
        "vocab_size": len(vocab),
        "test_samples": int(len(y_test)),
        "routing_accuracy_pct": round(accuracy * 100.0, 2),
        "top_breach_terms": top_breach_terms,
    }


def make_figures(
    df: pd.DataFrame,
    sql_results: dict[str, pd.DataFrame],
    tfidf_info: dict[str, object],
) -> None:
    """Create 4 clean, high-resolution charts for reports and dashboards."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    # 1. Monthly volume & breach rate
    monthly = sql_results["sql_monthly_trend"]
    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))
    x = np.arange(len(monthly))
    ax1.bar(x, monthly["ticket_volume"], color="#cbd5e1", label="Ticket Volume")
    ax1.set_ylabel("Monthly Grievances", color="#334155")
    ax1.set_xticks(x[::2])
    ax1.set_xticklabels(monthly["month"].iloc[::2], rotation=45, ha="right")

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["breach_rate_pct"], color="#b91c1c", marker="o", linewidth=2.2, label="SLA Breach Rate (%)")
    ax2.set_ylabel("SLA Breach Rate (%)", color="#b91c1c")
    ax2.set_ylim(0, max(monthly["breach_rate_pct"]) * 1.25)
    ax1.set_title("Monthly Grievance Intake vs. SLA Breach Rate (2024-2025)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "monthly_grievance_trend.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. Department SLA compliance bar chart
    dept_df = sql_results["sql_department_sla"].sort_values("sla_compliance_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bar_colors = ["#dc2626" if v < 55 else "#f59e0b" if v < 70 else "#0f766e" for v in dept_df["sla_compliance_pct"]]
    ax.barh(dept_df["department"], dept_df["sla_compliance_pct"], color=bar_colors)
    for i, (_, row) in enumerate(dept_df.iterrows()):
        ax.text(row["sla_compliance_pct"] + 1.0, i, f"{row['sla_compliance_pct']}%", va="center", fontsize=9)
    ax.set_xlim(0, 102)
    ax.set(title="Department SLA Compliance Rate (%)", xlabel="SLA Compliance (%)", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "department_sla_performance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 3. Channel resolution time boxplot
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    order = ["Web Portal", "Mobile App", "Helpline 1905", "CSC Centre"]
    sns.boxplot(data=df, x="intake_channel", y="resolution_hours", order=order, palette="Set2", ax=ax)
    ax.set(title="Resolution Time Distribution by Intake Channel", xlabel="Intake Channel", ylabel="Resolution Hours")
    ax.set_ylim(0, df["resolution_hours"].quantile(0.96))
    fig.tight_layout()
    fig.savefig(FIG_DIR / "channel_resolution_boxplot.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 4. Top TF-IDF terms associated with SLA breaches
    terms_df = pd.DataFrame(tfidf_info["top_breach_terms"]).sort_values("tfidf_lift", ascending=True)
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.barh(terms_df["term"], terms_df["tfidf_lift"], color="#1d4ed8")
    ax.set(title="Top TF-IDF Grievance Keywords Associated with SLA Breaches", xlabel="Mean TF-IDF Lift (Breached - On-Time)", ylabel="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "complaint_keyword_drivers.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def build_dashboard(summary: dict[str, object], sql_results: dict[str, pd.DataFrame]) -> None:
    """Generate a self-contained interactive MIS dashboard HTML page."""
    DASH_DIR.mkdir(parents=True, exist_ok=True)
    dept_rows = sql_results["sql_department_sla"].to_dict(orient="records")
    chan_rows = sql_results["sql_channel_performance"].to_dict(orient="records")
    risk_rows = sql_results["sql_high_risk_hotspots"].to_dict(orient="records")

    html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>e-Governance Public Grievance &amp; SLA MIS Dashboard</title>
  <style>
    :root {{ --bg:#f8fafc; --card:#ffffff; --ink:#0f172a; --muted:#475569; --accent:#1d4ed8; --border:#e2e8f0; }}
    * {{ box-sizing: border-box; }}
    body {{ margin:0; font-family: "Segoe UI", Arial, sans-serif; background:var(--bg); color:var(--ink); padding:24px; }}
    .wrap {{ max-width:1180px; margin:0 auto; }}
    h1 {{ margin:0 0 6px; font-size:24px; }}
    .sub {{ color:var(--muted); margin:0 0 20px; font-size:14px; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(200px, 1fr)); gap:14px; margin-bottom:22px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
    .kpi span {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }}
    .kpi strong {{ display:block; font-size:24px; margin-top:6px; color:var(--accent); }}
    .grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:16px; margin-bottom:22px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
    .card h2 {{ margin:0 0 12px; font-size:16px; }}
    .card img {{ width:100%; height:auto; border-radius:6px; }}
    table {{ width:100%; border-collapse:collapse; font-size:13px; }}
    th, td {{ text-align:left; padding:9px 10px; border-bottom:1px solid var(--border); }}
    th {{ background:#f1f5f9; font-weight:600; }}
    input {{ padding:8px 12px; border:1px solid var(--border); border-radius:6px; width:280px; margin-bottom:12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Public Grievance &amp; e-Governance SLA MIS Dashboard</h1>
    <p class="sub">SQLite + Python EDA + Statistical Hypothesis Testing + TF-IDF Auto-Routing | Abhishek Kumar</p>

    <div class="kpis">
      <div class="kpi"><span>Clean Tickets Analyzed</span><strong>{summary["clean_rows"]:,}</strong></div>
      <div class="kpi"><span>Overall SLA Compliance</span><strong>{summary["sla_compliance_pct"]}%</strong></div>
      <div class="kpi"><span>Median Resolution Time</span><strong>{summary["median_resolution_hours"]} hrs</strong></div>
      <div class="kpi"><span>TF-IDF Routing Accuracy</span><strong>{summary["tfidf_routing"]["routing_accuracy_pct"]}%</strong></div>
      <div class="kpi"><span>Avg Citizen CSAT</span><strong>{summary["avg_csat"]} / 5.0</strong></div>
    </div>

    <div class="grid">
      <div class="card"><h2>Monthly Volume &amp; SLA Breach Trend</h2><img src="../figures/monthly_grievance_trend.png" alt="Monthly trend" /></div>
      <div class="card"><h2>Department SLA Compliance</h2><img src="../figures/department_sla_performance.png" alt="Department SLA" /></div>
      <div class="card"><h2>Channel Resolution Distribution</h2><img src="../figures/channel_resolution_boxplot.png" alt="Channel boxplot" /></div>
      <div class="card"><h2>Top Breach Keyword Drivers (TF-IDF)</h2><img src="../figures/complaint_keyword_drivers.png" alt="TF-IDF keywords" /></div>
    </div>

    <div class="card" style="margin-bottom:18px;">
      <h2>Department Bottleneck Ranking (from SQLite)</h2>
      <input type="text" id="deptSearch" placeholder="Filter department..." onkeyup="filterTable('deptSearch','deptTable')" />
      <table id="deptTable">
        <thead><tr><th>Rank</th><th>Department</th><th>Tickets</th><th>Breached</th><th>SLA Compliance</th><th>Avg Hours</th><th>Avg CSAT</th></tr></thead>
        <tbody>
          {''.join(f"<tr><td>{r['bottleneck_rank']}</td><td>{r['department']}</td><td>{r['total_tickets']}</td><td>{r['breached_tickets']}</td><td>{r['sla_compliance_pct']}%</td><td>{r['avg_resolution_hours']}</td><td>{r['avg_csat']}</td></tr>" for r in dept_rows)}
        </tbody>
      </table>
    </div>

    <div class="grid">
      <div class="card">
        <h2>Intake Channel Performance</h2>
        <table>
          <thead><tr><th>Channel</th><th>Tickets</th><th>Share</th><th>Avg Hrs</th><th>Breach %</th></tr></thead>
          <tbody>
            {''.join(f"<tr><td>{r['intake_channel']}</td><td>{r['total_tickets']}</td><td>{r['share_pct']}%</td><td>{r['avg_resolution_hours']}</td><td>{r['breach_rate_pct']}%</td></tr>" for r in chan_rows)}
          </tbody>
        </table>
      </div>
      <div class="card">
        <h2>Top High-Risk District × Department Hotspots</h2>
        <table>
          <thead><tr><th>District</th><th>Department</th><th>Tickets</th><th>Breach %</th></tr></thead>
          <tbody>
            {''.join(f"<tr><td>{r['district']}</td><td>{r['department']}</td><td>{r['total_tickets']}</td><td>{r['breach_rate_pct']}%</td></tr>" for r in risk_rows)}
          </tbody>
        </table>
      </div>
    </div>
  </div>
  <script>
    function filterTable(inputId, tableId) {{
      const q = document.getElementById(inputId).value.toLowerCase();
      document.querySelectorAll(`#${{tableId}} tbody tr`).forEach(tr => {{
        tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
      }});
    }}
  </script>
</body>
</html>"""
    (DASH_DIR / "index.html").write_text(html, encoding="utf-8")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_path = DATA_DIR / "grievances_raw.csv"
    if raw_path.exists():
        raw_df = pd.read_csv(raw_path)
    else:
        raw_df = generate_raw_grievances()
        raw_df.to_csv(raw_path, index=False)

    clean_df = clean_grievances(raw_df)
    clean_df.to_csv(DATA_DIR / "grievances_clean.csv", index=False)

    sql_results = run_sqlite_analytics(clean_df)
    stat_tests = run_statistical_tests(clean_df)
    tfidf_info = run_tfidf_department_router(clean_df)
    make_figures(clean_df, sql_results, tfidf_info)

    summary = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "duplicates_removed": int(raw_df["ticket_id"].duplicated().sum()),
        "sla_compliance_pct": round(float((1 - clean_df["sla_breached"].mean()) * 100), 2),
        "breach_rate_pct": round(float(clean_df["sla_breached"].mean() * 100), 2),
        "median_resolution_hours": round(float(clean_df["resolution_hours"].median()), 1),
        "avg_csat": round(float(clean_df["satisfaction_score"].mean()), 2),
        "lowest_sla_department": sql_results["sql_department_sla"].iloc[0].to_dict(),
        "highest_sla_department": sql_results["sql_department_sla"].iloc[-1].to_dict(),
        "statistical_tests": stat_tests,
        "tfidf_routing": tfidf_info,
    }
    (ROOT / "analysis_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    build_dashboard(summary, sql_results)
    print("Pipeline complete:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
