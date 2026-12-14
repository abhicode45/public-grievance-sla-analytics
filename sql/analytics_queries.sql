-- Public Grievance & e-Governance SLA Analytics (SQLite)
-- Analytical queries using CTEs, aggregations, and window functions.

-- 1. Department-level SLA compliance and bottleneck ranking
WITH dept_stats AS (
    SELECT
        department,
        COUNT(*) AS total_tickets,
        SUM(CASE WHEN sla_breached = 1 THEN 1 ELSE 0 END) AS breached_tickets,
        ROUND(100.0 * SUM(CASE WHEN sla_breached = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS sla_compliance_pct,
        ROUND(AVG(resolution_hours), 1) AS avg_resolution_hours,
        ROUND(AVG(satisfaction_score), 2) AS avg_csat
    FROM grievances_clean
    GROUP BY department
)
SELECT
    RANK() OVER (ORDER BY sla_compliance_pct ASC) AS bottleneck_rank,
    department,
    total_tickets,
    breached_tickets,
    sla_compliance_pct,
    avg_resolution_hours,
    avg_csat
FROM dept_stats
ORDER BY bottleneck_rank;

-- 2. Monthly intake volume and SLA breach trend with month-over-month change
WITH monthly AS (
    SELECT
        strftime('%Y-%m', submitted_at) AS month,
        COUNT(*) AS ticket_volume,
        ROUND(100.0 * SUM(CASE WHEN sla_breached = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS breach_rate_pct,
        ROUND(AVG(resolution_hours), 1) AS avg_resolution_hours
    FROM grievances_clean
    GROUP BY strftime('%Y-%m', submitted_at)
)
SELECT
    month,
    ticket_volume,
    breach_rate_pct,
    avg_resolution_hours,
    ticket_volume - LAG(ticket_volume) OVER (ORDER BY month) AS mom_volume_delta
FROM monthly
ORDER BY month;

-- 3. Intake channel performance and escalation rate
SELECT
    intake_channel,
    COUNT(*) AS total_tickets,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS share_pct,
    ROUND(AVG(resolution_hours), 1) AS avg_resolution_hours,
    ROUND(100.0 * SUM(CASE WHEN escalated = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS escalation_rate_pct,
    ROUND(100.0 * SUM(CASE WHEN sla_breached = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS breach_rate_pct
FROM grievances_clean
GROUP BY intake_channel
ORDER BY breach_rate_pct DESC;

-- 4. Top 10 high-risk district x department combinations by breach volume
SELECT
    district,
    department,
    COUNT(*) AS total_tickets,
    SUM(CASE WHEN sla_breached = 1 THEN 1 ELSE 0 END) AS breached_tickets,
    ROUND(100.0 * SUM(CASE WHEN sla_breached = 1 THEN 1 ELSE 0 END) / COUNT(*), 2) AS breach_rate_pct
FROM grievances_clean
GROUP BY district, department
HAVING COUNT(*) >= 30
ORDER BY breached_tickets DESC, breach_rate_pct DESC
LIMIT 10;
