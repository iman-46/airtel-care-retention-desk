-- name: q01_filter
SELECT subscriber_id, name, city, monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;

-- name: q02_plan_summary
SELECT p.plan_id,
       COUNT(s.subscriber_id) AS subscribers,
       AVG(s.monthly_charges_inr) AS avg_charges_inr,
       SUM(s.churned) * 100.0 / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;

-- name: q03_plan_leftjoin
SELECT p.plan_id,
       p.plan_name,
       COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s ON s.plan_id = p.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;

-- name: q04_idle_agents
SELECT a.agent_id, a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t ON t.agent_id = a.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;

-- name: q05_set_operations
WITH billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE lower(text) LIKE '%router%'
),
union_all_set AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_set AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersection_set AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT (SELECT COUNT(*) FROM union_all_set) AS n_union_all,
       (SELECT COUNT(*) FROM union_set) AS n_union,
       (SELECT COUNT(*) FROM intersection_set) AS n_intersect,
       (SELECT COUNT(*) FROM billing_only) AS n_billing_only;

-- name: q06_slow_billing_subscribers
WITH closed_billing AS (
    SELECT subscriber_id, resolution_hours
    FROM tickets
    WHERE category = 'billing'
      AND resolution_hours IS NOT NULL
),
subscriber_billing AS (
    SELECT subscriber_id,
           COUNT(*) AS n_tickets,
           AVG(resolution_hours) AS avg_hours
    FROM closed_billing
    GROUP BY subscriber_id
)
SELECT subscriber_id, n_tickets, avg_hours
FROM subscriber_billing
WHERE avg_hours > (SELECT AVG(resolution_hours) FROM closed_billing)
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;

-- name: q07_top_per_city
WITH ranked_subscribers AS (
    SELECT city,
           subscriber_id,
           monthly_charges_inr,
           ROW_NUMBER() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC, subscriber_id ASC
           ) AS row_num,
           RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS rnk,
           DENSE_RANK() OVER (
               PARTITION BY city
               ORDER BY monthly_charges_inr DESC
           ) AS dense_rnk,
           AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
    FROM subscribers
)
SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
       city_avg_charges_inr
FROM ranked_subscribers
WHERE row_num <= 3
ORDER BY city, row_num;

-- name: q08_usage_trend
WITH usage_windows AS (
    SELECT subscriber_id,
           month,
           data_gb,
           LAG(data_gb) OVER (
               PARTITION BY subscriber_id ORDER BY month
           ) AS usage_prev_month_gb,
           AVG(data_gb) OVER (
               PARTITION BY subscriber_id
               ORDER BY month
               ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
           ) AS usage_3m_avg_gb
    FROM monthly_usage
),
october_usage AS (
    SELECT subscriber_id,
           data_gb AS usage_oct_gb,
           usage_prev_month_gb AS usage_sep_gb,
           100.0 * (data_gb - usage_prev_month_gb) / usage_prev_month_gb
               AS usage_change_pct,
           usage_3m_avg_gb
    FROM usage_windows
    WHERE month = '2026-10'
)
SELECT subscriber_id,
       usage_oct_gb,
       usage_sep_gb,
       ROUND(usage_change_pct, 2) AS usage_change_pct,
       ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM october_usage
ORDER BY subscriber_id;

-- name: q09_features
WITH usage_window AS (
    SELECT subscriber_id,
           data_gb AS usage_oct_gb,
           usage_prev_month_gb AS usage_sep_gb,
           100.0 * (data_gb - usage_prev_month_gb) / usage_prev_month_gb
               AS usage_change_pct,
           usage_3m_avg_gb
    FROM (
        SELECT subscriber_id,
               month,
               data_gb,
               LAG(data_gb) OVER (
                   PARTITION BY subscriber_id ORDER BY month
               ) AS usage_prev_month_gb,
               AVG(data_gb) OVER (
                   PARTITION BY subscriber_id
                   ORDER BY month
                   ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
               ) AS usage_3m_avg_gb
        FROM monthly_usage
    ) AS monthly_windows
    WHERE month = '2026-10'
),
ticket_stats AS (
    SELECT subscriber_id,
           COUNT(*) AS tickets_90d,
           AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_stats AS (
    SELECT subscriber_id, COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
)
SELECT s.subscriber_id,
       p.line,
       s.contract,
       s.tenure_months,
       s.monthly_charges_inr,
       s.support_calls_30d,
       s.autopay,
       ts.tickets_90d,
       ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
       hp.high_priority_tickets,
       ROUND(uw.usage_change_pct, 2) AS usage_change_pct,
       ROUND(uw.usage_3m_avg_gb, 2) AS usage_3m_avg_gb,
       s.cancellation_reason,
       s.retention_offer_declined,
       s.churned
FROM subscribers AS s
INNER JOIN plans AS p ON p.plan_id = s.plan_id
LEFT JOIN ticket_stats AS ts ON ts.subscriber_id = s.subscriber_id
LEFT JOIN high_priority_stats AS hp ON hp.subscriber_id = s.subscriber_id
INNER JOIN usage_window AS uw ON uw.subscriber_id = s.subscriber_id
ORDER BY s.subscriber_id;
