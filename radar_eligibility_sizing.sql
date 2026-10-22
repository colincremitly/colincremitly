-- Stripe Radar eligibility sizing (Trino, environment: prod)
--
-- Today: Radar scores only for send countries USA, CAN, AUS.
-- Proposed: any send country where
--   (1) the payment profile's card was registered on Stripe, and
--   (2) the transaction is processed through Stripe.
-- Output: monthly card transactions by send country, split into
-- currently scored vs. newly eligible under the proposed rule.
--
-- Assumptions to confirm before trusting the numbers (run step 0 first):
--   * pax.card_registration_attempts has a gateway column and a success flag
--   * card identity = customer + card_last_four (pax skill convention)
--   * send country comes from public.transactions
--   * "processed through Stripe" = gateway of the first payment attempt

-- Step 0: confirm column names
-- SHOW COLUMNS FROM pax.card_registration_attempts;
-- SHOW COLUMNS FROM pax.card_payment_attempts;
-- SHOW COLUMNS FROM public.transactions;
-- SELECT gateway, COUNT(*) FROM pax.card_registration_attempts
--   WHERE attempt_created_date >= CURRENT_DATE - INTERVAL '30' DAY GROUP BY 1;

WITH stripe_registered_cards AS (
  -- Cards with at least one successful registration on Stripe
  SELECT
    customer_public_id,
    card_last_four,
    MIN(attempt_created_at) AS first_stripe_registration_at
  FROM pax.card_registration_attempts
  WHERE gateway = 'stripe'
    AND successful = TRUE
  GROUP BY 1, 2
),

txns AS (
  -- One row per card transaction, labelled by first-attempt gateway
  SELECT
    cpa.transaction_internal_id,
    cpa.customer_public_id,
    cpa.card_last_four,
    cpa.gateway,
    cpa.trx_ts,
    t.send_country
  FROM pax.card_payment_attempts cpa
  INNER JOIN public.transactions t
    ON cpa.transaction_internal_id = t.transaction_internal_id
  WHERE cpa.attempt_order_asc = 1
    AND cpa.attempt_created_date >= CURRENT_DATE - INTERVAL '90' DAY
    AND cpa.attempt_created_date < CURRENT_DATE
),

flagged AS (
  SELECT
    x.*,
    x.gateway = 'stripe' AS processed_on_stripe,
    src.customer_public_id IS NOT NULL AS card_registered_on_stripe,
    x.send_country IN ('USA', 'CAN', 'AUS') AS currently_scored_country
  FROM txns x
  LEFT JOIN stripe_registered_cards src
    ON x.customer_public_id = src.customer_public_id
    AND x.card_last_four = src.card_last_four
    AND src.first_stripe_registration_at <= x.trx_ts
)

SELECT
  DATE_TRUNC('month', trx_ts) AS trx_month,
  send_country,
  currently_scored_country,
  COUNT(*) AS card_txns,
  COUNT_IF(processed_on_stripe) AS stripe_processed_txns,
  COUNT_IF(card_registered_on_stripe) AS stripe_registered_txns,
  COUNT_IF(processed_on_stripe AND card_registered_on_stripe) AS meets_new_criteria,
  -- Incremental = meets new criteria but not scored today
  COUNT_IF(processed_on_stripe AND card_registered_on_stripe
           AND NOT currently_scored_country) AS newly_eligible_txns
FROM flagged
GROUP BY 1, 2, 3
ORDER BY 1 DESC, newly_eligible_txns DESC;

-- Headline: total incremental over the window
-- SELECT
--   COUNT_IF(currently_scored_country) AS currently_scored_txns,
--   COUNT_IF(processed_on_stripe AND card_registered_on_stripe
--            AND NOT currently_scored_country) AS newly_eligible_txns,
--   COUNT_IF(processed_on_stripe AND card_registered_on_stripe
--            AND NOT currently_scored_country) * 1.0
--     / NULLIF(COUNT_IF(currently_scored_country), 0) AS pct_uplift
-- FROM flagged;
