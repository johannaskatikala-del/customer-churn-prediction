"""
Synthetic e-commerce churn dataset generator.
Produces 1M+ records with 80 realistic features.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_churn_dataset(n_samples: int = 1_000_000, seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic e-commerce churn dataset.

    Args:
        n_samples: Number of customer records to generate (default: 1M)
        seed: Random seed for reproducibility

    Returns:
        pd.DataFrame with 80 features + 'churn' label
    """
    rng = np.random.default_rng(seed)

    # --- Demographics ---
    age = rng.integers(18, 75, n_samples)
    tenure_months = rng.integers(1, 120, n_samples)
    is_premium = rng.binomial(1, 0.3, n_samples)

    # --- RFM (Recency, Frequency, Monetary) ---
    days_since_last_purchase = rng.integers(1, 365, n_samples)
    purchase_frequency_30d = rng.poisson(2.5, n_samples)
    purchase_frequency_90d = purchase_frequency_30d * 3 + rng.integers(0, 5, n_samples)
    avg_order_value = rng.lognormal(4.0, 0.8, n_samples)
    total_spend_lifetime = avg_order_value * purchase_frequency_90d * (tenure_months / 3 + 1)

    # --- Browsing behavior ---
    sessions_last_30d = rng.poisson(8, n_samples)
    avg_session_duration_min = rng.exponential(12, n_samples)
    pages_per_session = rng.integers(1, 30, n_samples)
    cart_abandonment_rate = rng.beta(2, 5, n_samples)
    search_queries_30d = rng.poisson(15, n_samples)
    wishlist_items = rng.integers(0, 50, n_samples)
    product_views_30d = rng.poisson(25, n_samples)
    category_diversity = rng.integers(1, 12, n_samples)

    # --- Customer support ---
    support_tickets_total = rng.poisson(1.5, n_samples)
    support_tickets_resolved = np.minimum(support_tickets_total, rng.poisson(1.2, n_samples))
    avg_resolution_days = rng.exponential(3, n_samples)
    nps_score = rng.integers(0, 11, n_samples)
    complaints_12m = rng.poisson(0.4, n_samples)

    # --- Payment & subscription ---
    payment_failures_12m = rng.poisson(0.3, n_samples)
    discount_usage_rate = rng.beta(1.5, 4, n_samples)
    has_subscription = rng.binomial(1, 0.4, n_samples)
    subscription_months = has_subscription * rng.integers(1, 60, n_samples)
    preferred_payment = rng.choice([0, 1, 2, 3], n_samples)  # card/paypal/wallet/bnpl

    # --- Returns & reviews ---
    return_rate = rng.beta(1, 8, n_samples)
    review_count = rng.poisson(3, n_samples)
    avg_review_score = rng.uniform(1, 5, n_samples)
    items_returned_12m = rng.poisson(1, n_samples)

    # --- Engagement ---
    email_open_rate = rng.beta(2, 6, n_samples)
    email_click_rate = email_open_rate * rng.beta(2, 5, n_samples)
    push_notif_opt_in = rng.binomial(1, 0.55, n_samples)
    sms_opt_in = rng.binomial(1, 0.35, n_samples)
    loyalty_points_balance = rng.integers(0, 5000, n_samples)
    referrals_made = rng.poisson(0.5, n_samples)
    app_installs = rng.binomial(1, 0.6, n_samples)
    mobile_sessions_pct = rng.beta(3, 2, n_samples)

    # --- Geo / device ---
    region = rng.choice([0, 1, 2, 3, 4], n_samples)
    device_type = rng.choice([0, 1, 2], n_samples)  # desktop/mobile/tablet
    os_type = rng.choice([0, 1, 2], n_samples)       # iOS/Android/Windows

    # --- Temporal trends ---
    purchase_trend_3m = rng.normal(0, 1, n_samples)    # z-score vs prior 3m
    session_trend_3m = rng.normal(0, 1, n_samples)
    spend_trend_3m = rng.normal(0, 1, n_samples)
    days_since_last_login = rng.integers(0, 90, n_samples)
    inactive_days_streak = rng.integers(0, 60, n_samples)

    # --- Category affinity ---
    electronics_pct = rng.beta(2, 5, n_samples)
    apparel_pct = rng.beta(2, 5, n_samples)
    home_pct = rng.beta(2, 5, n_samples)
    beauty_pct = rng.beta(2, 5, n_samples)
    sports_pct = rng.beta(2, 5, n_samples)

    # --- Misc features ---
    account_age_years = tenure_months / 12
    orders_cancelled_rate = rng.beta(1, 9, n_samples)
    coupon_redemptions_12m = rng.poisson(2, n_samples)
    live_chat_interactions = rng.poisson(0.8, n_samples)
    social_login = rng.binomial(1, 0.3, n_samples)
    two_factor_enabled = rng.binomial(1, 0.4, n_samples)
    address_changes_12m = rng.integers(0, 4, n_samples)
    gift_cards_used = rng.integers(0, 5, n_samples)
    bundle_purchases = rng.poisson(0.6, n_samples)
    flash_sale_participation = rng.binomial(1, 0.45, n_samples)
    seasonal_buyer = rng.binomial(1, 0.25, n_samples)
    high_value_flag = (avg_order_value > np.percentile(avg_order_value, 80)).astype(int)
    vip_tier = rng.choice([0, 1, 2, 3], n_samples, p=[0.6, 0.25, 0.1, 0.05])
    competitor_site_visits = rng.poisson(2, n_samples)
    price_sensitivity = rng.beta(3, 3, n_samples)
    brand_affinity_score = rng.uniform(0, 1, n_samples)
    items_in_cart_now = rng.integers(0, 20, n_samples)

    # --- Engineered composite features ---
    support_resolution_rate = support_tickets_resolved / (support_tickets_total + 1)
    spend_per_session = total_spend_lifetime / (sessions_last_30d * 12 + 1)
    engagement_score = (email_open_rate * 0.4 + push_notif_opt_in * 0.3 + app_installs * 0.3)
    recency_frequency_score = (1 - days_since_last_purchase / 365) * purchase_frequency_30d
    value_per_tenure = total_spend_lifetime / (tenure_months + 1)


    # --- Extra features (to hit exactly 80) ---
    avg_items_per_order = rng.integers(1, 15, n_samples)
    cross_device_sessions = rng.binomial(1, 0.4, n_samples)
    weekend_shopper = rng.binomial(1, 0.45, n_samples)
    last_promo_response = rng.binomial(1, 0.35, n_samples)
    clv_segment = rng.choice([0, 1, 2, 3], n_samples, p=[0.4, 0.3, 0.2, 0.1])
    days_to_first_purchase = rng.integers(0, 30, n_samples)
    repeat_category_rate = rng.beta(3, 2, n_samples)

    # --- Churn label (logistic function over weighted risk factors) ---
    churn_score = (
        0.30 * (days_since_last_purchase / 365)
        + 0.20 * (inactive_days_streak / 60)
        + 0.15 * (1 - nps_score / 10)
        + 0.10 * (payment_failures_12m / 5)
        - 0.15 * is_premium
        - 0.10 * (tenure_months / 120)
        + 0.10 * (complaints_12m / 5)
        - 0.10 * push_notif_opt_in
        + rng.normal(0, 0.15, n_samples)   # realistic noise
    )
    churn_prob = 1 / (1 + np.exp(-3 * (churn_score - 0.5)))
    churn = (rng.uniform(size=n_samples) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": np.arange(1, n_samples + 1),
        # Demographics
        "age": age, "tenure_months": tenure_months, "is_premium": is_premium,
        # RFM
        "days_since_last_purchase": days_since_last_purchase,
        "purchase_frequency_30d": purchase_frequency_30d,
        "purchase_frequency_90d": purchase_frequency_90d,
        "avg_order_value": avg_order_value.round(2),
        "total_spend_lifetime": total_spend_lifetime.round(2),
        # Browsing
        "sessions_last_30d": sessions_last_30d,
        "avg_session_duration_min": avg_session_duration_min.round(2),
        "pages_per_session": pages_per_session,
        "cart_abandonment_rate": cart_abandonment_rate.round(4),
        "search_queries_30d": search_queries_30d,
        "wishlist_items": wishlist_items,
        "product_views_30d": product_views_30d,
        "category_diversity": category_diversity,
        # Support
        "support_tickets_total": support_tickets_total,
        "support_tickets_resolved": support_tickets_resolved,
        "avg_resolution_days": avg_resolution_days.round(2),
        "nps_score": nps_score,
        "complaints_12m": complaints_12m,
        # Payment
        "payment_failures_12m": payment_failures_12m,
        "discount_usage_rate": discount_usage_rate.round(4),
        "has_subscription": has_subscription,
        "subscription_months": subscription_months,
        "preferred_payment": preferred_payment,
        # Returns & reviews
        "return_rate": return_rate.round(4),
        "review_count": review_count,
        "avg_review_score": avg_review_score.round(2),
        "items_returned_12m": items_returned_12m,
        # Engagement
        "email_open_rate": email_open_rate.round(4),
        "email_click_rate": email_click_rate.round(4),
        "push_notif_opt_in": push_notif_opt_in,
        "sms_opt_in": sms_opt_in,
        "loyalty_points_balance": loyalty_points_balance,
        "referrals_made": referrals_made,
        "app_installs": app_installs,
        "mobile_sessions_pct": mobile_sessions_pct.round(4),
        # Geo/device
        "region": region, "device_type": device_type, "os_type": os_type,
        # Trends
        "purchase_trend_3m": purchase_trend_3m.round(4),
        "session_trend_3m": session_trend_3m.round(4),
        "spend_trend_3m": spend_trend_3m.round(4),
        "days_since_last_login": days_since_last_login,
        "inactive_days_streak": inactive_days_streak,
        # Category affinity
        "electronics_pct": electronics_pct.round(4),
        "apparel_pct": apparel_pct.round(4),
        "home_pct": home_pct.round(4),
        "beauty_pct": beauty_pct.round(4),
        "sports_pct": sports_pct.round(4),
        # Misc
        "account_age_years": account_age_years.round(2),
        "orders_cancelled_rate": orders_cancelled_rate.round(4),
        "coupon_redemptions_12m": coupon_redemptions_12m,
        "live_chat_interactions": live_chat_interactions,
        "social_login": social_login,
        "two_factor_enabled": two_factor_enabled,
        "address_changes_12m": address_changes_12m,
        "gift_cards_used": gift_cards_used,
        "bundle_purchases": bundle_purchases,
        "flash_sale_participation": flash_sale_participation,
        "seasonal_buyer": seasonal_buyer,
        "high_value_flag": high_value_flag,
        "vip_tier": vip_tier,
        "competitor_site_visits": competitor_site_visits,
        "price_sensitivity": price_sensitivity.round(4),
        "brand_affinity_score": brand_affinity_score.round(4),
        "items_in_cart_now": items_in_cart_now,
        # Engineered
        "support_resolution_rate": support_resolution_rate.round(4),
        "spend_per_session": spend_per_session.round(2),
        "engagement_score": engagement_score.round(4),
        "recency_frequency_score": recency_frequency_score.round(4),
        "value_per_tenure": value_per_tenure.round(2),
        "avg_items_per_order": avg_items_per_order,
        "cross_device_sessions": cross_device_sessions,
        "weekend_shopper": weekend_shopper,
        "last_promo_response": last_promo_response,
        "clv_segment": clv_segment,
        "days_to_first_purchase": days_to_first_purchase,
        "repeat_category_rate": repeat_category_rate.round(4),
        # Label
        "churn": churn,
    })

    print(f"Dataset shape : {df.shape}")
    print(f"Churn rate    : {churn.mean():.2%}")
    print(f"Features      : {df.shape[1] - 2} (excl. customer_id and churn)")
    return df


if __name__ == "__main__":
    df = generate_churn_dataset()
    out = Path(__file__).parent.parent / "data" / "raw" / "churn_dataset.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    print(f"Saved → {out}")
# NOTE: Extra features appended separately — see full version below
