"""Single-instance hosted subscription access and atomic daily model budgets."""
import hashlib
import os
from pathlib import Path
import sqlite3
from datetime import datetime, timezone
from urllib.parse import urlencode

import requests
import streamlit as st


class BudgetExceeded(ValueError):
    pass


def reserve_call(account, path, limit):
    day = datetime.now(timezone.utc).date().isoformat()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=10) as db:
        db.execute("CREATE TABLE IF NOT EXISTS usage (account TEXT, day TEXT, calls INTEGER, PRIMARY KEY(account, day))")
        db.execute("DELETE FROM usage WHERE day < ?", (day,))
        db.execute("INSERT OR IGNORE INTO usage VALUES (?, ?, 0)", (account, day))
        updated = db.execute("UPDATE usage SET calls=calls+1 WHERE account=? AND day=? AND calls<?",
                             (account, day, limit))
        if not updated.rowcount:
            raise BudgetExceeded("Daily model-call allowance reached. Local passage search is still available.")


def stripe_pages(resource, params, secret):
    params = {**params, "limit": 100}
    while True:
        response = requests.get("https://api.stripe.com/v1/" + resource, params=params,
                                auth=(secret, ""), timeout=10)
        response.raise_for_status()
        page = response.json()
        yield from page["data"]
        if not page["has_more"]:
            break
        params["starting_after"] = page["data"][-1]["id"]


@st.cache_data(ttl=60, max_entries=2048, show_spinner=False)
def subscribed(email, price, _secret):
    for customer in stripe_pages("customers", {"email": email}, _secret):
        subscriptions = stripe_pages("subscriptions", {"customer": customer["id"],
                                   "status": "active", "price": price}, _secret)
        if next(subscriptions, None):
            return True
    return False


def access_budget():
    mode = os.getenv("DOCUMIND_MODE", "local")
    if mode == "local":
        return None
    if mode != "paid":
        st.error("Invalid service mode.")
        st.stop()
    required = ["GEMINI_API_KEY", "STRIPE_SECRET_KEY", "STRIPE_PRICE_ID", "STRIPE_PAYMENT_LINK"]
    if not all(os.getenv(name) for name in required):
        st.error("Paid access needs to be configured by the operator.")
        st.stop()
    if not getattr(st.user, "is_logged_in", False):
        if st.button("Sign in to DocuMind"):
            st.login()
        st.stop()
    if st.button("Sign out"):
        st.logout()
    email = st.user.get("email")
    if not email or st.user.get("email_verified") is not True:
        st.error("Sign in with a verified email address.")
        st.stop()
    try:
        active = subscribed(email, os.environ["STRIPE_PRICE_ID"], os.environ["STRIPE_SECRET_KEY"])
    except (requests.RequestException, KeyError, ValueError):
        st.error("Subscription verification is temporarily unavailable. Try again shortly.")
        st.stop()
    if not active:
        link = os.environ["STRIPE_PAYMENT_LINK"]
        sep = "&" if "?" in link else "?"
        st.link_button("Subscribe to DocuMind", link + sep + urlencode({"locked_prefilled_email": email}))
        st.caption("After checkout, allow a minute for activation.")
        st.button("Check subscription")
        st.stop()
    account = hashlib.sha256(email.casefold().encode()).hexdigest()
    return lambda: reserve_call(account, os.getenv("USAGE_DB", "runtime/usage.sqlite3"),
                                int(os.getenv("DAILY_MODEL_CALLS", "60")))
