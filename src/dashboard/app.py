import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="FinGuard AI", page_icon="🛡️", layout="wide")

st.session_state.setdefault("token", None)
st.session_state.setdefault("user", None)
st.session_state.setdefault("result", None)
st.session_state.setdefault("customer", None)
st.session_state.setdefault("chat", [])


def call(method: str, path: str, **kw):
    """Call the API with the JWT. Returns parsed JSON or None."""
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    try:
        r = requests.request(method, API + path, headers=headers, timeout=90, **kw)
    except requests.ConnectionError:
        st.error("API not reachable. Is uvicorn running?")
        return None
    if r.status_code == 401:
        st.session_state.token = None
        st.warning("Session expired. Please log in again.")
        st.rerun()
    if r.status_code >= 400:
        st.error(f"Error {r.status_code}: {r.json().get('detail', r.text)}")
        return None
    return r.json()


def shap_chart(reasons):
    df = pd.DataFrame(reasons).iloc[::-1]
    labels = [f"{l} = {v}" for l, v in zip(df["label"], df["value"])]
    colors = ["#e55" if i > 0 else "#4c9" for i in df["impact"]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.barh(labels, df["impact"], color=colors)
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("Impact on risk (red = increases, green = reduces)")
    plt.tight_layout()
    return fig


# ================= SIDEBAR: LOGIN =================
with st.sidebar:
    st.title("🛡️ FinGuard AI")
    if st.session_state.token:
        st.success(f"Logged in: {st.session_state.user}")
        if st.button("Logout"):
            for k in ("token", "user", "result", "customer"):
                st.session_state[k] = None
            st.session_state.chat = []
            st.rerun()
    else:
        mode = st.radio("Account", ["Login", "Register"], horizontal=True)
        u = st.text_input("Username")
        p = st.text_input("Password", type="password")
        if st.button(mode):
            try:
                if mode == "Register":
                    r = requests.post(f"{API}/auth/register",
                                      json={"username": u, "password": p}, timeout=30)
                    st.info("Registered. Now login." if r.ok else r.text)
                else:
                    r = requests.post(f"{API}/auth/login",
                                      data={"username": u, "password": p}, timeout=30)
                    if r.ok:
                        st.session_state.token = r.json()["access_token"]
                        st.session_state.user = u
                        st.rerun()
                    else:
                        st.error("Wrong username or password")
            except requests.ConnectionError:
                st.error("API not reachable. Is uvicorn running?")

if not st.session_state.token:
    st.title("FinGuard AI")
    st.write("Real-time loan risk prediction with explainable AI and a GenAI advisor.")
    st.info("👈 Please login or register from the sidebar.")
    st.stop()

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📋 Loan Check", "💬 AI Advisor Chat", "🕘 History", "📈 Model Info", "🚨 Drift"])

# ================= TAB 1: LOAN CHECK =================
with tab1:
    st.subheader("Customer details")
    with st.form("loan_form"):
        c1, c2, c3 = st.columns(3)
        age = c1.number_input("Age", 18, 100, 28)
        income = c2.number_input("Monthly income", 100, 1_000_000, 2500, step=100)
        dependents = c3.number_input("Dependents", 0, 20, 3)
        util = c1.slider("Credit card utilization", 0.0, 1.5, 0.95, 0.01)
        debt = c2.slider("Debt ratio", 0.0, 5.0, 0.8, 0.01)
        lines = c3.number_input("Open credit lines", 0, 60, 4)
        p30 = c1.number_input("Late 30-59 days", 0, 20, 3)
        p60 = c2.number_input("Late 60-89 days", 0, 20, 1)
        p90 = c3.number_input("Late 90+ days", 0, 20, 2)
        re_loans = c1.number_input("Real estate loans", 0, 20, 0)
        go = st.form_submit_button("Check loan eligibility", type="primary")

    if go:
        customer = {
            "revolving_utilization": util, "age": int(age),
            "past_due_30_59": int(p30), "debt_ratio": debt,
            "monthly_income": float(income), "open_credit_lines": int(lines),
            "past_due_90": int(p90), "real_estate_loans": int(re_loans),
            "past_due_60_89": int(p60), "dependents": int(dependents),
        }
        with st.spinner("Analysing..."):
            res = call("POST", "/advise", json=customer)
        if res:
            st.session_state.result = res
            st.session_state.customer = customer
            st.session_state.chat = []

    res = st.session_state.result
    if res:
        st.divider()
        a, b, c = st.columns(3)
        if res["decision"] == "APPROVED":
            a.success("✅ APPROVED")
        else:
            a.error("❌ REJECTED")
        b.metric("Default probability", f"{res['default_probability']:.1%}")
        c.metric("Decision threshold", f"{res['threshold']:.1%}")
        st.progress(min(res["default_probability"], 1.0))

        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Why this decision? (SHAP)")
            st.pyplot(shap_chart(res["top_reasons"]))
        with right:
            st.markdown("#### 💡 Advisor")
            st.write(res["advice"])

# ================= TAB 2: CHAT =================
with tab2:
    st.subheader("Ask the AI advisor")
    if not st.session_state.customer:
        st.info("First run a loan check in the first tab.")
    else:
        st.caption("Try: 'If I reduce utilization to 30%, will I be approved?' "
                   "or 'EMI for 5,00,000 at 11% for 5 years?'")
        for role, msg in st.session_state.chat:
            st.chat_message(role).write(msg)
        q = st.chat_input("Your question")
        if q:
            st.chat_message("user").write(q)
            with st.spinner("Thinking..."):
                out = call("POST", "/chat",
                           json={"question": q, "customer": st.session_state.customer})
            if out:
                st.chat_message("assistant").write(out["answer"])
                st.session_state.chat += [("user", q), ("assistant", out["answer"])]

# ================= TAB 3: HISTORY =================
with tab3:
    st.subheader("Your last predictions")
    hist = call("GET", "/history")
    if hist:
        h = pd.DataFrame(hist)
        h["probability"] = (h["probability"] * 100).round(1).astype(str) + "%"
        st.dataframe(h, use_container_width=True, hide_index=True)
    else:
        st.write("No predictions yet.")

# ================= TAB 4: MODEL INFO =================
with tab4:
    st.subheader("Model performance")
    if os.path.exists("artifacts/meta.json"):
        meta = json.load(open("artifacts/meta.json"))
        m1, m2, m3 = st.columns(3)
        m1.metric("ROC-AUC", f"{meta['roc_auc']:.3f}")
        m2.metric("PR-AUC", f"{meta['pr_auc']:.3f}")
        m3.metric("Cost reduction vs approve-all",
                  f"{meta.get('cost_reduction', 0):.0%}")
    if os.path.exists("reports/model_comparison.csv"):
        st.markdown("#### Model comparison (5-fold CV)")
        st.dataframe(pd.read_csv("reports/model_comparison.csv"),
                     use_container_width=True, hide_index=True)
    i1, i2 = st.columns(2)
    if os.path.exists("artifacts/shap_summary.png"):
        i1.markdown("#### Global feature importance (SHAP)")
        i1.image("artifacts/shap_summary.png")
    if os.path.exists("reports/confusion_matrix.png"):
        i2.markdown("#### Confusion matrix (test set)")
        i2.image("reports/confusion_matrix.png")

# ================= TAB 5: DRIFT =================
with tab5:
    st.subheader("Data drift (PSI vs training data)")
    st.caption("PSI < 0.1 stable | 0.1 to 0.25 moderate | > 0.25 drift")
    if os.path.exists("reports/drift_report.csv"):
        d = pd.read_csv("reports/drift_report.csv")
        st.dataframe(d, use_container_width=True, hide_index=True)
        st.bar_chart(d.set_index("feature")["psi"])
        if (d["status"] == "DRIFT").any():
            st.error("Significant drift detected. Retraining recommended.")
        else:
            st.success("No significant drift.")
    else:
        st.info("Run: python -m src.monitoring.drift") 