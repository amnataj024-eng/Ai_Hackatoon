import os
import pandas as pd
import streamlit as st
from agents import RetailMultiAgent, classify_reviews
from analytics import build_charts, defect_rates_by_product, load_data, sales_metrics
from rag import PolicyRAG

st.set_page_config(
    page_title="RetailNova AI — Pakistan Retail Intelligence",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- CUSTOM MODERN SAAS CSS ----------
st.markdown(
    """
    <style>
    /* Background gradient like modern AI SaaS */
    .stApp {
        background: radial-gradient(circle at 12% 10%, #e9e6ff 0%, #f7f6ff 38%, #eef4ff 72%, #ffffff 100%);
        color: #16143b;
        font-family: 'Segoe UI', Inter, system-ui, sans-serif;
    }

    /* Hide default Streamlit clutter EXCEPT sidebar toggle */
    #MainMenu, footer {visibility: hidden;}
    header {background: transparent !important;}
    [data-testid="collapsedControl"] {
        visibility: visible !important;
        display: flex !important;
        opacity: 1 !important;
        background: #ffffff !important;
        border: 1.5px solid #5b4df7 !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 18px rgba(91, 77, 247, 0.2) !important;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: rgba(255, 255, 255, 0.88);
        backdrop-filter: blur(12px);
        border-right: 1px solid #e6e2ff;
    }

    /* Gradient brand title */
    .hero-title {
        font-size: 2.35rem;
        font-weight: 800;
        text-align: center;
        margin-bottom: 0.25rem;
        color: #13112e;
    }
    .hero-gradient {
        background: linear-gradient(90deg, #5b4df7 0%, #7c3aed 50%, #2563eb 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        text-align: center;
        color: #5b5f7a;
        font-size: 0.98rem;
        margin-bottom: 1.5rem;
    }

    /* Glowing AI Orb */
    .ai-orb {
        width: 78px;
        height: 78px;
        margin: 0 auto 1rem auto;
        border-radius: 50%;
        background: radial-gradient(circle at 30% 30%, #e0dcff, #8b5cf6 45%, #3b82f6 85%);
        box-shadow: 0 0 32px rgba(124, 58, 237, 0.45), 0 0 60px rgba(59, 130, 246, 0.25);
    }

    /* Feature Pills */
    .pill-row {
        display: flex;
        justify-content: center;
        gap: 0.6rem;
        flex-wrap: wrap;
        margin-bottom: 1.4rem;
    }
    .pill {
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid #e2ddff;
        border-radius: 999px;
        padding: 0.35rem 0.9rem;
        font-size: 0.82rem;
        font-weight: 600;
        color: #342f6d;
        box-shadow: 0 2px 10px rgba(91, 77, 247, 0.08);
    }

    /* Glass Cards */
    .glass-card {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #e6e3ff;
        border-radius: 18px;
        padding: 1.1rem 1.25rem;
        box-shadow: 0 8px 28px rgba(76, 62, 198, 0.07);
        margin-bottom: 0.9rem;
    }
    .card-title {
        font-weight: 700;
        font-size: 1rem;
        color: #1a1740;
        margin-bottom: 0.2rem;
    }
    .card-desc {
        font-size: 0.84rem;
        color: #626785;
    }

    /* Buttons */
    .stButton > button {
        background: linear-gradient(90deg, #2d1b69 0%, #5b4df7 100%);
        color: white !important;
        border: none;
        border-radius: 12px;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
        box-shadow: 0 6px 18px rgba(91, 77, 247, 0.25);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(91, 77, 247, 0.35);
    }

    /* Text Input */
    .stTextInput > div > div > input {
        border-radius: 14px;
        border: 1.5px solid #dad5ff;
        padding: 0.65rem 1rem;
        background: rgba(255, 255, 255, 0.95);
    }

    /* KPI Metrics */
    div[data-testid="metric-container"] {
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid #e6e3ff;
        border-radius: 16px;
        padding: 1rem 1.2rem;
        box-shadow: 0 6px 20px rgba(76, 62, 198, 0.06);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- LOAD DATA ----------
DATA_DIR = "Hackathon"
KB_DIR = f"{DATA_DIR}/Knowledge_Base"
CLASSIFIED_PATH = f"{DATA_DIR}/classified_reviews.csv"

orders_df, products_df, reviews_df, removed_dups = load_data(DATA_DIR)
rag = PolicyRAG(kb_dir=KB_DIR)

if os.path.exists(CLASSIFIED_PATH):
    reviews_df = pd.read_csv(CLASSIFIED_PATH)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "page" not in st.session_state:
    st.session_state.page = "AI Workspace"
if "query_input" not in st.session_state:
    st.session_state.query_input = ""

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## RetailNova <span style='color:#6d28d9'>AI</span>", unsafe_allow_html=True)
    st.caption("Pakistan Retail Intelligence")

    if st.button("+ New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.query_input = ""
        st.session_state.page = "AI Workspace"
        st.rerun()

    st.markdown("---")
    nav = st.radio(
        "Workspace",
        ["AI Workspace", "Executive Dashboard", "Reviews & Defects", "Policy Library"],
        index=["AI Workspace", "Executive Dashboard", "Reviews & Defects", "Policy Library"].index(
            st.session_state.page
        ),
        label_visibility="collapsed",
    )
    st.session_state.page = nav

    st.markdown("---")
    st.caption(f"Clean Orders: **{len(orders_df):,}** ({removed_dups} duplicates removed)")
    scope = st.radio("Revenue Scope", ["All Clean Orders", "Completed Only"])
    include_all = scope == "All Clean Orders"

    if st.button("Run Review Classification", use_container_width=True):
        with st.spinner("Classifying unique reviews..."):
            reviews_df = classify_reviews(reviews_df, out_csv=CLASSIFIED_PATH, force=True)
        st.success("Classified & Saved!")

    if os.path.exists(CLASSIFIED_PATH):
        with open(CLASSIFIED_PATH, "rb") as f:
            st.download_button(
                "Export classified_reviews.csv",
                f.read(),
                file_name="classified_reviews.csv",
                use_container_width=True,
            )

# Pre-compute charts
fig_m, fig_t, fig_c, fig_cat, fig_d = build_charts(
    orders_df, reviews_df, products_df, include_all_statuses=include_all
)

# ---------- PAGE 1: AI WORKSPACE (HERO + CHAT + 2x2 CARDS) ----------
if st.session_state.page == "AI Workspace":
    st.markdown(
        """
        <div class="pill-row">
            <span class="pill">Smart Multi-Agent</span>
            <span class="pill">RAG Policy Citations</span>
            <span class="pill">Sales Analytics</span>
            <span class="pill">Defect Detection</span>
        </div>
        <div class="ai-orb"></div>
        <div class="hero-title">Hello, <span class="hero-gradient">Team</span><br>What should we analyze today?</div>
        <div class="hero-sub">Ask about PKR revenue, product defect rates, company policies, or get data-driven recommendations.</div>
        """,
        unsafe_allow_html=True,
    )

    def _run_query(q_text: str):
        clean_q = (q_text or "").strip()
        if not clean_q:
            return
        with st.spinner("Multi-Agent System working..."):
            agent = RetailMultiAgent(orders_df, reviews_df, products_df, rag)
            res = agent.recommendation_agent(clean_q)
        st.session_state.messages.append({"q": clean_q, "res": res})

    # Chat Input Bar
    col_in, col_btn = st.columns([5, 1])
    with col_in:
        query = st.text_input(
            "Ask me anything...",
            key="query_input",
            placeholder="Ask me anything... (e.g., Can a customer replace defective earbuds after 5 days?)",
            label_visibility="collapsed",
        )
    with col_btn:
        send = st.button("Ask AI", use_container_width=True)

    # 2x2 Action Cards
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            '<div class="glass-card"><div class="card-title">Analyze Revenue</div><div class="card-desc">Top-performing products, monthly trends & PKR net revenue after discounts.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Which product generated the highest revenue?", key="card1", use_container_width=True):
            _run_query("Which product generated the highest revenue?")

        st.markdown(
            '<div class="glass-card"><div class="card-title">Investigate Defects</div><div class="card-desc">Find products with the highest defect complaint rates & priority fixes.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Which products should management investigate first?", key="card3", use_container_width=True):
            _run_query("Which products should management investigate first?")

    with c2:
        st.markdown(
            '<div class="glass-card"><div class="card-title">Policy Lookup (RAG)</div><div class="card-desc">Instant grounded answers with exact company policy citations.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Can a customer replace defective earbuds after 5 days?", key="card2", use_container_width=True):
            _run_query("Can a customer replace defective earbuds after five days?")

        st.markdown(
            '<div class="glass-card"><div class="card-title">Business Recommendations</div><div class="card-desc">Combine complaints, sales & policies into clear management actions.</div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Analyze complaints & recommend improvements", key="card4", use_container_width=True):
            _run_query("Analyze customer complaints and recommend improvements based on company policies.")

    # Handle Query Execution from text input + Ask AI button
    if send and query.strip():
        _run_query(query.strip())

    # Render Chat History
    if st.session_state.messages:
        st.markdown("---")
        for msg in reversed(st.session_state.messages):
            st.markdown(f"**You:** {msg['q']}")
            st.markdown(f'<div class="glass-card">{msg["res"]["answer"]}</div>', unsafe_allow_html=True)
            t_col, s_col = st.columns(2)
            with t_col:
                with st.expander("Agent Trace"):
                    for step in msg["res"]["trace"]:
                        st.write(f"• {step}")
            with s_col:
                with st.expander("Policy Citations"):
                    if msg["res"]["sources"]:
                        for h in msg["res"]["sources"]:
                            st.caption(f"{h['source']} (dist: {h['distance']:.2f})")
                            st.write(h["text"])
                    else:
                        st.warning("Insufficient policy info found in Knowledge Base.")

# ---------- PAGE 2: DASHBOARD ----------
elif st.session_state.page == "Executive Dashboard":
    st.markdown('<div class="hero-title" style="text-align:left;">Executive <span class="hero-gradient">Dashboard</span></div>', unsafe_allow_html=True)
    m = sales_metrics(orders_df, include_all_statuses=include_all)
    k1, k2, k3 = st.columns(3)
    k1.metric("Net Revenue (PKR)", f"{m['net_revenue']:,.0f}")
    k2.metric("Clean Orders", f"{m['orders_count']:,}")
    k3.metric("Avg Discount (%)", f"{m['avg_discount_pct']:.1f}%")

    st.plotly_chart(fig_m, use_container_width=True)
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(fig_t, use_container_width=True)
    with c2:
        st.plotly_chart(fig_c, use_container_width=True)

# ---------- PAGE 3: REVIEWS & DEFECTS ----------
elif st.session_state.page == "Reviews & Defects":
    st.markdown('<div class="hero-title" style="text-align:left;">Reviews & <span class="hero-gradient">Defect Analysis</span></div>', unsafe_allow_html=True)
    if "category" in reviews_df.columns:
        st.dataframe(defect_rates_by_product(reviews_df, products_df), use_container_width=True)
        r1, r2 = st.columns(2)
        with r1:
            if fig_cat:
                st.plotly_chart(fig_cat, use_container_width=True)
        with r2:
            if fig_d:
                st.plotly_chart(fig_d, use_container_width=True)
        cat_filter = st.selectbox("Filter by Category", ["All"] + sorted(reviews_df["category"].unique().tolist()))
        shown = reviews_df if cat_filter == "All" else reviews_df[reviews_df["category"] == cat_filter]
        st.dataframe(shown.head(200), use_container_width=True)
    else:
        st.warning("Sidebar se 'Run Review Classification' click karein.")

# ---------- PAGE 4: POLICY LIBRARY ----------
elif st.session_state.page == "Policy Library":
    st.markdown('<div class="hero-title" style="text-align:left;">Company <span class="hero-gradient">Policy Library</span></div>', unsafe_allow_html=True)
    for fname in sorted(os.listdir(KB_DIR)):
        with st.expander(fname):
            with open(os.path.join(KB_DIR, fname), encoding="utf-8") as f:
                st.code(f.read())