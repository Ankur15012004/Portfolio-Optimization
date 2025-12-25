import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime, timedelta
import os

# Import backend logic
from src.live_system import (
    run_data_update, 
    get_system_status, 
    get_latest_hmm_view, 
    get_live_history
)

# --- PAGE CONFIG ---
st.set_page_config(
    page_title="Eigen-Fund Alpha Deck",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- STYLING ---
st.markdown("""
<style>
    .metric-container {
        background-color: #0E1117;
        border: 1px solid #262730;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .regime-pill {
        padding: 5px 15px;
        border-radius: 20px;
        color: white;
        font-weight: bold;
        display: inline-block;
    }
    .stDataFrame { width: 100%; }
</style>
""", unsafe_allow_html=True)

# --- CONFIG ---
CRYPTO_LIST = ['BTC-USD', 'ETH-USD', 'SOL-USD', 'BNB-USD', 'XRP-USD', 'ADA-USD', 'DOT-USD', 'AVAX-USD']
SATELLITE_LIST = ['PLTR', 'TSLA', 'ANET', 'SCHD']

def categorize_asset(ticker):
    if ticker == 'CASH': return 'Cash'
    if ticker in CRYPTO_LIST or "-USD" in ticker: return 'Crypto'
    if ticker in SATELLITE_LIST: return 'Satellite'
    return 'Core Equity'

# --- HELPER FUNCTIONS ---

@st.cache_data(ttl=3600)
def get_benchmark_data(start_date):
    """Fetches SPY data to compare against our fund."""
    try:
        spy = yf.download("SPY", start=start_date, progress=False)
        if isinstance(spy.columns, pd.MultiIndex):
            spy = spy['Adj Close'] if 'Adj Close' in spy.columns else spy['Close']
        elif 'Adj Close' in spy.columns:
            spy = spy['Adj Close']
        else:
            spy = spy['Close']
        if isinstance(spy, pd.DataFrame):
            spy = spy.iloc[:, 0]
        
        # Force timezone naive to match our internal history
        spy.index = spy.index.tz_localize(None)
        return spy
    except Exception:
        return pd.Series()

def load_enriched_holdings():
    """Loads holdings and calculates real-time Dollar Value."""
    holdings_path = os.path.join("data", "holdings.csv")
    if not os.path.exists(holdings_path):
        return pd.DataFrame()

    df = pd.read_csv(holdings_path)
    price_map = {}
    
    # Load Prices
    for f in ["eigen_fund_equity_prices.csv", "eigen_fund_crypto_prices.csv"]:
        path = os.path.join("data", f)
        if os.path.exists(path):
            d = pd.read_csv(path, index_col=0, parse_dates=True)
            if not d.empty: price_map.update(d.iloc[-1].to_dict())

    # Calculate Value
    def get_val(row):
        if row['Ticker'] == 'CASH': return row['Shares'], 1.0
        price = price_map.get(row['Ticker'], 0.0)
        return row['Shares'] * price, price

    df[['Value', 'Price']] = df.apply(lambda x: pd.Series(get_val(x)), axis=1)
    df['Category'] = df['Ticker'].apply(categorize_asset)
    return df.sort_values('Value', ascending=False)

def calculate_kpis(df):
    """Calculates Sharpe, Vol, Drawdown AND CAGR."""
    if len(df) < 2: return 0, 0, 0, 0 
    
    rets = df['Daily_Return']
    
    # 1. Volatility (Annualized)
    vol = rets.std() * np.sqrt(252)
    
    # 2. CAGR (Geometric Mean)
    total_days = len(df)
    if total_days > 0:
        total_growth = df.iloc[-1]['NAV'] / df.iloc[0]['NAV']
        cagr = (total_growth ** (252 / total_days)) - 1
    else:
        cagr = 0.0

    # 3. Sharpe
    rf = 0.04
    sharpe = (cagr - rf) / vol if vol > 0 else 0
    
    # 4. Max Drawdown
    cum_ret = (1 + rets).cumprod()
    peak = cum_ret.cummax()
    drawdown = (cum_ret - peak) / peak
    max_dd = drawdown.min()
    
    return sharpe, vol, max_dd, cagr

def get_total_fees():
    fee_path = os.path.join("data", "fees_history.csv")
    if not os.path.exists(fee_path): return 0.0
    try:
        return pd.read_csv(fee_path)['Fees'].sum()
    except: return 0.0

# --- MAIN APP LOGIC ---
history_df = get_live_history()
hmm_view = get_latest_hmm_view()
portfolio_df = load_enriched_holdings()

# Calculate Total AUM
real_time_aum = portfolio_df['Value'].sum() if not portfolio_df.empty else 0.0

# Pre-Fetch Benchmark Data (For KPI Comparison)
spy_cagr = 0.0
spy_data = pd.Series()

if not history_df.empty:
    # Fix dates for comparison
    history_df['Date'] = pd.to_datetime(history_df['Date']).dt.normalize()
    start_date = history_df['Date'].iloc[0]
    
    spy_data = get_benchmark_data(start_date)
    if not spy_data.empty:
        # Calculate SPY CAGR same way
        spy_data.index = pd.to_datetime(spy_data.index).normalize()
        # Filter to matching dates
        spy_period = spy_data[spy_data.index >= start_date]
        if len(spy_period) > 1:
            spy_growth = spy_period.iloc[-1] / spy_period.iloc[0]
            days = len(spy_period)
            spy_cagr = (spy_growth ** (252 / days)) - 1

# --- HEADER ---
col_head1, col_head2 = st.columns([3, 1])
with col_head1:
    st.title("🦅 Eigen-Fund Alpha Deck")
    st.caption("Multi-Asset Regime Switching Strategy | Live Production Mode")

with col_head2:
    if "regime" in hmm_view:
        regime = hmm_view["regime"]
        color = "green" if "Bull" in regime else ("red" if "Bear" in regime else "gray")
        st.markdown(f'<div style="text-align: right; padding-top: 20px;">'
                    f'<span class="regime-pill" style="background-color: {color};">'
                    f'REGIME: {regime.split(" ")[0].upper()}</span></div>', 
                    unsafe_allow_html=True)

st.divider()

# --- KPI ROW ---
kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)

# KPI 1: Live AUM
start_nav = history_df.iloc[0]['NAV'] if not history_df.empty else 1
total_ret = (real_time_aum / start_nav) - 1
kpi1.metric("💰 Live AUM", f"${real_time_aum:,.0f}", f"{total_ret:+.2%}")

# Stats Calculation
sharpe, vol, max_dd, fund_cagr = 0, 0, 0, 0
if len(history_df) > 1:
    sharpe, vol, max_dd, fund_cagr = calculate_kpis(history_df)
    
# KPI 2: CAGR
kpi2.metric("🚀 CAGR", f"{fund_cagr:.1%}", f"vs SPY {spy_cagr:.1%}")

# KPI 3-6: Risk Metrics
if len(history_df) > 1:
    kpi3.metric("⚡ Sharpe", f"{sharpe:.2f}")
    kpi4.metric("🌊 Volatility", f"{vol:.1%}")
    kpi5.metric("📉 Drawdown", f"{max_dd:.1%}")
else:
    kpi3.metric("⚡ Sharpe", "0.00")
    kpi4.metric("🌊 Volatility", "0.0%")
    kpi5.metric("📉 Drawdown", "0.0%")

# KPI 6: Fees
total_fees_paid = get_total_fees()
kpi6.metric("💸 Tx Fees", f"${total_fees_paid:,.0f}")

# --- TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📈 Performance vs SPY", "💼 Holdings & Allocation", "🧠 Regime Monitor", "💰 AUM & Asset Flows", "📐 Quant Analytics"])

# TAB 1: PERFORMANCE ANALYSIS
with tab1:
    if not history_df.empty and len(history_df) > 1 and not spy_data.empty:
        # DATA PREP
        fund_series = history_df.set_index('Date')['NAV']
        combined = pd.DataFrame({'Eigen-Fund': fund_series}).join(spy_data.rename("S&P 500"), how='inner')
        
        if not combined.empty:
            daily_rets = combined.pct_change().dropna()
            equity_curve = (combined / combined.iloc[0] - 1) * 100
            
            # Growth Chart
            st.subheader("🚀 Cumulative Growth")
            fig_growth = px.line(equity_curve, x=equity_curve.index, y=equity_curve.columns, 
                                 color_discrete_map={"Eigen-Fund": "#00CC96", "S&P 500": "#636EFA"})
            fig_growth.update_layout(yaxis_title="Total Return (%)", xaxis_title=None, height=350, 
                                     hovermode="x unified", legend_title=None, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_growth, use_container_width=True)
            
            # Underwater Chart
            rolling_max = combined.cummax()
            drawdown = (combined - rolling_max) / rolling_max
            st.subheader("🌊 Drawdown (Risk Profile)")
            
            fig_dd = px.area(drawdown * 100, x=drawdown.index, y=drawdown.columns,
                             color_discrete_map={"Eigen-Fund": "#00CC96", "S&P 500": "#636EFA"})
            fig_dd.update_layout(yaxis_title="Drawdown (%)", xaxis_title=None, height=300, 
                                 hovermode="x unified", legend_title=None, margin=dict(l=0, r=0, t=0, b=0),
                                 yaxis_range=[min(drawdown.min().min()*100 * 1.1, -5), 1]) 
            st.plotly_chart(fig_dd, use_container_width=True)
            
            # Stats Table
            st.subheader("📊 Statistical Comparison")
            def get_stats(series):
                total_ret = (series.iloc[-1] / series.iloc[0]) - 1
                vol = series.pct_change().std() * np.sqrt(252)
                rets = series.pct_change().dropna()
                win_rate = len(rets[rets > 0]) / len(rets) if len(rets) > 0 else 0
                cum = (1+rets).cumprod()
                dd = (cum - cum.cummax()) / cum.cummax()
                max_d = dd.min()
                return total_ret, vol, win_rate, max_d

            fund_ret, fund_vol, fund_wr, fund_mdd = get_stats(combined['Eigen-Fund'])
            spy_ret, spy_vol, spy_wr, spy_mdd = get_stats(combined['S&P 500'])
            
            stats_data = {
                "Metric": ["Total Return", "Volatility (Risk)", "Max Drawdown", "Win Rate (Daily)"],
                "🦅 Eigen-Fund": [f"{fund_ret:+.2%}", f"{fund_vol:.1%}", f"{fund_mdd:.1%}", f"{fund_wr:.0%}"],
                "🇺🇸 S&P 500": [f"{spy_ret:+.2%}", f"{spy_vol:.1%}", f"{spy_mdd:.1%}", f"{spy_wr:.0%}"],
            }
            st.table(pd.DataFrame(stats_data).set_index("Metric"))
        else:
            st.warning("📉 Waiting for matching dates between Fund and SPY.")
    else:
        st.info("📉 Charts will appear after Day 2 of trading.")

# TAB 2: HOLDINGS
with tab2:
    col_tree, col_table = st.columns([1, 1])
    if not portfolio_df.empty:
        invested_df = portfolio_df[portfolio_df['Category'] != 'Cash'].copy()
        with col_tree:
            st.subheader("Asset Allocation")
            if not invested_df.empty:
                fig_tree = px.treemap(invested_df, path=['Category', 'Ticker'], values='Value', color='Category',
                                      color_discrete_map={'Core Equity': '#636EFA', 'Satellite': '#EF553B', 'Crypto': '#FFA15A', 'Cash': '#00CC96'})
                fig_tree.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=400)
                st.plotly_chart(fig_tree, use_container_width=True)
            else:
                st.info("100% Cash")
        with col_table:
            st.subheader("Positions")
            display_df = portfolio_df.copy()
            display_df['Price'] = display_df['Price'].apply(lambda x: f"${x:,.2f}")
            display_df['Value'] = display_df['Value'].apply(lambda x: f"${x:,.2f}")
            display_df['Allocation'] = (portfolio_df['Value'] / real_time_aum).apply(lambda x: f"{x:.1%}")
            st.dataframe(display_df[['Ticker', 'Category', 'Shares', 'Price', 'Value', 'Allocation']], hide_index=True, height=400)

# TAB 3: HMM BRAIN
with tab3:
    col_gauge, col_hist = st.columns([1, 2])
    with col_gauge:
        st.subheader("Current Signal")
        raw_probs = hmm_view.get("probs", {})
        if not raw_probs:
            bull, neut, bear = 0.0, 0.0, 0.0
            st.warning("No signal data.")
        else:
            bull, neut, bear = 0.0, 0.0, 0.0
            for k, v in raw_probs.items():
                ks = str(k)
                if "Bull" in ks: bull = v
                elif "Neutral" in ks: neut = v
                elif "Bear" in ks: bear = v
        
        df_probs = pd.DataFrame([{"Regime": "Bull 🟢", "Prob": bull}, {"Regime": "Neutral ⚪", "Prob": neut}, {"Regime": "Bear 🔴", "Prob": bear}])
        fig_bar = px.bar(df_probs, x="Prob", y="Regime", orientation='h', color="Regime", 
                         color_discrete_map={"Bull 🟢": "#00CC96", "Neutral ⚪": "gray", "Bear 🔴": "#EF553B"}, text_auto='.1%')
        fig_bar.update_layout(xaxis_range=[0,1], height=250, margin=dict(t=30,l=0,r=0,b=0), showlegend=False)
        st.plotly_chart(fig_bar, use_container_width=True)
    
    with col_hist:
        st.subheader("Recent Decisions")
        if not history_df.empty:
            st.dataframe(history_df.sort_values('Date', ascending=False).head(10), hide_index=True)

# TAB 4: AUM
with tab4:
    if not history_df.empty and len(history_df) > 1:
        st.subheader("💰 AUM Evolution (Net Liquidation Value)")
        aum_data = history_df.set_index('Date').copy()
        
        # Dynamic Y-Axis
        min_aum = aum_data['NAV'].min()
        max_aum = aum_data['NAV'].max()
        padding = (max_aum - min_aum) * 0.2 if max_aum != min_aum else max_aum * 0.001
        
        fig_aum = px.line(aum_data, x=aum_data.index, y='NAV', color_discrete_sequence=['#00CC96'])
        fig_aum.update_layout(yaxis_title="Total Assets ($)", xaxis_title=None, height=400, hovermode="x unified",
                              yaxis=dict(range=[min_aum - padding, max_aum + padding]))
        fig_aum.update_traces(fill='tozeroy', fillcolor='rgba(0, 204, 150, 0.1)') 
        st.plotly_chart(fig_aum, use_container_width=True)
        
        st.subheader("💸 Daily Net P&L ($)")
        aum_data['Daily_PL_Dollar'] = aum_data['NAV'].diff()
        aum_data['Color'] = np.where(aum_data['Daily_PL_Dollar'] >= 0, '#00CC96', '#EF553B')
        fig_bar_pl = px.bar(aum_data, x=aum_data.index, y='Daily_PL_Dollar', color='Color', color_discrete_map="identity")
        fig_bar_pl.update_layout(yaxis_title="Daily P&L ($)", xaxis_title=None, height=300, showlegend=False)
        st.plotly_chart(fig_bar_pl, use_container_width=True)
    else:
         st.info("📉 AUM Charts will appear after Day 2 of trading.")

# TAB 5: QUANT ANALYTICS (NEW!)
# TAB 5: QUANT ANALYTICS (Refined Math)
with tab5:
    st.subheader("📐 Deep Dive Metrics (Due Diligence)")
    
    if not history_df.empty and len(history_df) > 1 and not spy_data.empty:
        # Re-create combined DF
        fund_series = history_df.set_index('Date')['NAV']
        combined = pd.DataFrame({'Fund': fund_series}).join(spy_data.rename("SPY"), how='inner')
        
        if not combined.empty and len(combined) > 2:
            rets = combined.pct_change().dropna()
            
            # --- 1. PRO RATIOS ---
            col_q1, col_q2, col_q3, col_q4 = st.columns(4)
            
            # 1. Calculate Geometric CAGR (Most Accurate)
            total_days = len(combined)
            # Annualization Factor
            ann_factor = 252 / total_days
            
            fund_cagr = ((combined['Fund'].iloc[-1] / combined['Fund'].iloc[0]) ** ann_factor) - 1
            spy_cagr  = ((combined['SPY'].iloc[-1]  / combined['SPY'].iloc[0])  ** ann_factor) - 1
            
            # 2. Sortino (Downside Risk Only)
            downside_rets = rets['Fund'][rets['Fund'] < 0]
            downside_std = downside_rets.std() * np.sqrt(252)
            # Safety check to avoid division by zero if NO negative days
            if pd.isna(downside_std) or downside_std == 0: 
                downside_std = 0.01 
            
            sortino = (fund_cagr - 0.04) / downside_std
            
            # 3. Calmar (Return / Max Drawdown)
            roll_max = combined['Fund'].cummax()
            dd = (combined['Fund'] - roll_max) / roll_max
            max_dd = abs(dd.min())
            if max_dd == 0: max_dd = 0.01 # Safety check
            calmar = fund_cagr / max_dd
            
            # 4. Beta & Alpha (Using Geometric CAGR)
            cov_matrix = rets.cov()
            var_spy = rets['SPY'].var()
            beta = cov_matrix.loc['Fund', 'SPY'] / var_spy if var_spy > 0 else 0
            
            # Alpha = Fund Return - (RiskFree + Beta * (Market Return - RiskFree))
            # Jensen's Alpha using precise CAGR
            alpha = fund_cagr - (0.04 + beta * (spy_cagr - 0.04))
            
            col_q1.metric("🛡️ Sortino Ratio", f"{sortino:.2f}", help="Return per unit of Downside Risk")
            col_q2.metric("🏰 Calmar Ratio", f"{calmar:.2f}", help="Annual Return / Max Drawdown")
            col_q3.metric("🔗 Beta (vs SPY)", f"{beta:.2f}", help="Correlation: 1.0 = Market, 0.5 = Low Volatility")
            col_q4.metric("✨ Alpha (Excess)", f"{alpha:.1%}", help="Return generated purely by skill (above market risk)")
            
            # --- 2. MONTHLY HEATMAP ---
            st.divider()
            st.subheader("🗓️ Monthly Returns Heatmap")
            
            # Resample to Monthly
            monthly_rets = combined['Fund'].resample('ME').apply(lambda x: x.iloc[-1]/x.iloc[0] - 1 if len(x)>0 else 0)
            if not monthly_rets.empty:
                monthly_rets.index = pd.to_datetime(monthly_rets.index)
                heatmap_data = pd.DataFrame({
                    'Year': monthly_rets.index.year,
                    'Month': monthly_rets.index.month_name().str[:3], # Jan, Feb...
                    'Return': monthly_rets.values
                })
                
                # pivot for heatmap
                heatmap_pivot = heatmap_data.pivot(index='Year', columns='Month', values='Return')
                # Reorder columns
                month_order = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
                existing_months = [m for m in month_order if m in heatmap_pivot.columns]
                heatmap_pivot = heatmap_pivot[existing_months]
                
                # Color Styling function
                def color_scale(val):
                    color = '#00CC96' if val > 0 else '#EF553B' if val < 0 else 'grey'
                    return f'color: {color}'
                
                st.dataframe(heatmap_pivot.style.map(color_scale).format("{:.2%}"), use_container_width=True)
            
            # --- 3. ROLLING BETA (REGIME PROOF) ---
            st.divider()
            st.subheader("📉 Rolling 30-Day Beta (Regime Proof)")
            st.caption("This line should DROP when we switch to Neutral/Bear (Defensive), and RISE in Bull (Aggressive).")
            
            if len(rets) > 5: # Need slight history
                rolling_cov = rets['Fund'].rolling(window=10).cov(rets['SPY']) # Using 10-day for short history
                rolling_var = rets['SPY'].rolling(window=10).var()
                rolling_beta = rolling_cov / rolling_var
                
                fig_beta = px.line(rolling_beta, title="Rolling Beta to S&P 500")
                fig_beta.update_layout(yaxis_title="Beta", xaxis_title=None, showlegend=False, height=300)
                fig_beta.add_hline(y=1, line_dash="dash", line_color="gray", annotation_text="Market Correlation")
                st.plotly_chart(fig_beta, use_container_width=True)
            else:
                st.info("Need more data for Rolling Beta chart.")
                
        else:
            st.warning("📉 Not enough data for Quant Metrics yet (Need > 2 days).")
    else:
        st.info("📉 Metrics will appear after trading starts.")
# SIDEBAR
with st.sidebar:
    st.markdown("### Admin")
    if st.button("Force Update"):
        run_data_update()
        st.toast("Done!")