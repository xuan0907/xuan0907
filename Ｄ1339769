import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import scipy.optimize as sco
from datetime import datetime, timedelta

# ==========================================
# 1. 網頁基本設定
# ==========================================
st.set_page_config(page_title="ETF 智能投資組合配置系統", page_icon="📈", layout="wide")
st.title("📈 ETF 智能投資組合配置系統")
st.markdown("透過歷史資料 (Adj Close) 與相關性分析，利用機器學習演算法找出最佳夏普值的投資組合。")

# ==========================================
# 2. 側邊欄設定區 (Sidebar)
# ==========================================
st.sidebar.header("⚙️ 參數設定區")

# 預設候選清單
all_available_etfs = ['0056.TW', '00878.TW', '00929.TW', '00713.TW', '006208.TW', '0050.TW', '00881.TW', '00919.TW']
selected_etfs = st.sidebar.multiselect(
    "選擇候選 ETF 標的",
    options=all_available_etfs,
    default=['0056.TW', '00878.TW', '00929.TW', '00713.TW', '006208.TW']
)

market_etf = '0050.TW' # 固定大盤基準

alloc_method = st.sidebar.radio(
    "投資組合配置方法",
    options=['最適法 (Max Sharpe)', '平均分配 (Equal Weight)'],
    index=0
)

max_correlation = st.sidebar.slider(
    "相關性篩選器上限 (剔除過度集中)",
    min_value=0.5, max_value=1.0, value=0.8, step=0.05
)

period = st.sidebar.selectbox("回測期間", options=["6mo", "1y", "2y", "5y"], index=1)
risk_free_rate = 0.015 # 固定無風險利率 1.5%

# ==========================================
# 3. 資料抓取與快取 (Cache)
# ==========================================
@st.cache_data(ttl=3600) # 快取一小時，避免重複呼叫 API
def load_data(tickers, period_str):
    try:
        data = yf.download(tickers, period=period_str)['Adj Close']
        data = data.dropna()
        returns_df = data.pct_change().dropna()
        return data, returns_df
    except Exception as e:
        return None, None

if not selected_etfs:
    st.warning("⚠️ 請至少選擇一檔 ETF 標的進行運算。")
    st.stop()

# 確保大盤基準在名單內以供下載
download_tickers = list(set(selected_etfs + [market_etf]))

with st.spinner('從 Yahoo Finance 抓取最新歷史資料中...'):
    raw_data, returns = load_data(download_tickers, period)

if raw_data is None or returns.empty:
    st.error("資料抓取失敗，請稍後再試或檢查 ETF 代號。")
    st.stop()

# ==========================================
# 4. 核心運算：篩選與最佳化
# ==========================================
# 計算基礎統計量
annual_returns = returns.mean() * 252
annual_vols = returns.std() * np.sqrt(252)
sharpe_ratios = (annual_returns - risk_free_rate) / annual_vols

# 建立相關性矩陣
active_etfs = [etf for etf in selected_etfs if etf != market_etf] 
if not active_etfs:
    active_etfs = selected_etfs

corr_matrix = returns[active_etfs].corr()

# 相關性篩選
to_drop = set()
for i in range(len(active_etfs)):
    for j in range(i+1, len(active_etfs)):
        sym1, sym2 = active_etfs[i], active_etfs[j]
        if sym1 in to_drop or sym2 in to_drop:
            continue
        if corr_matrix.loc[sym1, sym2] > max_correlation:
            if sharpe_ratios[sym1] > sharpe_ratios[sym2]:
                to_drop.add(sym2)
            else:
                to_drop.add(sym1)

final_etfs = [s for s in active_etfs if s not in to_drop]
num_assets = len(final_etfs)
final_returns = returns[final_etfs]

# 權重配置
if alloc_method == '平均分配 (Equal Weight)' or num_assets == 0:
    weights = np.array([1.0 / num_assets] * num_assets)
else:
    def calc_portfolio_perf(weights, mean_returns, cov_matrix):
        port_return = np.sum(mean_returns * weights) * 252
        port_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights))) * np.sqrt(252)
        return port_return, port_std

    def neg_sharpe_ratio(weights, mean_returns, cov_matrix, risk_free_rate):
        p_ret, p_std = calc_portfolio_perf(weights, mean_returns, cov_matrix)
        return - (p_ret - risk_free_rate) / p_std

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0.0, 1.0) for _ in range(num_assets))
    init_guess = [1. / num_assets] * num_assets

    opt_results = sco.minimize(neg_sharpe_ratio, init_guess, 
                               args=(final_returns.mean(), final_returns.cov(), risk_free_rate), 
                               method='SLSQP', bounds=bounds, constraints=constraints)
    weights = opt_results.x

# 計算投資組合表現
returns['投資組合'] = final_returns.dot(weights)
cum_returns = (1 + returns).cumprod() - 1

# ==========================================
# 5. 網頁視覺化呈現
# ==========================================
st.divider()

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 最終配置權重")
    if to_drop:
        st.info(f"💡 因相關性大於 {max_correlation}，自動剔除了夏普值較低的: {', '.join(to_drop)}")
    
    weight_dict = {sym: w for sym, w in zip(final_etfs, weights)}
    weight_df = pd.DataFrame(list(weight_dict.items()), columns=['ETF 標的', '配置權重'])
    weight_df['配置權重'] = (weight_df['配置權重'] * 100).round(2).astype(str) + '%'
    st.dataframe(weight_df, use_container_width=True, hide_index=True)
    
    fig_pie = px.pie(values=weights, names=final_etfs, hole=0.4)
    fig_pie.update_layout(margin=dict(t=0, b=0, l=0, r=0), height=250)
    st.plotly_chart(fig_pie, use_container_width=True)

with col2:
    st.subheader("🔥 ETF 相關性矩陣 (篩選前)")
    fig_corr = px.imshow(corr_matrix.round(2), text_auto=True, aspect="auto", color_continuous_scale='RdBu_r')
    fig_corr.update_layout(margin=dict(t=20, b=0, l=0, r=0), height=350)
    st.plotly_chart(fig_corr, use_container_width=True)

st.divider()

st.subheader("📈 累積報酬率表現對比 (%)")
fig_perf = go.Figure()

# 大盤
fig_perf.add_trace(go.Scatter(x=cum_returns.index, y=cum_returns[market_etf] * 100,
                              mode='lines', name='大盤指數 (0050)', line=dict(color='gray', width=2, dash='dash')))
# 投資組合
fig_perf.add_trace(go.Scatter(x=cum_returns.index, y=cum_returns['投資組合'] * 100,
                              mode='lines', name='您的投資組合', line=dict(color='#e11d48', width=4)))
# 各別 ETF
for sym in final_etfs:
    fig_perf.add_trace(go.Scatter(x=cum_returns.index, y=cum_returns[sym] * 100,
                                  mode='lines', name=sym, line=dict(width=1.5), opacity=0.7))

fig_perf.update_layout(xaxis_title='日期', yaxis_title='累積報酬率 (%)', hovermode='x unified', height=500)
st.plotly_chart(fig_perf, use_container_width=True)

st.subheader("⚖️ 夏普值 (Sharpe Ratio) 比較")
port_annual_return = returns['投資組合'].mean() * 252
port_annual_vol = returns['投資組合'].std() * np.sqrt(252)
port_sharpe = (port_annual_return - risk_free_rate) / port_annual_vol

sharpe_data = {'標的': final_etfs + ['大盤指數', '投資組合'],
               '夏普值': [sharpe_ratios[sym] for sym in final_etfs] + [sharpe_ratios[market_etf], port_sharpe]}
df_sharpe = pd.DataFrame(sharpe_data).sort_values(by='夏普值')
colors = ['#e11d48' if t == '投資組合' else '#3b82f6' if t != '大盤指數' else 'gray' for t in df_sharpe['標的']]

fig_sharpe = go.Figure(go.Bar(x=df_sharpe['夏普值'], y=df_sharpe['標的'], orientation='h', marker_color=colors, text=df_sharpe['夏普值'].round(3), textposition='outside'))
fig_sharpe.update_layout(xaxis_title='夏普值 (越高越好)', height=400)
st.plotly_chart(fig_sharpe, use_container_width=True)
