import asyncio
import json
import time
import aiohttp
import redis.asyncio as redis
import psycopg
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import pickle
import warnings
import sys

# Suppress warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# --- ⚙️ CONFIGURATION ---
# ==============================================================================
REDIS_HOST = '20.219.142.19'
REDIS_PORT = 6379

# HTTP Queue Config
QUEUE_SERVER_URL = "http://20.219.142.19:8080/new_pools"
UI_ENDPOINT = "http://20.219.142.19:8080/confidence_update"
MY_QUEUE_NAME = "inference_1min"

# RisingWave (Postgres) Connection Details
RW_HOST = "127.0.0.1" 
RW_PORT = "4566"
RW_USER = "root"
RW_DB   = "dev"

# --- 🧠 MODEL CONFIGURATION (6 MIN) ---
MODEL_PATH = "discriminator_t3,2_selected_6.pth" # Update this to your actual 6m model path
SCALER_PATH = "scalers_t3,2_selected_6.pkl"      # Update this to your actual 6m scaler path

# ✅ 6 minutes = 3 sequences of 2-minute data
SEQ_LEN = 3  
NUM_FEATURES = 14
HIDDEN_DIM = 64
THRESHOLD = 0.4  

# --- REDIS KEYS ---
KEY_PAIR_TO_BASE = "PAIR_TO_BASE_VAULT"
KEY_PAIR_TO_QUOTE = "PAIR_TO_QUOTE_VAULT"

# --- 🎯 FEATURE ORDER (MUST MATCH TRAINING EXACTLY) ---
FEATURE_ORDER = [
    "aggregated_buy_volume_usd",
    "aggregated_sell_volume_usd",
    "total_volume_usd",
    "max_liquidity",
    "min_liquidity",
    "price_max",
    "price_min",
    "price_std",
    "number_of_buys",
    "number_of_sells",
    "unique_buyers",
    "unique_sellers",
    "buy_perc",
    "sell_perc"
]

# --- 💰 SIMULATION TRACKING VARIABLES ---
SIM_INVESTMENT = 10.0
LIQUIDITY_MIN_THRESHOLD = 5000.0

# Separated Priority Fees from Slippage
SLIPPAGE = 0.025  # 2.5% price impact slippage on entry and exit
PRIORITY_FEE_USD = 0.05  # Flat $0.05 Solana network fee per trade

sim_stats = {
    "total_pools_checked": 0,
    "total_pools_bought": 0,
    "total_invested": 0.0,
    "portfolio_value_safe_holds": 0.0,
    "money_recovered_from_rugs": 0.0
}

# ==============================================================================
# --- 🧠 MODEL DEFINITIONS ---
# ==============================================================================

class EnhancedDiscriminator(nn.Module):
    def __init__(self, num_features, hidden_dim, intermediate_dim=64):
        super(EnhancedDiscriminator, self).__init__()
        self.lstm = nn.LSTM(num_features, hidden_dim, num_layers=3, batch_first=True, dropout=0.3)
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, intermediate_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.4),
            nn.Linear(intermediate_dim, 16),
            nn.LeakyReLU(0.2),
            nn.Linear(16, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        last_hidden_state = h_n[-1]
        avg_pooled_states = torch.mean(lstm_out, dim=1)
        combined_features = torch.cat((last_hidden_state, avg_pooled_states), dim=1)
        out = self.classification_head(combined_features)
        score = self.sigmoid(out)
        return score

# ==============================================================================
# --- 🛠️ HELPER FUNCTIONS ---
# ==============================================================================

def load_resources():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Loading resources on {device}...")

    model = EnhancedDiscriminator(NUM_FEATURES, HIDDEN_DIM, intermediate_dim=64).to(device)
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"✅ Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Failed to load Model: {e}")
        return None, None

    scalers_list = None
    try:
        with open(SCALER_PATH, "rb") as f:
            data = pickle.load(f)
            scalers_list = data['scalers']
        print(f"✅ Scalers loaded from {SCALER_PATH} ({len(scalers_list)} steps)")
    except Exception as e:
        print(f"❌ Failed to load Scalers: {e}")
        return None, None

    return model, scalers_list

def apply_saved_scalers(df, scalers_data):
    try:
        for col in FEATURE_ORDER:
            if col not in df.columns:
                df[col] = 0.0
        
        data_np = df[FEATURE_ORDER].values.astype(np.float32)
        
        if not np.all(np.isfinite(data_np)):
            data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)

        scaled_data = data_np.copy()
        for scaler, indices in scalers_data:
            scaled_data[:, indices] = scaler.transform(data_np[:, indices])
            
        return scaled_data
    except Exception as e:
        print(f"⚠️ Scaling Error: {e}")
        return None

def prepare_tensor(data_np, device):
    if data_np is None: 
        return None
    tensor = torch.tensor(data_np, dtype=torch.float32)
    return tensor.unsqueeze(0).to(device)

# ==============================================================================
# --- 🌐 ASYNC FETCHERS & SIMULATION CHECKS ---
# ==============================================================================

async def fetch_pool_data_as_df(base_vault):
    conn_str = f"host={RW_HOST} port={RW_PORT} user={RW_USER} dbname={RW_DB}"
    # ✅ Updated to query the 2-minute table
    query = f"""
        SELECT * FROM pool_features_2min
        WHERE poolIdentifier = %s
        ORDER BY interval_unix ASC
        LIMIT {SEQ_LEN};
    """
    try:
        async with await psycopg.AsyncConnection.connect(conn_str) as aconn:
            async with aconn.cursor() as cur:
                await cur.execute(query, (base_vault,))
                rows = await cur.fetchall()
                if not rows: return None
                col_names = [desc.name for desc in cur.description]
                return pd.DataFrame(rows, columns=col_names)
    except Exception as e:
        print(f"[DB Error] {e}")
        return None

async def fetch_raydium_metadata(session, pool_addr):
    url = f"https://api-v3.raydium.io/pools/key/ids?ids={pool_addr}"
    try:
        async with session.get(url, timeout=5) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data.get("success") and data.get("data"):
                    p = data["data"][0]
                    return {
                        "base_symbol": p.get("mintB", {}).get("symbol"),
                        "base_logo": p.get("mintB", {}).get("logoURI"),
                        "quote_symbol": p.get("mintA", {}).get("symbol"),
                        "pool_address": pool_addr
                    }
    except Exception:
        pass
    return None

async def check_t0_buy_conditions(session, pool_addr, base_mint):
    """Checks Liq > 5k and Rugcheck for Freeze Authority."""
    dex_url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{pool_addr}"
    rugcheck_url = f"https://api.rugcheck.xyz/v1/tokens/{base_mint}/report"
    
    liq_usd = 0.0
    price_usd = 0.0
    
    # 1. Check Liquidity
    try:
        async with session.get(dex_url, timeout=5) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data.get("pairs") and len(data["pairs"]) > 0:
                    pair_data = data["pairs"][0]
                    liq_usd = pair_data.get("liquidity", {}).get("usd", 0)
                    price_usd = float(pair_data.get("priceUsd", 0))
    except Exception:
        return False, "DexScreener API Failed", None
        
    if liq_usd < LIQUIDITY_MIN_THRESHOLD:
        return False, f"Low Liquidity: ${liq_usd:,.0f}", None
    if price_usd <= 0:
        return False, "Invalid Price", None

    # 2. Check Rugcheck for Freeze
    try:
        async with session.get(rugcheck_url, timeout=5) as resp:
            if resp.status == 200:
                data = await resp.json()
                risks = data.get("risks", [])
                for risk in risks:
                    if risk.get("name") == "Freeze Authority still enabled":
                        return False, "Freeze Authority Enabled", None
    except Exception:
        return False, "Rugcheck API Failed", None

    # 3. Simulate Buy with updated Slippage & Network Fees
    buy_power = (SIM_INVESTMENT - PRIORITY_FEE_USD) * (1 - SLIPPAGE)
    tokens_bought = buy_power / price_usd
    
    buy_data = {
        "buy_price": price_usd,
        "tokens_held": tokens_bought,
        "liq_usd": liq_usd
    }
    return True, "Passed", buy_data

# ✅ Renamed function to reflect 6-minute check
async def check_t6_sell_value(session, pool_addr, tokens_held):
    """Checks current value of holding at T+6 mins."""
    dex_url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{pool_addr}"
    current_liq = 0.0
    current_price = 0.0
    
    try:
        async with session.get(dex_url, timeout=5) as resp:
            if resp.status == 200:
                data = await resp.json()
                if data.get("pairs") and len(data["pairs"]) > 0:
                    pair_data = data["pairs"][0]
                    current_liq = pair_data.get("liquidity", {}).get("usd", 0)
                    current_price = float(pair_data.get("priceUsd", 0))
    except Exception:
        return 0.0, "API Error"
        
    print(f"Current price is {current_price}")
    
    # If liquidity is dead, we can't sell. Avoid doing negative math on a $0 exit.
    if current_liq < 100:
        return 0.0, "Hard Rug (No Liquidity)"
        
    # Simulate Sell with Slippage & Priority Fees
    raw_value = tokens_held * current_price
    net_value = (raw_value * (1 - SLIPPAGE)) - PRIORITY_FEE_USD
    
    # Ensure net value doesn't go negative if the token crashed hard and couldn't cover the $0.05 fee
    return max(0.0, net_value), "Liquid"

# ==============================================================================
# --- ⚙️ WORKER LOGIC ---
# ==============================================================================

async def process_pool_lifecycle(pool_data, http_session, resources):
    model, scalers = resources
    
    pool_addr = pool_data.get('pool_address')
    base_mint = pool_data.get('base_mint')
    base_vault = pool_data.get('base_vault')
    quote_vault = pool_data.get('quote_vault')
    
    if not base_vault or not pool_addr or not base_mint:
        return

    sim_stats["total_pools_checked"] += 1

    # --- T=0: INITIAL BUY CHECK ---
    passed, reason, buy_data = await check_t0_buy_conditions(http_session, pool_addr, base_mint)
    if not passed:
        print(f"⏭️ [Skip] {pool_addr[:8]}... | {reason}")
        return
        
    sim_stats["total_pools_bought"] += 1
    sim_stats["total_invested"] += SIM_INVESTMENT
    
    print(f"🟢 [BUY] {pool_addr}... | Liq: ${buy_data['liq_usd']:,.0f} | Price: ${buy_data['buy_price']:.6f} | Bought: {buy_data['tokens_held']:.2f} tokens")

    # Update Redis
    try:
        async with redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True) as r:
            pipe = r.pipeline()
            pipe.hset(KEY_PAIR_TO_BASE, pool_addr, base_vault)
            if quote_vault: 
                pipe.hset(KEY_PAIR_TO_QUOTE, pool_addr, quote_vault)
            await pipe.execute()
    except Exception as e:
        print(f"❌ [Redis Error] {e}")

    # ✅ Wait exactly 6 mins
    await asyncio.sleep(6 * 60) 
    
    # --- T+6: INFERENCE ---
    raw_df = await fetch_pool_data_as_df(base_vault)
    if raw_df is None or len(raw_df) < SEQ_LEN:
        print(f"⚠️ [Data Insufficient] {pool_addr[:8]}... (Rows: {len(raw_df) if raw_df is not None else 0})")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_rug = False
    
    try:
        scaled_data = apply_saved_scalers(raw_df, scalers)
        input_tensor = prepare_tensor(scaled_data, device)
        
        with torch.no_grad():
            raw_score = model(input_tensor).item()
        
        is_rug = raw_score > THRESHOLD
        pred_status = "🔴 RUG" if is_rug else "🟢 SAFE"
        
        # --- T+6: EVALUATE PORTFOLIO ---
        # ✅ Call updated T+6 check function
        current_value, sell_status = await check_t6_sell_value(http_session, pool_addr, buy_data['tokens_held'])
        
        trade_result_str = ""
        if is_rug:
            # Model says RUG -> We simulate an immediate sell
            sim_stats["money_recovered_from_rugs"] += current_value
            net_pnl = current_value - SIM_INVESTMENT
            trade_result_str = f"Model triggered SELL. Recovered ${current_value:.2f} (Net: ${net_pnl:+.2f})"
        else:
            # Model says SAFE -> We hold
            sim_stats["portfolio_value_safe_holds"] += current_value
            net_pnl = current_value - SIM_INVESTMENT
            trade_result_str = f"Model triggered HOLD. Current Value ${current_value:.2f} (Net: ${net_pnl:+.2f})"

        # --- 🖨️ DETAILED REPORT ---
        print("\n" + "="*50)
        # ✅ Updated report header
        print(f"📊 6-MIN EVALUATION: {pool_addr}")
        print("-" * 50)
        print(f"Prediction    : {pred_status} (Score: {raw_score:.4f})")
        print(f"Market Status : {sell_status}")
        print(f"Action Taken  : {trade_result_str}")
        print("-" * 50)
        print(f"📈 STRATEGY FINANCIALS (Total Invested: ${sim_stats['total_invested']:,.2f})")
        print(f"Pools Bought  : {sim_stats['total_pools_bought']} / {sim_stats['total_pools_checked']} checked")
        print(f"Hold Value    : ${sim_stats['portfolio_value_safe_holds']:,.2f}")
        print(f"Saved/Sold    : ${sim_stats['money_recovered_from_rugs']:,.2f}")
        total_current_cash = sim_stats['portfolio_value_safe_holds'] + sim_stats['money_recovered_from_rugs']
        net_overall = total_current_cash - sim_stats['total_invested']
        print(f"Overall Net   : ${net_overall:+,.2f}")
        print("="*50 + "\n")

        # Post to UI
        metadata = await fetch_raydium_metadata(http_session, pool_addr)
        if metadata:
            payload = {
                "pool_address": pool_addr,
                "confidence_score": round(raw_score, 6),
                "status": "RUG" if is_rug else "SAFE",
                "metadata": metadata
            }
            try:
                async with http_session.post(UI_ENDPOINT, json=payload, timeout=5) as resp:
                    pass
            except Exception:
                pass

    except Exception as e:
        print(f"❌ [Inference Error] {e}")

# ==============================================================================
# --- 🚀 MAIN POLLER ---
# ==============================================================================

async def main_poller():
    # ✅ Updated startup log
    print(f"🚀 Inference Service & Simulation Started (6-MIN INTERVAL)")
    print(f"   Simulated Trade: ${SIM_INVESTMENT} | Slippage: {SLIPPAGE*100}% | Priority Fee: ${PRIORITY_FEE_USD}")
    
    resources = load_resources()
    if resources[0] is None:
        print("🚨 Critical: Model failed to load. Exiting.")
        return

    async with aiohttp.ClientSession() as session:
        while True:
            try:
                headers = {"X-Machine-Name": MY_QUEUE_NAME}
                async with session.get(QUEUE_SERVER_URL, headers=headers, timeout=5) as resp:
                    if resp.status == 200:
                        pools = await resp.json()
                        if pools:
                            for pool in pools:
                                asyncio.create_task(process_pool_lifecycle(pool, session, resources))
                await asyncio.sleep(1)
            except Exception as e:
                print(f"❌ [Poller Error] {e}")
                await asyncio.sleep(5)

if __name__ == "__main__":
    try:
        asyncio.run(main_poller())
    except KeyboardInterrupt:
        print("\n→ Shutting down...")