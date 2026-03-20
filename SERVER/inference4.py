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
REDIS_HOST = '20.193.251.245'
REDIS_PORT = 6379

# HTTP Queue Config
QUEUE_SERVER_URL = "http://20.193.251.245:8080/new_pools"
UI_ENDPOINT = "http://20.193.251.245:8080/confidence_update"
MY_QUEUE_NAME = "inference_queue"

# RisingWave (Postgres) Connection Details
RW_HOST = "127.0.0.1" 
RW_PORT = "4566"
RW_USER = "root"
RW_DB   = "dev"

# --- 🧠 MODEL CONFIGURATION ---
MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/discriminator_t3_selected_51.pth"
SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/scalers_t3_selected_51.pkl"

SEQ_LEN = 3
NUM_FEATURES = 14
HIDDEN_DIM = 64
THRESHOLD = 0.4  # ✅ Updated to 0.4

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
    """Loads the Discriminator model and the List-based scalers."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Loading resources on {device}...")

    # 1. Load Model
    model = EnhancedDiscriminator(NUM_FEATURES, HIDDEN_DIM, intermediate_dim=64).to(device)
    try:
        state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=False)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"✅ Model loaded from {MODEL_PATH}")
    except Exception as e:
        print(f"❌ Failed to load Model: {e}")
        return None, None

    # 2. Load Scalers (Pickle Dict)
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
    """
    Applies the scalers to the DataFrame (NO LOG TRANSFORM).
    """
    try:
        # 1. Ensure all columns exist and are ordered correctly
        for col in FEATURE_ORDER:
            if col not in df.columns:
                df[col] = 0.0
        
        # Select strictly the 14 features
        data_np = df[FEATURE_ORDER].values.astype(np.float32)
        
        # 2. Handle Infinity/NaN
        if not np.all(np.isfinite(data_np)):
            data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)

        # 3. Apply Scalers (NO LOG TRANSFORM)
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
    # Add batch dimension: [1, 3, 14]
    return tensor.unsqueeze(0).to(device)

# ==============================================================================
# --- 🌐 ASYNC FETCHERS ---
# ==============================================================================

async def fetch_pool_data_as_df(base_vault):
    """
    Queries pool_features_5min and fetches FIRST 3 intervals in chronological order.
    """
    conn_str = f"host={RW_HOST} port={RW_PORT} user={RW_USER} dbname={RW_DB}"
    
    # Query for FIRST 3 intervals (ASC order)
    query = f"""
        SELECT * FROM pool_features_5min
        WHERE poolIdentifier = %s
        ORDER BY interval_unix ASC
        LIMIT {SEQ_LEN};
    """
    try:
        async with await psycopg.AsyncConnection.connect(conn_str) as aconn:
            async with aconn.cursor() as cur:
                await cur.execute(query, (base_vault,))
                rows = await cur.fetchall()
                
                if not rows: 
                    return None
                
                # Get column names dynamically from the cursor
                col_names = [desc.name for desc in cur.description]
                df = pd.DataFrame(rows, columns=col_names)
                
                # ✅ Data is already in chronological order (ASC) - NO REVERSE NEEDED
                return df
    except Exception as e:
        print(f"[DB Error] {e}")
        return None

async def fetch_raydium_metadata(session, pool_addr):
    """Fetches token metadata (Symbols, Images) for UI display."""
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

# ==============================================================================
# --- ⚙️ WORKER LOGIC ---
# ==============================================================================

async def process_pool_lifecycle(pool_data, http_session, resources):
    """
    Lifecycle: Redis -> Wait -> DB(MV) -> Model -> UI
    """
    model, scalers = resources
    
    pool_addr = pool_data.get('pool_address')
    base_vault = pool_data.get('base_vault')
    quote_vault = pool_data.get('quote_vault')
    
    if not base_vault or not pool_addr:
        print(f"⚠️ Missing info for {pool_addr}")
        return

    print(f"⏳ [Timer Started] Pool: {pool_addr} (Waiting 15 mins for data accumulation...)")
    
    # 1. Update Redis (Mapping)
    try:
        async with redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True) as r:
            pipe = r.pipeline()
            pipe.hset(KEY_PAIR_TO_BASE, pool_addr, base_vault)
            if quote_vault: 
                pipe.hset(KEY_PAIR_TO_QUOTE, pool_addr, quote_vault)
            await pipe.execute()
    except Exception as e:
        print(f"❌ [Redis Error] {e}")

    # 2. Wait for 5-min buckets to populate (15 mins = 3 buckets)
    await asyncio.sleep(15 * 60) 
    print(f"🔄 [Processing] Pool: {pool_addr}")
    
    # 3. Fetch Data from MV (FIRST 3 intervals)
    raw_df = await fetch_pool_data_as_df(base_vault)
    
    if raw_df is None or len(raw_df) < SEQ_LEN:
        print(f"⚠️ [Data Insufficient] {pool_addr} (Rows: {len(raw_df) if raw_df is not None else 0})")
        return

    # 4. Inference
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Apply Scalers (NO LOG TRANSFORM)
        scaled_data = apply_saved_scalers(raw_df, scalers)
        input_tensor = prepare_tensor(scaled_data, device)
        
        # Run Model
        with torch.no_grad():
            raw_score = model(input_tensor).item()
        
        # Decision (Threshold = 0.4)
        is_rug = raw_score > THRESHOLD
        status_str = "🔴 RUG" if is_rug else "🟢 SAFE"
        
        print(f"   -> Result: {status_str} | Score: {raw_score:.4f} | Threshold: {THRESHOLD}")

        # 5. Post to UI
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
                    if resp.status == 200: 
                        print(f"✅ [UI Post Success] {pool_addr}")
                    else:
                        print(f"⚠️ [UI Post Failed] Status: {resp.status}")
            except Exception as e:
                print(f"⚠️ [UI Post Error] {e}")

    except Exception as e:
        print(f"❌ [Inference Error] {e}")

# ==============================================================================
# --- 🚀 MAIN POLLER ---
# ==============================================================================

async def main_poller():
    print(f"🚀 Inference Service Started")
    print(f"   Model: {MODEL_PATH}")
    print(f"   Scaler: {SCALER_PATH}")
    print(f"   Threshold: {THRESHOLD}")
    print(f"   Sequence Length: {SEQ_LEN} (FIRST 3 intervals)")
    print(f"   DB Host: {RW_HOST}")
    print(f"   NO LOG TRANSFORM - Raw scaling only")
    
    # Load Resources Once
    resources = load_resources()
    if resources[0] is None:
        print("🚨 Critical: Model failed to load. Exiting.")
        return

    async with aiohttp.ClientSession() as session:
        while True:
            try:
                # Poll Queue for new pools
                headers = {"X-Machine-Name": MY_QUEUE_NAME}
                async with session.get(QUEUE_SERVER_URL, headers=headers, timeout=5) as resp:
                    if resp.status == 200:
                        pools = await resp.json()
                        if pools:
                            print(f"📩 [Queue] Received {len(pools)} new pools.")
                            for pool in pools:
                                # Fire and forget task
                                asyncio.create_task(process_pool_lifecycle(pool, session, resources))
                    else:
                        # If queue is empty or error, just wait
                        pass

                await asyncio.sleep(1)
                
            except Exception as e:
                print(f"❌ [Poller Error] {e}")
                await asyncio.sleep(5)

if __name__ == "__main__":
    try:
        asyncio.run(main_poller())
    except KeyboardInterrupt:
        print("\n→ Shutting down...")