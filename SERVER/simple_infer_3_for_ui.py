import psycopg2
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import warnings
import sys
import redis
import requests
import json
import time
import joblib 

# Suppress warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# --- ⚙️ CONFIGURATION ---
# ==============================================================================
DB_CONFIG = {
    "host": "localhost",
    "port": "4566",
    "user": "root",
    "dbname": "dev"
}
REDIS_HOST = '20.193.251.245'
REDIS_PORT = 6379
KEY_PAIR_TO_BASE = "PAIR_TO_BASE_VAULT" 
OUTPUT_FILE = "pool_info.json"  # <--- NEW OUTPUT FILE

# --- PATHS ---
MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/discriminator_t3_global_scale.pth"
SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/scalers_t3_combined.pkl"

SEQ_LEN = 3
NUM_FEATURES = 17
HIDDEN_DIM = 64 
THRESHOLD = 0.5 

FEATURE_ORDER = [
    "aggregated_buy_volume_usd", "aggregated_sell_volume_usd", "total_volume_usd",
    "max_liquidity", "min_liquidity", "price_max", "price_min",
    "price_delta", "price_std", "buy_price_std", "sell_price_std",
    "number_of_buys", "number_of_sells", "number_of_unique_buyers", 
    "number_of_unique_sellers", "buy_perc", "sell_perc"
]

# ==============================================================================
# --- 🧠 MODEL DEFINITION ---
# ==============================================================================
class EnhancedDiscriminator(nn.Module):
    def __init__(self, num_features, hidden_dim, intermediate_dim=32):
        super(EnhancedDiscriminator, self).__init__()
        self.lstm = nn.LSTM(num_features, hidden_dim, num_layers=2, batch_first=True, dropout=0.25)
        self.classification_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, intermediate_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(intermediate_dim, 1)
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

def get_redis_client():
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        r.ping()
        return r
    except Exception as e:
        print(f"✗ Failed to connect to Redis: {e}")
        return None 

def build_reverse_map(r_client):
    if r_client is None: return {}
    try:
        standard_map = r_client.hgetall(KEY_PAIR_TO_BASE)
        # REVERSE: Key = Base Vault, Value = Pool Address
        reverse_map = {str(v).strip(): str(k).strip() for k, v in standard_map.items()}
        print(f"✅ Built reverse map with {len(reverse_map)} entries.")
        return reverse_map
    except Exception as e:
        print(f"⚠️ Failed to build reverse map: {e}")
        return {}

def get_all_base_vaults():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = "SELECT DISTINCT poolIdentifier FROM pool_master_5min;"
        df = pd.read_sql(query, conn)
        conn.close()
        vault_list = [str(x).strip() for x in df['poolidentifier'].tolist()]
        return vault_list
    except Exception as e:
        print(f"✗ Failed to fetch pool list: {e}")
        return []

def get_pool_data(base_vault):
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = f"""
            SELECT * FROM pool_master_5min
            WHERE poolIdentifier = '{base_vault}'
            ORDER BY time DESC 
            LIMIT {SEQ_LEN};
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        if len(df) < SEQ_LEN: return None
        df = df.iloc[::-1].reset_index(drop=True)
        return df
    except Exception:
        return None

def apply_saved_scalers(df, fitted_scalers):
    try:
        for col in FEATURE_ORDER:
            if col not in df.columns: df[col] = 0.0
        data_np = df[FEATURE_ORDER].values.astype(np.float32)
        if not np.all(np.isfinite(data_np)):
            data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)
        scaled_data = data_np.copy()
        if isinstance(fitted_scalers, list):
            for scaler, indices in fitted_scalers:
                scaled_data[:, indices] = scaler.transform(data_np[:, indices])
        else:
            scaled_data = fitted_scalers.transform(data_np)
        return scaled_data
    except Exception:
        return None

def prepare_tensor(scaled_np_array):
    if scaled_np_array is None: return None
    tensor = torch.tensor(scaled_np_array, dtype=torch.float32)
    return tensor.unsqueeze(0) 

def load_resources():
    print(f"📂 Loading model from: {MODEL_PATH}")
    model = EnhancedDiscriminator(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    try:
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
        if isinstance(state_dict, dict): model.load_state_dict(state_dict)
        elif isinstance(state_dict, nn.Module): model = state_dict
        model.eval()
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None
    try:
        scalers = joblib.load(SCALER_PATH)
    except Exception as e:
        print(f"✗ Error loading scalers: {e}")
        return None, None
    return model, scalers

# ==============================================================================
# --- 🌐 NEW API FETCHING FUNCTION ---
# ==============================================================================
def fetch_raydium_info(pool_addr):
    """
    Fetches detailed pool metadata from Raydium API v3.
    """
    url = f"https://api-v3.raydium.io/pools/key/ids?ids={pool_addr}"
    
    # Default 'Empty' structure if API fails
    default_info = {
        "mintA": {"address": "Unknown", "symbol": "N/A", "name": "Unknown", "logoURI": None},
        "mintB": {"address": "Unknown", "symbol": "N/A", "name": "Unknown", "logoURI": None},
        "vault": {"A": "Unknown", "B": "Unknown"}
    }
    
    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            json_data = response.json()
            if json_data.get("success") and json_data.get("data"):
                data_item = json_data["data"][0]
                
                # Extract needed fields safely
                return {
                    "mintA": data_item.get("mintA", default_info["mintA"]),
                    "mintB": data_item.get("mintB", default_info["mintB"]),
                    "vault": data_item.get("vault", default_info["vault"])
                }
    except Exception as e:
        print(f"   ⚠️ API Error for {pool_addr}: {e}")
    
    return default_info

# ==============================================================================
# --- 🚀 MAIN EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    
    print("⏳ Connecting to Redis...")
    r = get_redis_client()
    vault_to_pool_map = build_reverse_map(r)

    print("⏳ Loading Resources...")
    model, fitted_scalers = load_resources()
    
    if not model or not fitted_scalers:
        sys.exit(1)

    print("\n🔍 Fetching list of all Base Vaults from DB...")
    base_vaults = get_all_base_vaults()
    print(f"✅ Found {len(base_vaults)} unique vaults in DB.")

    print("\nStarting inference & enrichment...\n")
    print("-" * 60)

    final_results_list = [] # This will hold our list of lists
    stats = { "valid": 0, "skipped": 0, "rug": 0, "safe": 0 }

    for i, b_vault in enumerate(base_vaults):
        if not b_vault: continue

        # Progress Indicator every 10 items
        if i % 10 == 0:
            print(f"   ... processed {i}/{len(base_vaults)} pools ...")

        raw_df = get_pool_data(b_vault)
        
        if raw_df is not None:
            scaled_np = apply_saved_scalers(raw_df, fitted_scalers)
            input_tensor = prepare_tensor(scaled_np)
            
            if input_tensor is not None:
                with torch.no_grad():
                    prediction = model(input_tensor)
                    score = prediction.item()
                
                is_rug_pull = score > THRESHOLD
                status_text = "RUG PULL DETECTED" if is_rug_pull else "Safe"
                
                if is_rug_pull: stats["rug"] += 1
                else: stats["safe"] += 1

                # 1. Get Pool Address from Redis Map
                pool_address = vault_to_pool_map.get(b_vault, None)
                
                if pool_address:
                    stats["valid"] += 1
                    
                    # 2. 🌐 CALL RAYDIUM API
                    ray_data = fetch_raydium_info(pool_address)
                    
                    # 3. Construct the Rich JSON Object
                    pool_obj = {
                        "pool_address": pool_address,
                        "base_mint": ray_data["mintB"]["address"],
                        "quote_mint": ray_data["mintA"]["address"],
                        "base_vault": ray_data["vault"]["B"],
                        "quote_vault": ray_data["vault"]["A"],
                        "base_name": ray_data["mintB"]["name"],
                        "quote_name": ray_data["mintA"]["name"],
                        "base_symbol": ray_data["mintB"]["symbol"],
                        "quote_symbol": ray_data["mintA"]["symbol"],
                        "image_url": ray_data["mintB"]["logoURI"],
                        "quote_image_url": ray_data["mintA"]["logoURI"],
                        "liquidity_usd": "N/A", # Not provided in this specific API endpoint explicitly as total liq USD, usually calculated
                        "social_handle": "Info not found",
                        "solscan_link": f"https://solscan.io/account/{pool_address}",
                        "status": status_text,
                        "confidence_score": round(score, 6)
                    }

                    # Add to master list: [Address, Object]
                    final_results_list.append([pool_address, pool_obj])

                    # Print short log
                    print(f"[{status_text[:4]}] {pool_address} | {ray_data['mintA']['symbol']}/{ray_data['mintB']['symbol']}")

                    # Sleep to be nice to the API
                    time.sleep(0.15) 

                else:
                    stats["skipped"] += 1
                    # Optional: Add incomplete data if you want, but usually better to skip for this specific output format
            else:
                pass 
        else:
            pass

    # --- 💾 DUMP RESULTS TO JSON ---
    print("-" * 60)
    print(f"💾 Saving {len(final_results_list)} enriched records to {OUTPUT_FILE}...")
    
    with open(OUTPUT_FILE, "w", encoding='utf-8') as f:
        json.dump(final_results_list, f, indent=2, ensure_ascii=False)

    print("-" * 60)
    print(f"✅ Finished.")
    print(f"Valid Pools Enriched: {stats['valid']}")
    print(f"Skipped (No Address): {stats['skipped']}")
    print(f"🚨 RUGS: {stats['rug']} | 🛡️ SAFE: {stats['safe']}")