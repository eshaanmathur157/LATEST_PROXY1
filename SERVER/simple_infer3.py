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
RESULTS_FILE = "inference_results.json"

# --- PATHS ---
MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/discriminator_t3_global_scale.pth"
SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/scalers_t3_combined.pkl"

SEQ_LEN = 3
NUM_FEATURES = 17
HIDDEN_DIM = 64 
THRESHOLD = 0.5 

FEATURE_ORDER = [
    "aggregated_buy_volume_usd", 
    "aggregated_sell_volume_usd", 
    "total_volume_usd",
    "max_liquidity", 
    "min_liquidity", 
    "price_max", 
    "price_min",
    "price_delta", 
    "price_std",
     "buy_price_std", 
     "sell_price_std",
    "number_of_buys", 
    "number_of_sells", 
    "number_of_unique_buyers", 
    "number_of_unique_sellers",
    "buy_perc", 
    "sell_perc"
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
        # REDIS: Key = Pool Address, Value = Base Vault
        standard_map = r_client.hgetall(KEY_PAIR_TO_BASE)
        
        # REVERSE: Key = Base Vault, Value = Pool Address
        # FIX: Added .strip() to handle potential whitespace issues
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
        
        # FIX: Ensure we strip whitespace from DB results
        vault_list = [str(x).strip() for x in df['poolidentifier'].tolist()]
        return vault_list
    except Exception as e:
        print(f"✗ Failed to fetch pool list: {e}")
        return []

def get_pool_data(base_vault):
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        # Get LATEST data, then reverse for chronological order
        query = f"""
            SELECT * FROM pool_master_5min
            WHERE poolIdentifier = '{base_vault}'
            ORDER BY time DESC 
            LIMIT {SEQ_LEN};
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        if len(df) < SEQ_LEN:
            return None
        
        # Reverse: [Newest, Mid, Oldest] -> [Oldest, Mid, Newest]
        df = df.iloc[::-1].reset_index(drop=True)
        return df
    except Exception:
        return None

def apply_saved_scalers(df, fitted_scalers):
    try:
        for col in FEATURE_ORDER:
            if col not in df.columns:
                df[col] = 0.0
        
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
    except Exception as e:
        print(f"⚠️ Scaling Error: {e}")
        return None

def prepare_tensor(scaled_np_array):
    if scaled_np_array is None:
        return None
    tensor = torch.tensor(scaled_np_array, dtype=torch.float32)
    tensor = tensor.unsqueeze(0) 
    return tensor

def load_resources():
    print(f"📂 Loading model from: {MODEL_PATH}")
    
    model = EnhancedDiscriminator(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    
    try:
        # FIX: weights_only=False allows loading full model objects
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
        
        if isinstance(state_dict, dict):
            model.load_state_dict(state_dict)
            print("✅ Loaded Model Weights (State Dict).")
        elif isinstance(state_dict, nn.Module):
            model = state_dict
            print("✅ Loaded Full Model Object.")
        else:
            print("⚠️ Unknown model file format.")
            return None, None
            
        model.eval()
        
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None

    try:
        scalers = joblib.load(SCALER_PATH)
        print(f"✅ Scalers loaded successfully.")
    except Exception as e:
        print(f"✗ Error loading scalers: {e}")
        return None, None

    return model, scalers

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
        print("⛔ Cannot proceed without model and scalers.")
        sys.exit(1)

    print("\n🧪 Running Sanity Check on Model Dimensions...")
    try:
        fake_input = torch.randn(1, SEQ_LEN, NUM_FEATURES) 
        with torch.no_grad():
            _ = model(fake_input)
        print("✅ Sanity Check Passed: Model accepts input shape (1, 3, 17).")
    except Exception as e:
        print(f"⛔ Sanity Check FAILED. The model expects different dimensions than defined.")
        print(f"Error: {e}")
        sys.exit(1)

    print("\n🔍 Fetching list of all Base Vaults from DB...")
    base_vaults = get_all_base_vaults()
    print(f"✅ Found {len(base_vaults)} unique vaults in DB.")

    # --- 🕵️ DEBUGGING BLOCK: CHECK INTERSECTION ---
    redis_vaults_set = set(vault_to_pool_map.keys())
    db_vaults_set = set(base_vaults)
    common_vaults = db_vaults_set.intersection(redis_vaults_set)
    
    print(f"📊 INTERSECTION CHECK:")
    print(f"   - Unique Vaults in Redis Map: {len(redis_vaults_set)}")
    print(f"   - Unique Vaults in Database:  {len(db_vaults_set)}")
    print(f"   - MATCHING VAULTS (Overlap):  {len(common_vaults)}")
    
    if len(common_vaults) == 0:
        print("\n⚠️ CRITICAL WARNING: No vaults in the DB match the vaults in Redis.")
        print("   This means your DB has different Vault IDs than your Redis cache.")
        if base_vaults:
            print(f"   -> Example DB Vault:    '{base_vaults[0]}'")
        if redis_vaults_set:
            print(f"   -> Example Redis Vault: '{list(redis_vaults_set)[0]}'")
        print("   -> Inference will run, but 'Pool Address' will show as UNKNOWN.")
    # ----------------------------------------------

    print("\nStarting inference...\n")
    print("-" * 60)

    stats = { "valid": 0, "skipped": 0, "rug": 0, "safe": 0 }
    safe_pool_addresses = []

    for b_vault in base_vaults:
        if not b_vault: continue

        raw_df = get_pool_data(b_vault)
        
        if raw_df is not None:
            scaled_np = apply_saved_scalers(raw_df, fitted_scalers)
            input_tensor = prepare_tensor(scaled_np)
            
            if input_tensor is not None:
                with torch.no_grad():
                    prediction = model(input_tensor)
                    score = prediction.item()
                
                is_rug_pull = score > THRESHOLD
                
                # LOOKUP POOL ADDRESS
                pool_address = vault_to_pool_map.get(b_vault, None)
                
                # Create a display string even if pool_address is missing
                display_addr = pool_address if pool_address else f"VAULT_ID:{b_vault}"
                
                if is_rug_pull:
                    stats["rug"] += 1
                else:
                    stats["safe"] += 1
                    if pool_address:
                        safe_pool_addresses.append(pool_address)
                
                status_str = "RUG " if is_rug_pull else "SAFE"
                print(f"[{status_str}] {display_addr} | Score: {score:.4f}")
                
                # We save the result even if Pool Address is unknown, so you can debug
                result_json = {
                    "pool_address": display_addr,
                    "vault": b_vault,
                    "status": "RUG_PULL" if is_rug_pull else "SAFE",
                    "confidence_score": round(score, 6),
                }
                
                with open(RESULTS_FILE, "a") as f:
                    f.write(json.dumps(result_json) + "\n")

                if pool_address:
                    stats["valid"] += 1
                else:
                    # Technically processed, but missing metadata
                    stats["skipped"] += 1 
            else:
                pass 
        else:
            pass

    print("-" * 60)
    print(f"✅ Finished.")
    print(f"Full Matches (With Address): {stats['valid']}")
    print(f"Partial Matches (No Address): {stats['skipped']}")
    print("-" * 30)
    print(f"🚨 RUG PULLS DETECTED: {stats['rug']}")
    print(f"🛡️ SAFE POOLS DETECTED: {stats['safe']}")
    
    print("\n" + "=" * 40)
    print("💎 SAFE LIQUIDITY POOL ADDRESSES 💎")
    print("=" * 40)
    if safe_pool_addresses:
        for addr in safe_pool_addresses:
            print(addr)
    else:
        print("(None found)")
    print("=" * 40)