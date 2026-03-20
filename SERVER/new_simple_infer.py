import psycopg2
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import warnings
import sys
import redis
import json
import pickle
import os
import time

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
REDIS_HOST = '20.219.142.19'
REDIS_PORT = 6379
KEY_PAIR_TO_BASE = "PAIR_TO_BASE_VAULT" 
RESULTS_FILE = "inference_results_nolog.json"

# --- PATHS ---
# MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/discriminator_t3_selected_12.pth"
# SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/scalers_t3_selected_12.pkl"
MODEL_PATH = "discriminator_t3,2_selected_7.pth" # Update this to your actual 6m model path
SCALER_PATH = "scalers_t3,2_selected_7.pkl"      # Update this to your actual 6m scaler path



SEQ_LEN = 3
NUM_FEATURES = 14  
HIDDEN_DIM = 64 
THRESHOLD = 0.4  # ✅ UPDATED TO 0.35 AS REQUESTED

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

# 🚨 LOG_COLUMNS REMOVED because Training Code said "(NO LOG TRANSFORM)"

# ==============================================================================
# --- 🧠 MODEL DEFINITION ---
# ==============================================================================
class EnhancedDiscriminator(nn.Module):
    def __init__(self, num_features, hidden_dim, intermediate_dim=64): # Updated to 64 to match training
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
        reverse_map = {str(v).strip(): str(k).strip() for k, v in standard_map.items()}
        print(f"✅ Built reverse map with {len(reverse_map)} entries.")
        return reverse_map
    except Exception as e:
        print(f"⚠️ Failed to build reverse map: {e}")
        return {}

def get_all_base_vaults():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = "SELECT DISTINCT poolIdentifier FROM pool_features_2min;"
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
            SELECT * FROM pool_features_5min
            WHERE poolIdentifier = '{base_vault}'
            ORDER BY interval_unix ASC   
            LIMIT {SEQ_LEN};
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        if len(df) < SEQ_LEN:
            return None
        
        # Already in chronological order - NO NEED TO REVERSE!
        # df = df.iloc[::-1].reset_index(drop=True)  # ← DELETE THIS LINE
        
        return df
    except Exception:
        return None


def apply_saved_scalers(df, fitted_scalers_data):
    """
    Apply the EXACT same preprocessing as training:
    1. Select features in correct order
    2. Handle NaN/Inf
    3. Apply saved scalers
    4. NO LOG TRANSFORM (Matching Training Config)
    """
    try:
        # 1. Select only the columns we need, in the EXACT order defined
        for col in FEATURE_ORDER:
            if col not in df.columns:
                df[col] = 0.0
        
        data_np = df[FEATURE_ORDER].values.astype(np.float32)
        
        # 2. Safety Check for Infinity/NaN
        if not np.all(np.isfinite(data_np)):
            data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)

        # 🚨 LOG TRANSFORM REMOVED HERE TO MATCH TRAINING CODE 🚨
        
        scaled_data = data_np.copy()
        
        # 3. Apply Scalers
        for scaler, indices in fitted_scalers_data:
            scaled_data[:, indices] = scaler.transform(data_np[:, indices])
            
        return scaled_data
    except Exception as e:
        print(f"⚠️ Scaling Error: {e}")
        return None

def prepare_tensor(scaled_np_array):
    if scaled_np_array is None:
        return None
    tensor = torch.tensor(scaled_np_array, dtype=torch.float32)
    tensor = tensor.unsqueeze(0)  # Add batch dimension: (1, 3, 14)
    return tensor

def load_resources():
    print(f"📂 Loading model from: {MODEL_PATH}")
    
    # Initialize model with updated architecture (Hidden=64, Intermediate=64)
    model = EnhancedDiscriminator(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM, intermediate_dim=64)
    
    try:
        # Load weights
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
        model.load_state_dict(state_dict)
        print("✅ Loaded Model Weights.")
        model.eval()
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return None, None

    try:
        print(f"📂 Loading scalers from: {SCALER_PATH}")
        with open(SCALER_PATH, "rb") as f:
            data = pickle.load(f)
            
        # The pickle contains a dict: {'scalers': [...], 'feature_names': [...]}
        scalers_list = data['scalers']
        print(f"✅ Scalers loaded successfully.")
    except Exception as e:
        print(f"✗ Error loading scalers: {e}")
        return None, None

    return model, scalers_list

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

    print("\n🧪 Running Sanity Check...")
    try:
        # Check input shape: (Batch=1, Seq=3, Features=14)
        fake_input = torch.randn(1, SEQ_LEN, NUM_FEATURES) 
        with torch.no_grad():
            _ = model(fake_input)
        print(f"✅ Sanity Check Passed: Model accepts input shape (1, {SEQ_LEN}, {NUM_FEATURES}).")
    except Exception as e:
        print(f"⛔ Sanity Check FAILED. The model expects different dimensions.")
        print(f"Error: {e}")
        sys.exit(1)

    print("\n🔍 Fetching list of all pools from DB...")
    base_vaults = get_all_base_vaults()
    print(f"✅ Found {len(base_vaults)} unique vaults in DB.")

    print("\nStarting inference (No Log Transform, Threshold=0.35)...\n")
    print("=" * 80)
    print(f"{'POOL ADDRESS':<45} {'BASE VAULT':<45} {'SCORE':<10} {'STATUS':<10}")
    print("=" * 80)

    stats = {"valid": 0, "skipped": 0, "rug": 0, "safe": 0}
    safe_pool_addresses = []

    # Clear previous results
    with open(RESULTS_FILE, "w") as f:
        pass

    for i, b_vault in enumerate(base_vaults):
        if not b_vault: 
            continue

        raw_df = get_pool_data(b_vault)
        if raw_df is not None and b_vault == "EHUUqz49WZGHSxraqrxZ9bjQSZBMGWESxS3w8L4weA8f":
            print("\n" + "="*80)
            print(f"🔍 DEBUGGING POOL: {b_vault}")
            print("="*80)
            
            # Check raw data
            print("\n📊 RAW DATA FROM DB:")
            print(raw_df[FEATURE_ORDER])
            
            # Check after scaling
            scaled_np = apply_saved_scalers(raw_df, fitted_scalers)
            print("\n📊 SCALED DATA:")
            print(scaled_np)
            
            # Check tensor
            input_tensor = prepare_tensor(scaled_np)
            print(f"\n📊 TENSOR SHAPE: {input_tensor.shape}")
            print(f"📊 TENSOR VALUES:\n{input_tensor}")
            
            # Now get the score
            with torch.no_grad():
                prediction = model(input_tensor)
                score = prediction.item()
            print(f"\n🎯 SCORE: {score:.6f}")
            print("="*80 + "\n")

        if raw_df is not None:
            # Apply scalers (NO LOG TRANSFORM)
            scaled_np = apply_saved_scalers(raw_df, fitted_scalers)
            input_tensor = prepare_tensor(scaled_np)
            
            if input_tensor is not None:
                with torch.no_grad():
                    prediction = model(input_tensor)
                    score = prediction.item()
                
                is_rug_pull = score > THRESHOLD
                
                pool_address = vault_to_pool_map.get(b_vault, None)
                
                if is_rug_pull:
                    stats["rug"] += 1
                    status = "🔴 RUG"
                else:
                    stats["safe"] += 1
                    status = "🟢 SAFE"
                    if pool_address:
                        safe_pool_addresses.append(pool_address)
                
                # Print to console
                pool_display = pool_address if pool_address else "N/A"
                print(f"{pool_display:<45} {b_vault:<45} {score:<10.6f} {status:<10}")
                
                # Save result
                result_json = {
                    "pool_address": pool_address,
                    "base_vault": b_vault,
                    "status": "RUG" if is_rug_pull else "SAFE",
                    "score": round(score, 6),
                    "timestamp": time.time()
                }
                
                with open(RESULTS_FILE, "a") as f:
                    f.write(json.dumps(result_json) + "\n")

                if pool_address:
                    stats["valid"] += 1
                else:
                    stats["skipped"] += 1 

    print("=" * 80)
    print(f"\n✅ Finished Processing {len(base_vaults)} pools.")
    print(f"\nTotal Processed: {stats['valid'] + stats['skipped']}")
    print("-" * 40)
    print(f"🚨 RUG PULLS DETECTED: {stats['rug']}")
    print(f"🛡️ SAFE POOLS: {stats['safe']}")
    print(f"📊 Pools with Redis Mapping: {stats['valid']}")
    print(f"⚠️ Pools without Redis Mapping: {stats['skipped']}")
    
    print("\n" + "=" * 60)
    print("💎 SAFE LIQUIDITY POOL ADDRESSES (SORTED BY SCORE) 💎")
    print("=" * 60)
    
    if safe_pool_addresses:
        # Read results file and sort safe pools by score
        safe_results = []
        try:
            with open(RESULTS_FILE, "r") as f:
                for line in f:
                    result = json.loads(line)
                    if result["status"] == "SAFE" and result["pool_address"]:
                        safe_results.append(result)
            
            # Sort by score (lower is safer)
            safe_results.sort(key=lambda x: x["score"])
            
            for result in safe_results:
                print(f"{result['pool_address']:<45} Score: {result['score']:.6f}")
        except Exception as e:
            print(f"Error reading results file: {e}")
    else:
        print("(No safe pools found matching Redis keys)")
    
    print("=" * 60)
    print(f"\n💾 Full results saved to: {RESULTS_FILE}")