import psycopg2
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import warnings
import sys
import redis
import json
import time
import pickle # <<< CHANGED: joblib -> pickle for the new dictionary format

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
MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/MODELS/discriminator_3_trial19.pt"
# This file now contains a dictionary: {'scalers': [...], 'features': [...]}
SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/MODELS/scalers_3_trial19.pkl"

SEQ_LEN = 3
HIDDEN_DIM = 64 
THRESHOLD = 0.5 

# --- 🎯 FEATURE SELECTION ---
# You can comment out lines here. 
# NOTE: This list MUST match what the model was trained on.
# If the .pkl file contains a feature list, the script will prefer that one 
# to ensure the model doesn't crash.
SELECTED_FEATURES = [
    #  "price_std",
   #  "buy_price_std",
    # "sell_price_std",
    # "aggregated_buy_volume_usd",
    # "aggregated_sell_volume_usd",
   "total_volume_usd",
    "max_liquidity",
    "min_liquidity",
    "number_of_buys",
    "number_of_sells",
    "unique_buyers",
    "unique_sellers",
     "price_delta",
    # "buy_perc",
    # "sell_perc",
      "price_max",
     "price_min",
    # "buy_sell_ratio"
]

# Calculate automatically, but will be overwritten by model file if available
NUM_FEATURES = len(SELECTED_FEATURES)
print(NUM_FEATURES)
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
        return [str(x).strip() for x in df['poolidentifier'].tolist()]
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
        
        # Reverse: [Newest...Oldest] -> [Oldest...Newest]
        df = df.iloc[::-1].reset_index(drop=True)
        return df
    except Exception:
        return None

def apply_saved_scalers(df, scaler_data):
    """
    Handles both legacy scalers and the new dict-based format.
    """
    try:
        # 1. Determine which feature list to use
        features_to_use = SELECTED_FEATURES
        
        # New Format: scaler_data is a dict with 'scalers' and 'features'
        if isinstance(scaler_data, dict) and "features" in scaler_data:
            features_to_use = scaler_data["features"]
            scalers_list = scaler_data["scalers"]
        # Legacy Format: scaler_data is just the scaler object
        else:
            scalers_list = scaler_data

        # 2. Ensure DataFrame has the columns (Pad with 0 if missing)
        for col in features_to_use:
            if col not in df.columns:
                df[col] = 0.0
        
        # 3. Create Numpy Array in the correct order
        data_np = df[features_to_use].values.astype(np.float32)
        
        # 4. Handle NaNs
        if not np.all(np.isfinite(data_np)):
            data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)

        scaled_data = data_np.copy()
        
        # 5. Apply Scalers
        # New Format: List of (scaler, indices) tuples
        if isinstance(scalers_list, list):
            for scaler, indices in scalers_list:
                # We must ensure indices match the subset we just created
                # The training code saved indices relative to the 'features_to_use' list
                scaled_data[:, indices] = scaler.transform(data_np[:, indices])
        # Legacy Format: Single object
        else:
            scaled_data = scalers_list.transform(data_np)
            
        return scaled_data
    except Exception as e:
        print(f"⚠️ Scaling Error: {e}")
        return None

def prepare_tensor(scaled_np_array):
    if scaled_np_array is None: return None
    tensor = torch.tensor(scaled_np_array, dtype=torch.float32)
    tensor = tensor.unsqueeze(0) 
    return tensor

def load_resources():
    print(f"📂 Loading model from: {MODEL_PATH}")
    
    # ---------------------------------------------------------
    # 1. LOAD SCALERS (Robust Method: Pickle -> Joblib Fallback)
    # ---------------------------------------------------------
    scaler_data = None
    try:
        # Try loading as a standard Pickle (New Format)
        with open(SCALER_PATH, "rb") as f:
            scaler_data = pickle.load(f)
        print("✅ Scalers loaded via Pickle.")

    except Exception as e_pickle:
        print(f"⚠️ Pickle load failed ({e_pickle}), trying Joblib...")
        try:
            # Fallback: Try loading as Joblib (Old/Legacy Format)
            import joblib
            scaler_data = joblib.load(SCALER_PATH)
            print("✅ Scalers loaded via Joblib.")
        except Exception as e_joblib:
            print(f"❌ FATAL: Could not load scalers with Pickle or Joblib.")
            print(f"   Pickle Error: {e_pickle}")
            print(f"   Joblib Error: {e_joblib}")
            return None, None

    # Handle the loaded data (Dict vs List)
    if isinstance(scaler_data, dict) and "features" in scaler_data:
        loaded_features = scaler_data["features"]
        print(f"✅ Detected NEW scaler format with {len(loaded_features)} features.")
        
        # --- AUTO-UPDATE CONFIG ---
        global NUM_FEATURES, SELECTED_FEATURES
        NUM_FEATURES = len(loaded_features)
        SELECTED_FEATURES = loaded_features
        print(f"⚙️  Automatically updated NUM_FEATURES to {NUM_FEATURES}")
    else:
        print("⚠️ Detected LEGACY scaler format (List/Object). Using manual configuration.")

    # ---------------------------------------------------------
    # 2. LOAD MODEL
    # ---------------------------------------------------------
    model = EnhancedDiscriminator(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    
    try:
        # weights_only=False handles full model objects if needed
        state_dict = torch.load(MODEL_PATH, map_location=torch.device('cpu'), weights_only=False)
        
        if isinstance(state_dict, dict):
            model.load_state_dict(state_dict)
        elif isinstance(state_dict, nn.Module):
            model = state_dict
        else:
            print("❌ Unknown model format.")
            return None, None
            
        model.eval()
        print("✅ Model loaded successfully.")
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None

    return model, scaler_data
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
        # Create fake input based on DYNAMIC num_features
        fake_input = torch.randn(1, SEQ_LEN, NUM_FEATURES) 
        with torch.no_grad():
            _ = model(fake_input)
        print(f"✅ Sanity Check Passed: Model accepts shape (1, {SEQ_LEN}, {NUM_FEATURES}).")
    except Exception as e:
        print(f"⛔ Sanity Check FAILED. Dimensions mismatch!")
        print(f"   Model expects: {NUM_FEATURES} features")
        print(f"   Error: {e}")
        sys.exit(1)

    print("\n🔍 Fetching list of all Base Vaults from DB...")
    base_vaults = get_all_base_vaults()
    print(f"✅ Found {len(base_vaults)} unique vaults in DB.")

    print("\nStarting inference...\n")
    print("-" * 60)

    stats = { "valid": 0, "skipped": 0, "rug": 0, "safe": 0 }
    safe_pool_addresses = []

    for b_vault in base_vaults:
        if not b_vault: continue

        raw_df = get_pool_data(b_vault)
        
        if raw_df is not None:
            # This function now intelligently handles feature columns
            scaled_np = apply_saved_scalers(raw_df, fitted_scalers)
            input_tensor = prepare_tensor(scaled_np)
            
            if input_tensor is not None:
                with torch.no_grad():
                    prediction = model(input_tensor)
                    score = prediction.item()
                
                is_rug_pull = score > THRESHOLD
                
                pool_address = vault_to_pool_map.get(b_vault, None)
                display_addr = pool_address if pool_address else f"VAULT_ID:{b_vault}"
                
                if is_rug_pull:
                    stats["rug"] += 1
                else:
                    stats["safe"] += 1
                    if pool_address:
                        safe_pool_addresses.append(pool_address)
                
                status_str = "RUG " if is_rug_pull else "SAFE"
                print(f"[{status_str}] {display_addr} | Score: {score:.4f}")
                
                # Save result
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
                    stats["skipped"] += 1 

    print("-" * 60)
    print(f"✅ Finished.")
    print(f"🚨 RUG PULLS: {stats['rug']}")
    print(f"🛡️ SAFE POOLS: {stats['safe']}")
    print("=" * 40)