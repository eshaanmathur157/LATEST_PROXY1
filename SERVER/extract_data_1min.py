import psycopg2
import pandas as pd
import torch
import numpy as np
import redis
import sys
import os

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

SEQ_LEN = 7  # Target: 15 minutes
TABLE_NAME = "pool_features_1min"

# --- 🎯 FEATURE ORDER ---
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

# Zero-fill for volume/counts
ZERO_FILL_COLS = [
    "aggregated_buy_volume_usd", "aggregated_sell_volume_usd", "total_volume_usd",
    "price_std", "number_of_buys", "number_of_sells", "unique_buyers", 
    "unique_sellers", "buy_perc", "sell_perc"
]

# Forward-fill for price/liquidity
FORWARD_FILL_COLS = [
    "max_liquidity", "min_liquidity", "price_max", "price_min" 
]

# --- 🚫 EXCLUDED POOLS ---
# EXCLUDED_POOL_ADDRESSES = [
#     "1tTvXUgNtUT9u8b4BoybkrJ6Gv67nh3CwqrV7cR6Kns",
#     "7nC6SGCjxiW3TpYRjXCEsNhWhfA4dN73qFhNEfrhzZ7Y",
#     "EjvNUyT6UZdReqJ53EAV4WG6j9GwgGdWdExyEtczddrS",
#     "DZgTB2LZgPCoCNfbRcaAwk95sjqeACUVuKnBgUopKB9",
#     "CsvNZ6XgLrK3gQziYADkfxHx8Mw2yae9zSwUt9LB6gEt",
#     "HkpCQoDcknA29a2n54x5cJ4NgSP4jodwowsK3XAHpusd",
#     "AeGEmPg6mRNi71WPWRaky5Jdxsx2mRtj1LZJ2MJuUkHH"
# ]
EXCLUDED_POOL_ADDRESSES = [
    "1tTvXUgNtUT9u8b4BoybkrJ6Gv67nh3CwqrV7cR6Kns",
    "7nC6SGCjxiW3TpYRjXCEsNhWhfA4dN73qFhNEfrhzZ7Y",
    "EjvNUyT6UZdReqJ53EAV4WG6j9GwgGdWdExyEtczddrS",
    "DZgTB2LZgPCoCNfbRcaAwk95sjqeACUVuKnBgUopKB9",
    "CsvNZ6XgLrK3gQziYADkfxHx8Mw2yae9zSwUt9LB6gEt",
   # "5Hwr3GK95TqChfcHdpzufwdHNdAWBkmDWrtSVF9Z9Sw9"
 #  "KajY8Aqt252qTH5NrWf3KMhZ2nvQuHCGUcYJEFMowc7",
   "HkpCQoDcknA29a2n54x5cJ4NgSP4jodwowsK3XAHpusd",
   "AeGEmPg6mRNi71WPWRaky5Jdxsx2mRtj1LZJ2MJuUkHH",
   "nLpmU4z2fdHkseDi6a7ga3dYqw3axqMvpQaEiwnf1rV"
  # "9i7z3EJFfGTYXqAjsTDNjEWRnP4C4jdecPZzraGQbcu1"
]

# Output files
OUTPUT_DIR = "preprocessed_1min_7"
os.makedirs(OUTPUT_DIR, exist_ok=True)
TRAIN_OUTPUT = os.path.join(OUTPUT_DIR, "train_positive_5m_filtered.pt")
TEST_OUTPUT = os.path.join(OUTPUT_DIR, "test_negative_5m_filtered.pt")

# ==============================================================================
# --- 🛠️ HELPER FUNCTIONS ---
# ==============================================================================

def get_redis_client():
    try:
        r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
        r.ping()
        print("✅ Connected to Redis")
        return r
    except Exception as e:
        print(f"✗ Failed to connect to Redis: {e}")
        return None

def build_pool_to_vault_map(r_client):
    if r_client is None: return {}
    try:
        mapping = r_client.hgetall(KEY_PAIR_TO_BASE)
        return {str(k).strip(): str(v).strip() for k, v in mapping.items()}
    except Exception as e:
        return {}

def get_all_base_vaults():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = f"SELECT DISTINCT poolIdentifier FROM {TABLE_NAME};"
        df = pd.read_sql(query, conn)
        conn.close()
        return [str(x).strip() for x in df['poolidentifier'].tolist()]
    except Exception as e:
        print(f"✗ Failed to fetch pool list: {e}")
        return []

def get_pool_data_filtered(base_vault):
    """
    1. Check Lifespan >= 15 mins
    2. Fill Gaps
    3. Return Tensor
    """
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        # Fetch ALL rows (ordered by time)
        # We need ALL rows initially to check the LAST timestamp
        query = f"""
            SELECT * FROM {TABLE_NAME}
            WHERE poolIdentifier = '{base_vault}'
            ORDER BY interval_unix ASC;
        """
        df = pd.read_sql(query, conn)
        conn.close()
        
        if df.empty: return None

        # --- 🚨 STEP 1: LIFESPAN CHECK ---
        min_ts = df['interval_unix'].min()
        max_ts = df['interval_unix'].max()
        
        # We need data covering at least 14 minutes delta (0th to 14th minute)
        # 14 * 60 = 840 seconds
        lifespan_seconds = max_ts - min_ts
        
        if lifespan_seconds < (8 * 60):
            # Pool died too young (< 15 mins)
            # print(f"Skipping {base_vault}: Lifespan {lifespan_seconds/60:.1f}m < 15m")
            return None

        # --- 🚨 STEP 2: CREATE IDEAL TIMELINE (First 15 mins) ---
        expected_times = [min_ts + (i * 60) for i in range(SEQ_LEN)]
        full_df = pd.DataFrame({'interval_unix': expected_times})
        
        # --- 🚨 STEP 3: MERGE & FILL ---
        # Only keep the rows that fall within our first 15 min window
        # We merge existing data onto our perfect 0-14 timeline
        relevant_data = df[df['interval_unix'] <= expected_times[-1]]
        merged_df = pd.merge(full_df, relevant_data, on='interval_unix', how='left')
        
        # A. Zero Fill (Volume, etc.)
        for col in ZERO_FILL_COLS:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].fillna(0)
                
        # B. Forward Fill (Price, Liquidity)
        for col in FORWARD_FILL_COLS:
            if col in merged_df.columns:
                merged_df[col] = merged_df[col].ffill()
                
        # C. Backfill (Edge case: missing first row)
        merged_df = merged_df.bfill()
        
        # Final sanity check
        if len(merged_df) != SEQ_LEN:
            return None
            
        return merged_df

    except Exception as e:
        # print(f"Error {base_vault}: {e}")
        return None

def df_to_tensor(df):
    for col in FEATURE_ORDER:
        if col not in df.columns: df[col] = 0.0
    data_np = df[FEATURE_ORDER].values.astype(np.float32)
    if not np.all(np.isfinite(data_np)):
        data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)
    return torch.tensor(data_np, dtype=torch.float32)

# ==============================================================================
# --- 🚀 MAIN EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print(f"🔍 EXTRACTING ACTIVE POOLS (>15m Lifespan)")
    print("=" * 70)
    
    r = get_redis_client()
    pool_to_vault = build_pool_to_vault_map(r)
    test_vaults_set = set()
    for pool_addr in EXCLUDED_POOL_ADDRESSES:
        if pool_addr in pool_to_vault:
            test_vaults_set.add(pool_to_vault[pool_addr])

    all_vaults = get_all_base_vaults()
    train_vaults = [v for v in all_vaults if v not in test_vaults_set]
    test_vaults = [v for v in all_vaults if v in test_vaults_set]
    
    print(f"\n📊 Total Pools Found: {len(all_vaults)}")
    
    # --- TRAIN ---
    print("\n📦 Filtering TRAINING data...")
    train_tensors = []
    
    for i, vault in enumerate(train_vaults):
        if (i+1) % 100 == 0: print(f"   Checked {i+1}/{len(train_vaults)}...")
        
        df = get_pool_data_filtered(vault) # <--- Contains Lifespan Logic
        if df is not None:
            train_tensors.append(df_to_tensor(df))
            
    print(f"✅ Qualified Train Pools: {len(train_tensors)} (Lasted >= 15m)")

    # --- TEST ---
    print("\n📦 Filtering TEST data...")
    test_tensors = []
    for vault in test_vaults:
        df = get_pool_data_filtered(vault)
        if df is not None:
            test_tensors.append(df_to_tensor(df))
            print(f"   ✅ Test Pool Qualified: {vault}")
        else:
            print(f"   ⚠️ Test Pool Discarded (Too short): {vault}")

    # --- SAVE ---
    print("\n" + "=" * 70)
    if train_tensors:
        final_train = torch.stack(train_tensors)
        torch.save(final_train, TRAIN_OUTPUT)
        print(f"✅ Saved TRAIN: {TRAIN_OUTPUT} | Shape: {final_train.shape}")
    
    if test_tensors:
        final_test = torch.stack(test_tensors)
        torch.save(final_test, TEST_OUTPUT)
        print(f"✅ Saved TEST:  {TEST_OUTPUT} | Shape: {final_test.shape}")
    print("=" * 70)