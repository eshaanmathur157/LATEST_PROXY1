import psycopg2
import pandas as pd
import torch
import numpy as np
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

# Target: 6 minutes (3 sequences of 2-minute data)
SEQ_LEN = 3 
TABLE_NAME = "pool_features_2min"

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

# --- 🚫 EXCLUDED POOLS (Direct Base Vault IDs) ---
EXCLUDED_POOL_IDS = [
    "EHUUqz49WZGHSxraqrxZ9bjQSZBMGWESxS3w8L4weA8f",
    "3R8jP99bRJBLSYmp7EFg17HYryY4qf4JdfdYDm6HrbdR",
    "Eg3sJszn8LaSeyLeUDNEWf1gW8W5eiMeMzrL1HAkrEEF",
    "DBLrHVYDVfdUdxj12L4xg5g6CDZad3giK8aUiaKmbgrw",
    "3fXbsav3uvZe5yfPgfj9ZyQvcEDF6Y95BUqT1342G6Sb",
   "2H5tewyBSX5KQXYJLsVw6A4uykFZpxw83dBZWx2fkhDX",
   "9iTi8BdBvqmrFHDVcEFUoYZe9YNpsDVegA8kSjkxUcTV",
   "8tZf3UMZGXKAJpPJ6ChAqsV6Yn88iaCbsTjRJ4eP6RUG"
]

# Output files
OUTPUT_DIR = "preprocessed_2min_6"
os.makedirs(OUTPUT_DIR, exist_ok=True)
TRAIN_OUTPUT = os.path.join(OUTPUT_DIR, "train_positive_6m_filtered.pt")
TEST_OUTPUT = os.path.join(OUTPUT_DIR, "test_negative_6m_filtered.pt")

# ==============================================================================
# --- 🛠️ HELPER FUNCTIONS ---
# ==============================================================================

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
    1. Check Lifespan >= 2 mins (Relaxed for forward filling)
    2. Fill Gaps
    3. Return Tensor
    """
    try:
        conn = psycopg2.connect(**DB_CONFIG)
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
        
        # Must have survived past the first 2-minute bucket (0-120s)
        lifespan_seconds = max_ts - min_ts
        if lifespan_seconds < 120:
            return None

        # --- 🚨 STEP 2: CREATE IDEAL TIMELINE (First 6 mins = 3 buckets) ---
        expected_times = [min_ts + (i * 120) for i in range(SEQ_LEN)]
        full_df = pd.DataFrame({'interval_unix': expected_times})
        
        # --- 🚨 STEP 3: MERGE & FILL ---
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
    print(f"🔍 EXTRACTING ACTIVE POOLS (>6m Lifespan from 2m Aggregates)")
    print("=" * 70)
    
    # 1. Get all vaults from DB
    all_vaults = get_all_base_vaults()
    print(f"\n📊 Total Vaults Found in DB: {len(all_vaults)}")
    
    # 2. Split into Train (Unknown/Rugs) and Test (Known Safe)
    test_vaults_set = set(EXCLUDED_POOL_IDS)
    
    train_vaults = [v for v in all_vaults if v not in test_vaults_set]
    test_vaults = [v for v in all_vaults if v in test_vaults_set]
    
    # --- TRAIN ---
    print("\n📦 Filtering TRAINING data...")
    train_tensors = []
    
    for i, vault in enumerate(train_vaults):
        if (i+1) % 100 == 0: print(f"   Checked {i+1}/{len(train_vaults)}...")
        
        df = get_pool_data_filtered(vault) 
        if df is not None:
            train_tensors.append(df_to_tensor(df))
            
    print(f"✅ Qualified Train Pools: {len(train_tensors)} (Lasted >= 6m)")

    # --- TEST ---
    print("\n📦 Filtering TEST data (Hardcoded Safe Pools)...")
    test_tensors = []
    for vault in test_vaults:
        df = get_pool_data_filtered(vault)
        if df is not None:
            test_tensors.append(df_to_tensor(df))
            print(f"   ✅ Test Pool Qualified: {vault}")
        else:
            print(f"   ⚠️ Test Pool Discarded (Too short or gap): {vault}")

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