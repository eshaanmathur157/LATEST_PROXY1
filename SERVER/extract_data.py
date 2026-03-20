import psycopg2
import pandas as pd
import torch
import numpy as np
import redis
import sys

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

SEQ_LEN = 3

# --- 🎯 FEATURE ORDER (14 features) ---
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

# --- 🚫 EXCLUDED POOL ADDRESSES (to be used as test_negative) ---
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
TRAIN_OUTPUT = "preprocessed_db12/train_positive_3.pt"
TEST_OUTPUT = "preprocessed_db12/test_negative_3.pt"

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
    """Build mapping: pool_address -> base_vault"""
    if r_client is None: 
        return {}
    try:
        # PAIR_TO_BASE_VAULT stores: pool_address -> base_vault
        mapping = r_client.hgetall(KEY_PAIR_TO_BASE)
        pool_to_vault = {str(k).strip(): str(v).strip() for k, v in mapping.items()}
        print(f"✅ Built pool->vault map with {len(pool_to_vault)} entries")
        return pool_to_vault
    except Exception as e:
        print(f"⚠️ Failed to build pool->vault map: {e}")
        return {}

def get_all_base_vaults():
    """Get all unique pool identifiers from DB"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        query = "SELECT DISTINCT poolIdentifier FROM pool_features_5min;"
        df = pd.read_sql(query, conn)
        conn.close()
        vault_list = [str(x).strip() for x in df['poolidentifier'].tolist()]
        print(f"✅ Found {len(vault_list)} unique base vaults in DB")
        return vault_list
    except Exception as e:
        print(f"✗ Failed to fetch pool list: {e}")
        return []

def get_pool_first_3_sequences(base_vault):
    """
    Fetch the FIRST 3 time sequences for a pool (chronological order)
    Returns DataFrame with 3 rows or None if insufficient data
    """
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        # Get OLDEST 3 sequences (ASC order)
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
        
        return df
    except Exception as e:
        return None

def df_to_tensor(df):
    """
    Convert DataFrame to tensor with correct feature order
    NO SCALING - just raw values
    """
    # Ensure all features exist
    for col in FEATURE_ORDER:
        if col not in df.columns:
            df[col] = 0.0
    
    # Extract in correct order
    data_np = df[FEATURE_ORDER].values.astype(np.float32)
    
    # Handle NaN/Inf
    if not np.all(np.isfinite(data_np)):
        data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e30, neginf=-1e30)
    
    # Convert to tensor: shape (3, 14)
    tensor = torch.tensor(data_np, dtype=torch.float32)
    return tensor

# ==============================================================================
# --- 🚀 MAIN EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    
    print("=" * 70)
    print("🔍 QUERYING POOL DATA FOR TRAINING")
    print("=" * 70)
    
    # Connect to Redis
    r = get_redis_client()
    pool_to_vault = build_pool_to_vault_map(r)
    
    # Get excluded base vaults
    excluded_vaults = set()
    for pool_addr in EXCLUDED_POOL_ADDRESSES:
        if pool_addr in pool_to_vault:
            vault = pool_to_vault[pool_addr]
            excluded_vaults.add(vault)
            print(f"🚫 Excluding: {pool_addr} -> {vault}")
        else:
            print(f"⚠️ Warning: Pool {pool_addr} not found in Redis mapping")
    
    print(f"\nTotal excluded vaults: {len(excluded_vaults)}")
    
    # Get all vaults from DB
    all_vaults = get_all_base_vaults()
    
    # Split into training and test
    train_vaults = [v for v in all_vaults if v not in excluded_vaults]
    test_vaults = [v for v in all_vaults if v in excluded_vaults]
    
    print(f"\n📊 Data Split:")
    print(f"   Training pools: {len(train_vaults)}")
    print(f"   Test pools: {len(test_vaults)}")
    
    # Process Training Data
    print("\n" + "-" * 70)
    print("📦 Processing TRAINING data (all pools except excluded)...")
    print("-" * 70)
    
    train_tensors = []
    skipped_train = 0
    
    for i, vault in enumerate(train_vaults):
        if (i + 1) % 100 == 0:
            print(f"   Processed {i + 1}/{len(train_vaults)} training pools...")
        
        df = get_pool_first_3_sequences(vault)
        if df is not None:
            tensor = df_to_tensor(df)
            train_tensors.append(tensor)
        else:
            skipped_train += 1
    
    print(f"✅ Training: {len(train_tensors)} pools with valid data")
    print(f"⚠️ Training: {skipped_train} pools skipped (insufficient data)")
    
    # Process Test Data (excluded pools)
    print("\n" + "-" * 70)
    print("📦 Processing TEST data (excluded pools)...")
    print("-" * 70)
    
    test_tensors = []
    skipped_test = 0
    
    for vault in test_vaults:
        df = get_pool_first_3_sequences(vault)
        if df is not None:
            tensor = df_to_tensor(df)
            test_tensors.append(tensor)
            print(f"   ✅ Added test pool: {vault}")
        else:
            skipped_test += 1
            print(f"   ⚠️ Skipped test pool: {vault} (insufficient data)")
    
    print(f"✅ Test: {len(test_tensors)} pools with valid data")
    print(f"⚠️ Test: {skipped_test} pools skipped (insufficient data)")
    
    # Stack tensors
    if len(train_tensors) > 0:
        train_tensor_final = torch.stack(train_tensors)  # Shape: (N, 3, 14)
        print(f"\n📐 Final Training Tensor Shape: {train_tensor_final.shape}")
        torch.save(train_tensor_final, TRAIN_OUTPUT)
        print(f"💾 Saved: {TRAIN_OUTPUT}")
    else:
        print("\n⚠️ No training data to save!")
    
    if len(test_tensors) > 0:
        test_tensor_final = torch.stack(test_tensors)  # Shape: (M, 3, 14)
        print(f"\n📐 Final Test Tensor Shape: {test_tensor_final.shape}")
        torch.save(test_tensor_final, TEST_OUTPUT)
        print(f"💾 Saved: {TEST_OUTPUT}")
    else:
        print("\n⚠️ No test data to save!")
    
    print("\n" + "=" * 70)
    print("✅ DATA EXTRACTION COMPLETE")
    print("=" * 70)
    print(f"\nSummary:")
    print(f"  Training samples: {len(train_tensors)}")
    print(f"  Test samples: {len(test_tensors)}")
    print(f"  Sequence length: {SEQ_LEN}")
    print(f"  Features per timestep: {len(FEATURE_ORDER)}")
    print(f"\nFiles created:")
    print(f"  • {TRAIN_OUTPUT}")
    print(f"  • {TEST_OUTPUT}")
    print("=" * 70)