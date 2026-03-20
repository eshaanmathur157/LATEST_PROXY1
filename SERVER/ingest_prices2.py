import json
import requests
import redis
import time
import sys

# --- Configuration ---
REDIS_HOST = '0.0.0.0'
REDIS_PORT = 6379

QUEUE_SERVER_URL = "http://20.219.142.19:8080/new_pools"
MY_QUEUE_NAME = "ingest_price_event_queue"

KEY_PAIR_TO_BASE   = "PAIR_TO_BASE_VAULT"
KEY_PAIR_TO_QUOTE  = "PAIR_TO_QUOTE_VAULT"
KEY_BASE_PRICE_MAP = "BASE_VAULT_TO_PRICE"
KEY_QUOTE_PRICE_MAP = "QUOTE_VAULT_TO_PRICE"

VOLATILITY_THRESHOLD = 0.05  # 5%

# Local State
price_history_map = {}
pool_metadata_map = {
    # ⚠️ BUG SOURCE: These have None vaults -> prices fetch but NEVER write to Redis
    # Either remove these, or populate vaults properly
}

# Stats counters for diagnosis
stats = {
    "loops": 0,
    "pools_received_from_queue": 0,
    "price_fetches": 0,
    "redis_writes": 0,
    "skipped_no_vault": 0,
    "skipped_no_change": 0,
    "api_errors": 0,
}

# Initialize Redis
try:
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, db=0, decode_responses=True, health_check_interval=30)
    r.ping()  # Actually test the connection, not just object creation
    print("✅ Connected to Redis")
except Exception as e:
    print(f"❌ Failed to connect to Redis: {e}")
    sys.exit(1)


def poll_queue_for_new_pools():
    """Hits the HTTP Queue to get new pools to track."""
    try:
        headers = {"X-Machine-Name": MY_QUEUE_NAME}
        response = requests.get(QUEUE_SERVER_URL, headers=headers, timeout=3)

        print(f"  [Queue] HTTP {response.status_code} from queue server")

        if response.status_code == 200:
            raw = response.text
            print(f"  [Queue] Raw response body: {raw[:300]}")  # First 300 chars

            new_pools = response.json()
            print(f"  [Queue] Parsed {len(new_pools)} item(s) from queue")

            if not new_pools:
                print("  [Queue] Queue was empty (no new pools this cycle)")
                return

            for idx, pool_data in enumerate(new_pools):
                print(f"  [Queue] Item {idx}: {json.dumps(pool_data)}")  # Full dump of every item

                # ⚠️ KEY NAMES MUST MATCH what pool_detector actually sends
                # If pool_detector sends 'address' instead of 'pool_address', p_addr will be None
                p_addr = pool_data.get('pool_address')
                b_vault = pool_data.get('base_vault')
                q_vault = pool_data.get('quote_vault')

                if not p_addr:
                    # This is a common silent failure — wrong key name from pool detector
                    print(f"  ⚠️ [Queue] DROPPED item {idx}: missing 'pool_address' key. "
                          f"Available keys: {list(pool_data.keys())}")
                    continue

                if not b_vault:
                    print(f"  ⚠️ [Queue] Pool {p_addr[:8]} has NO base_vault — "
                          f"will fetch price but CANNOT write to Redis")
                if not q_vault:
                    print(f"  ⚠️ [Queue] Pool {p_addr[:8]} has NO quote_vault — "
                          f"will fetch price but CANNOT write to Redis")

                pool_metadata_map[p_addr] = {"base_vault": b_vault, "quote_vault": q_vault}
                stats["pools_received_from_queue"] += 1

                # Write vault mappings to Redis
                if b_vault:
                    r.hset(KEY_PAIR_TO_BASE, p_addr, b_vault)
                    print(f"  [Redis] Wrote PAIR_TO_BASE: {p_addr[:8]} -> {b_vault[:8]}")
                if q_vault:
                    r.hset(KEY_PAIR_TO_QUOTE, p_addr, q_vault)
                    print(f"  [Redis] Wrote PAIR_TO_QUOTE: {p_addr[:8]} -> {q_vault[:8]}")

                print(f"  ✅ [Queue] Now tracking pool {p_addr[:8]}... "
                      f"(base_vault={'SET' if b_vault else 'NONE'}, "
                      f"quote_vault={'SET' if q_vault else 'NONE'})")

        else:
            print(f"  ⚠️ [Queue] Non-200 response: {response.status_code} — {response.text[:200]}")

    except requests.exceptions.Timeout:
        print(f"  ⚠️ [Queue] Request timed out after 3s")
    except requests.exceptions.ConnectionError as e:
        print(f"  ⚠️ [Queue] Connection error: {e}")
    except Exception as e:
        print(f"  ⚠️ [Queue] Unexpected error: {type(e).__name__}: {e}")


def check_prices_batched():
    """
    Batches up to 30 pools per DexScreener request.
    Updates Redis only on >5% price change.
    """
    all_pairs = list(pool_metadata_map.keys())
    total_pairs = len(all_pairs)

    if total_pairs == 0:
        print("  [Prices] No pools to check. Waiting for queue...")
        return

    print(f"  [Prices] Checking {total_pairs} pool(s) in batches of 30...")

    # Count how many have no vaults (will never write to Redis)
    no_vault_count = sum(
        1 for p in all_pairs
        if not pool_metadata_map[p].get('base_vault') and not pool_metadata_map[p].get('quote_vault')
    )
    if no_vault_count > 0:
        print(f"  ⚠️ [Prices] {no_vault_count}/{total_pairs} pools have NO vaults "
              f"— price fetched but Redis writes will be SKIPPED for these")

    chunk_size = 30
    for i in range(0, total_pairs, chunk_size):
        chunk = all_pairs[i:i + chunk_size]
        batch_num = i // chunk_size + 1
        print(f"\n  [Batch {batch_num}] Requesting {len(chunk)} pairs from DexScreener...")

        pairs_string = ",".join(chunk)
        url = f"https://api.dexscreener.com/latest/dex/pairs/solana/{pairs_string}"

        try:
            response = requests.get(url, timeout=(3, 8))
            stats["price_fetches"] += 1

            print(f"  [Batch {batch_num}] DexScreener HTTP {response.status_code}")

            if response.status_code != 200:
                stats["api_errors"] += 1
                print(f"  ❌ [Batch {batch_num}] API error. Body: {response.text[:200]}")
                continue

            data = response.json()
            pairs_data = data.get("pairs") or []

            print(f"  [Batch {batch_num}] DexScreener returned {len(pairs_data)} pair(s) "
                  f"(requested {len(chunk)})")

            # ⚠️ DexScreener silently omits pairs it doesn't know about
            # So len(pairs_data) < len(chunk) is normal for unknown/dead pairs
            returned_addrs = {p.get("pairAddress") for p in pairs_data}
            missing = [addr for addr in chunk if addr not in returned_addrs]
            if missing:
                print(f"  ⚠️ [Batch {batch_num}] {len(missing)} pair(s) NOT returned by DexScreener "
                      f"(unknown/delisted?): {[a[:8] for a in missing]}")

            if not pairs_data:
                continue

            for pair_data in pairs_data:
                pair_address = pair_data.get("pairAddress")

                if not pair_address:
                    print(f"  ⚠️ Pair data missing 'pairAddress': {pair_data}")
                    continue

                # --- Parse Prices ---
                try:
                    raw_usd    = pair_data.get("priceUsd", "0") or "0"
                    raw_native = pair_data.get("priceNative", "0") or "0"
                    base_price_usd  = float(raw_usd)
                    price_native    = float(raw_native)
                    # ⚠️ This assumes quote token is SOL.
                    # Gives SOL price in USD = (token USD price) / (token price in SOL)
                    quote_price_usd = (base_price_usd / price_native) if price_native > 0 else 0.0
                except (ValueError, TypeError) as e:
                    print(f"  ⚠️ Bad price data for {pair_address[:8]}: "
                          f"priceUsd={pair_data.get('priceUsd')!r}, "
                          f"priceNative={pair_data.get('priceNative')!r} — {e}")
                    continue

                # --- Volatility Check ---
                should_update = False

                if pair_address not in price_history_map:
                    should_update = True
                    price_history_map[pair_address] = (base_price_usd, quote_price_usd)
                    print(f"  ✨ [Init] {pair_address[:8]} first seen — "
                          f"Base: ${base_price_usd:.8f}, Quote(SOL): ${quote_price_usd:.4f}")
                else:
                    old_base, old_quote = price_history_map[pair_address]
                    base_denom  = old_base  if old_base  > 0 else 1.0
                    quote_denom = old_quote if old_quote > 0 else 1.0

                    base_change  = abs(base_price_usd  - old_base)  / base_denom
                    quote_change = abs(quote_price_usd - old_quote) / quote_denom

                    if base_change > VOLATILITY_THRESHOLD or quote_change > VOLATILITY_THRESHOLD:
                        should_update = True
                        price_history_map[pair_address] = (base_price_usd, quote_price_usd)
                        pct = max(base_change, quote_change) * 100
                        print(f"  ⚡ [Volatility] {pair_address[:8]} moved {pct:.1f}% "
                              f"| Old: ${old_base:.8f} -> New: ${base_price_usd:.8f}")
                    else:
                        stats["skipped_no_change"] += 1
                        # Uncomment below if you want to see every stable pair (very noisy)
                        # print(f"  [Stable] {pair_address[:8]} no significant change "
                        #       f"(base Δ{base_change*100:.2f}%, quote Δ{quote_change*100:.2f}%)")

                # --- Redis Write ---
                if should_update:
                    if pair_address not in pool_metadata_map:
                        print(f"  ⚠️ [Redis] {pair_address[:8]} not in pool_metadata_map — skipping write")
                        continue

                    metadata = pool_metadata_map[pair_address]
                    b_vault = metadata.get("base_vault")
                    q_vault = metadata.get("quote_vault")

                    if not b_vault and not q_vault:
                        stats["skipped_no_vault"] += 1
                        print(f"  ⚠️ [Redis] SKIPPED {pair_address[:8]} — "
                              f"both vaults are None. Price fetched but NOT written to Redis. "
                              f"Fix: populate vaults when adding this pool.")
                        continue

                    if b_vault:
                        r.hset(KEY_BASE_PRICE_MAP, b_vault, str(base_price_usd))
                        stats["redis_writes"] += 1
                        print(f"  ✅ [Redis] BASE  {b_vault[:8]} = ${base_price_usd:.8f}")
                    else:
                        print(f"  ⚠️ [Redis] {pair_address[:8]} has no base_vault, skipping base write")

                    if q_vault:
                        r.hset(KEY_QUOTE_PRICE_MAP, q_vault, str(quote_price_usd))
                        stats["redis_writes"] += 1
                        print(f"  ✅ [Redis] QUOTE {q_vault[:8]} = ${quote_price_usd:.4f}")
                    else:
                        print(f"  ⚠️ [Redis] {pair_address[:8]} has no quote_vault, skipping quote write")

        except requests.exceptions.Timeout:
            stats["api_errors"] += 1
            print(f"  ❌ [Batch {batch_num}] DexScreener request timed out")
        except Exception as e:
            stats["api_errors"] += 1
            print(f"  ❌ [Batch {batch_num}] Unexpected error: {type(e).__name__}: {e}")

        time.sleep(0.2)


# --- Main Loop ---
if __name__ == "__main__":
    print(f"🚀 Ingest Prices Started | Queue: {MY_QUEUE_NAME}")
    print(f"📊 Pre-seeded pools: {len(pool_metadata_map)} "
          f"(⚠️ all have None vaults — Redis writes disabled for these until vaults are set)")
    print("-" * 60)

    while True:
        stats["loops"] += 1
        print(f"\n{'='*60}")
        print(f"🔄 LOOP #{stats['loops']} | "
              f"Tracking: {len(pool_metadata_map)} pools | "
              f"Redis writes so far: {stats['redis_writes']} | "
              f"Skipped (no vault): {stats['skipped_no_vault']} | "
              f"Skipped (stable): {stats['skipped_no_change']}")
        print(f"{'='*60}")

        print("\n[1/2] Polling queue for new pools...")
        poll_queue_for_new_pools()

        print("\n[2/2] Checking prices...")
        check_prices_batched()

        print(f"\n⏳ Sleeping 0.75s before next loop...")
        time.sleep(1)