import requests
import json
import time  # <-- Added the time module

# Replace 'YOUR_API_KEY_HERE' with your actual Helius API key
RPC_URL = "https://mainnet.helius-rpc.com/?api-key=2715cbc5-1a98-4a3f-b414-939525576f1c"
headers = {
    "Content-Type": "application/json"
}

try:
    # --- Step 1: Get the latest slot number ---
    print("🚀 Fetching the latest slot number from Helius...")
    
    get_slot_payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getSlot"
    }
    
    response = requests.post(RPC_URL, json=get_slot_payload, headers=headers)
    response.raise_for_status()
    
    # Extract the actual slot from the RPC response
    slot_data = response.json()
    latest_slot = slot_data.get("result")
    
    if not latest_slot:
        print("❌ Could not retrieve the latest slot.")
    else:
        print(f"✅ Latest finalized slot is: {latest_slot}\n")

        # --- Step 2: Use that slot to get the block data ---
        print(f"🚀 Fetching block data for slot: {latest_slot}...")
        
        get_block_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getBlock",
            "params": [
                latest_slot,
                {
                    "encoding": "json",
                    "maxSupportedTransactionVersion": 0,
                    "transactionDetails": "full",
                    "rewards": False
                }
            ]
        }
        
        # --- TIMING LOGIC STARTS HERE ---
        print("⏱️  Starting the clock...")
        start_time = time.time()
        
        response = requests.post(RPC_URL, json=get_block_payload, headers=headers)
        response.raise_for_status()
        
        end_time = time.time()
        fetch_duration = end_time - start_time
        # --- TIMING LOGIC ENDS HERE ---
        
        # Calculate size directly from the raw response content
        data_size_bytes = len(response.content)
        data_size_mb = data_size_bytes / (1024 * 1024)
        
        block_data = response.json()

        if block_data.get("result") is None:
            print(f"ℹ️ The latest slot ({latest_slot}) was likely a skipped slot (no block produced).")
        else:
            print("\n✅ Success! Latest block data received.")
            
            # Extract number of transactions for context
            transactions = block_data.get("result", {}).get("transactions", [])
            num_txs = len(transactions)
            
            print(f"⏱️  Fetch time: {fetch_duration:.3f} seconds")  # <-- Printed the time here
            print(f"📏 Data size: {data_size_bytes:,} bytes ({data_size_mb:.2f} MB)")
            print(f"🔢 Number of transactions: {num_txs:,}")
            
            # Turned off printing the whole block so your terminal doesn't freeze
            # print(block_data) 

except requests.exceptions.RequestException as e:
    print(f"\n🚨 An error occurred: {e}")