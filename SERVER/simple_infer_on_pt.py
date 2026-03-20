import os
import torch
import torch.nn as nn
import joblib
import numpy as np
import json

# ==============================================================================
# --- ⚙️ CONFIGURATION ---
# ==============================================================================
OUTPUT_DIR = "preprocessed_db_v1"
GAN_MODEL_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/discriminator_t3_2.pth"
GAN_SCALER_PATH = "/home/proxy1/UBUNTUPARSER/SERVER/scalers_t3.pkl"

# Parameters
SEQ_LEN = 3 
NUM_FEATURES = 17
HIDDEN_DIM = 64 
THRESHOLD = 0.5 

# ==============================================================================
# --- 🧠 MODEL ---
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
        return self.sigmoid(out)

# ==============================================================================
# --- 🛠️ HELPER ---
# ==============================================================================
def apply_batch_scalers(tensor_3d, scalers):
    N, T, F = tensor_3d.shape
    data_np = tensor_3d.cpu().numpy().reshape(-1, F)
    data_np = np.nan_to_num(data_np, nan=0.0, posinf=1e5, neginf=-1e5)
    
    scaled_data = data_np.copy()
    for scaler, indices in scalers:
        scaled_data[:, indices] = scaler.transform(data_np[:, indices])
        
    return torch.tensor(scaled_data.reshape(N, T, F), dtype=torch.float32)

# ==============================================================================
# --- 🚀 EXECUTION ---
# ==============================================================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🔧 Using device: {device}")

    # 1. Load Model & Scalers
    model = EnhancedDiscriminator(NUM_FEATURES, HIDDEN_DIM).to(device)
    model.load_state_dict(torch.load(GAN_MODEL_PATH, map_location=device))
    model.eval()
    scalers = joblib.load(GAN_SCALER_PATH)

    # 2. Define files to check
    files_to_check = [
        "test_negative_3",
        "test_positive_3",
        "train_positive_3"
    ]

    print("\n" + "="*80)
    print(f"{'POOL ADDRESS':<45} | {'SCORE':<8} | {'STATUS':<10} | {'SOURCE FILE'}")
    print("="*80)

    for fname in files_to_check:
        pt_path = os.path.join(OUTPUT_DIR, fname + ".pt")
        json_path = os.path.join(OUTPUT_DIR, fname + "_ids.json")

        # Check if both exist
        if not os.path.exists(pt_path) or not os.path.exists(json_path):
            print(f"⚠️ Skipping {fname} (Files not found - Run extraction script first)")
            continue

        # Load Data
        tensors = torch.load(pt_path) # [N, 3, 17]
        with open(json_path, 'r') as f:
            pool_ids = json.load(f)

        # Scale Data
        scaled_tensors = apply_batch_scalers(tensors, scalers).to(device)

        # Predict
        with torch.no_grad():
            scores = model(scaled_tensors).cpu().numpy().flatten()

        # Print Results
        for i, pool_addr in enumerate(pool_ids):
            score = scores[i]
            status = "🚨 RUG" if score > THRESHOLD else "🛡️ SAFE"
            
            # Highlight Safe pools (Test Negative file)
            if "negative" in fname:
                display_status = f"{status} (Expected SAFE)"
            else:
                display_status = status

            print(f"{pool_addr:<45} | {score:.4f}   | {display_status:<20} | {fname}")

    print("="*80)
    print("✅ Done.")