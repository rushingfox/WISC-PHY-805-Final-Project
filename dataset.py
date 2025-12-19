import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np

class StellarStreamDataset(Dataset):
    def __init__(self, h5_file, mode='train'):
        """
        h5_file: Path to the .h5 dataset
        mode: 'train' enables random jitter/shift augmentation. 
              'eval' or 'sbi' disables it (deterministic).
        """
        self.streams_df = pd.read_hdf(h5_file, key="all_streams")
        self.labels_df = pd.read_hdf(h5_file, key="all_progs")
        self.stream_ids = self.labels_df["stream_id"].unique()
        self.mode = mode
        
        # Calculate global standard deviation for normalization
        # We perform standardization (scaling) but handle centering manually per stream
        features = ["phi1", "phi2", "distance", "pm_phi1_cosphi2", "pm_phi2", "radial_velocity"]
        self.data_std = self.streams_df[features].std().values

    def __len__(self):
        return len(self.stream_ids)

    def __getitem__(self, idx):
        sid = self.stream_ids[idx]
        stream_data = self.streams_df[self.streams_df["stream_id"] == sid]
        
        # 1. Extract 6D features
        # Columns: phi1, phi2, dist, pm1, pm2, vr
        data = stream_data[["phi1", "phi2", "distance", 
                            "pm_phi1_cosphi2", "pm_phi2", "radial_velocity"]].values
        
        # 2. Data Augmentation (Centering + Jitter)
        # This forces the model to learn the SHAPE of the gap, not the absolute position.
        
        # A. Centering: Center the stream on phi1 (Longitude)
        phi1_mean = np.mean(data[:, 0])
        data[:, 0] -= phi1_mean
        
        # B. Random Jitter (Only during training)
        if self.mode == 'train':
            # Random shift: Move the gap to random positions [-20, 20] deg
            shift_phi1 = np.random.uniform(-20, 20)
            data[:, 0] += shift_phi1
        
        # 3. Normalization (Divide by global std)
        # Adding 1e-8 for numerical stability
        data = data / (self.data_std + 1e-8)
        
        # Note: No Sampling/Padding here because we use ALL points 
        # and assume equal length for all streams.
            
        # 4. Get Labels (Mass, Scale Radius)
        label_row = self.labels_df[self.labels_df["stream_id"] == sid].iloc[0]
        mass = label_row["pert_mass"]
        rs = label_row["pert_r_s"]
        
        # Handle labels (Log space for regression stability)
        if mass > 0:
            log_mass = np.log10(mass)
            log_rs = np.log10(rs)
        else:
            # Fallback for unperturbed streams (if any)
            log_mass = 5.0
            log_rs = 1.0
            
        # Convert to Tensor
        # PyTorch needs (Batch, Channel, N_points), so we transpose
        x = torch.tensor(data, dtype=torch.float32).transpose(0, 1)
        y = torch.tensor([log_mass, log_rs], dtype=torch.float32)
        
        return x, y