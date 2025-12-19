import torch
import torch.nn as nn
import torch.nn.functional as F

class PointNetEncoder(nn.Module):
    """
    The Foundation Model Backbone.
    Input: (Batch, 6, N_points)
    Output: (Batch, 1024) -> Global Feature Vector
    
    Note: This is agnostic to the number of points N.
    """
    def __init__(self, input_dim=6, latent_dim=1024):
        super(PointNetEncoder, self).__init__()
        # Shared MLPs implemented as 1D Convolutions
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, latent_dim, 1)
        
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(latent_dim)

    def forward(self, x):
        # x shape: (Batch, 6, N)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # Max Pooling: Aggregates features across all points
        # This is the key step that makes it permutation invariant
        x = torch.max(x, 2, keepdim=False)[0] 
        return x

class PointNetAE(nn.Module):
    """
    Autoencoder for Pre-training.
    Input: (Batch, 6, N_points)
    Output: Reconstructed Point Cloud (Batch, 6, N_points)
    """
    def __init__(self, input_dim=6, num_points=1000):
        super(PointNetAE, self).__init__()
        self.encoder = PointNetEncoder(input_dim)
        self.num_points = num_points # MUST match the data
        self.input_dim = input_dim
        
        # Decoder: Latent Vector -> Point Cloud
        # Simple MLP decoder
        self.decoder = nn.Sequential(
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_points * input_dim) # Output Size depends on N
        )

    def forward(self, x):
        latent = self.encoder(x)
        reconstructed = self.decoder(latent)
        # Reshape back to (Batch, 6, N_points) to match input
        reconstructed = reconstructed.view(-1, self.input_dim, self.num_points)
        return reconstructed, latent
    
class SBIFeatureExtractor(nn.Module):
    """
    Connects PointNet to SBI.
    1. Feeds data to PointNet Encoder.
    2. Compresses 1024 dim -> 16 dim.
    """
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.encoder.eval()
        
        # Freeze Encoder Weights (We trust the AE training)
        for p in self.encoder.parameters():
            p.requires_grad = False
            
        # Compression Layer (This part IS trained by SBI)
        self.compressor = nn.Linear(1024, 16) 

    def forward(self, x):
        # SBI Input: (Batch, N, 6) -> PointNet Input: (Batch, 6, N)
        x = x.transpose(1, 2)
        feat = self.encoder(x)
        return self.compressor(feat)

