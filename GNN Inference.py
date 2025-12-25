import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import MessagePassing
from torch_geometric.loader import DataLoader 
from torch_geometric.utils import softmax
import numpy as np
import os
import random
import glob 
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
from torch_geometric.data import Batch

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler


class RBF(nn.Module):
    def __init__(self, cutoff, n_rbf, trainable=False):
        super().__init__()
        self.cutoff = cutoff
        self.n_rbf = n_rbf
        self.centers = nn.Parameter(torch.linspace(0.0, cutoff, n_rbf), 
                                    requires_grad=trainable)
        widths = torch.ones_like(self.centers) * (self.centers[1] - self.centers[0])
        self.register_buffer('gamma', 1.0 / (widths**2))

    def forward(self, x):
        x = x.unsqueeze(-1)
        diff = x - self.centers
        return torch.exp(-self.gamma * (diff**2))

class CustomAttentionBlock(MessagePassing):
    def __init__(self, node_feat_dim, edge_feat_dim, hidden_dim, heads=4):
        super().__init__(aggr='add', node_dim=0)
        self.heads = heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // heads
        self.scale = self.head_dim ** -0.5

        self.to_q = nn.Linear(node_feat_dim, hidden_dim)
        self.to_k = nn.Linear(node_feat_dim + edge_feat_dim, hidden_dim)
        self.to_v = nn.Linear(node_feat_dim + edge_feat_dim, hidden_dim) 

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.residual_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.mlp_out_pos = nn.Linear(hidden_dim, 3) 

    def forward(self, x, edge_index, edge_attr):
        x_residual = self.residual_proj(x)
        aggr_out = self.propagate(edge_index, x=x, edge_attr=edge_attr)
        h = self.norm1(x_residual + aggr_out)
        ffn_out = h + self.ffn(h)
        h_out = self.norm2(h + ffn_out)
        delta_R = self.mlp_out_pos(h_out)
        return delta_R

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        q = self.to_q(x_i).view(-1, self.heads, self.head_dim) 
        k_in = torch.cat([x_j, edge_attr], dim=-1)
        k = self.to_k(k_in).view(-1, self.heads, self.head_dim)
        v_in = torch.cat([x_j, edge_attr], dim=-1)
        v = self.to_v(v_in).view(-1, self.heads, self.head_dim)

        attn_scores = (q * k).sum(dim=-1) * self.scale
        alpha = softmax(attn_scores, index, ptr=ptr, num_nodes=size_i)
        message_out = v * alpha.unsqueeze(-1)
        return message_out.view(-1, self.hidden_dim)

class AlloyMD(nn.Module):
    def __init__(self, n_blocks, hidden_dim, heads, 
                 n_species=1, z_embed_dim=16, 
                 vel_embed_dim=16,
                 new_feat_embed_dim=16, 
                 t_cutoff=10.0, dist_cutoff=5.0, temp_cutoff=1000.0, 
                 n_rbf=16):

        super().__init__() 
        self.n_blocks = n_blocks 
        self.z_embed = nn.Embedding(n_species, z_embed_dim)
        self.t_rbf = RBF(cutoff=t_cutoff, n_rbf=n_rbf)
        self.dist_rbf = RBF(cutoff=dist_cutoff, n_rbf=n_rbf)
        self.temp_rbf = RBF(cutoff=temp_cutoff, n_rbf=n_rbf)
        self.vel_embed_mlp = nn.Linear(3, vel_embed_dim)
        self.new_feat_embed = nn.Linear(5, new_feat_embed_dim)

        self.node_feat_dim = 3 + 3 + z_embed_dim + n_rbf + n_rbf + new_feat_embed_dim
        self.edge_feat_dim = n_rbf + vel_embed_dim

        self.attention_blocks = nn.ModuleList([
            CustomAttentionBlock(
                node_feat_dim=self.node_feat_dim,
                edge_feat_dim=self.edge_feat_dim,
                hidden_dim=hidden_dim,
                heads=heads
            ) for _ in range(n_blocks)
        ])

    def forward(self, data):
        z = data.x[:, 0].long()
        R_0 = data.x[:, 1:4]  
        v_0 = data.x[:, 4:7]  
        new_feats_raw = data.x[:, 7:12] 
        t = data.x[:, 12].unsqueeze(-1) 
        
        E_R = data.edge_attr[:, 0:3]
        E_v = data.edge_attr[:, 3:6]
        D = torch.norm(E_R, p=2, dim=-1).unsqueeze(-1)

        z_emb = self.z_embed(z - 1)
        t_emb = self.t_rbf(t).squeeze(1)
        temp_emb = self.temp_rbf(data.temperature.unsqueeze(-1)).squeeze(1)
        temp_per_node = temp_emb[data.batch]
        new_feats_emb = F.gelu(self.new_feat_embed(new_feats_raw))

        D_emb = self.dist_rbf(D).squeeze(1)
        Ev_emb = self.vel_embed_mlp(E_v)
        edge_attr = torch.cat([D_emb, Ev_emb], dim=-1)

        static_node_feats = torch.cat([z_emb, t_emb, temp_per_node, new_feats_emb], dim=-1)

        R_updated = R_0
        v_updated = v_0

        for block in self.attention_blocks:
            x_in = torch.cat([R_updated, v_updated, static_node_feats], dim=-1)
            delta_R = block(x_in, data.edge_index, edge_attr) 
            R_updated = R_updated + delta_R

        return R_updated

MAX_DT = 10
T_CUTOFF = float(MAX_DT + 1)
DIST_CUTOFF = 6.287
TEMP_CUTOFF = 1000.0
NUM_WORKERS = 4
MODEL_PATH = PATH_TO_MODEL
DATA_PATH = PATH_TO_GRAPH

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = torch.load(DATA_PATH, weights_only=False)
data.to(device)
print("---------------------- DATA LOADED -----------------------------")


model = AlloyMD(
        n_blocks=6,
        hidden_dim=128,
        heads=8,
        n_species=2, 
        z_embed_dim=64, 
        vel_embed_dim=64, 
        new_feat_embed_dim=64,
        t_cutoff=T_CUTOFF,
        dist_cutoff=DIST_CUTOFF,
        temp_cutoff=TEMP_CUTOFF,
        n_rbf=32 
    )


model.to(device)


state_dict = torch.load(MODEL_PATH, weights_only=False, map_location=device)['model_state_dict']
model.load_state_dict(state_dict)
print("------------------------------------------ MODEL LOADED ----------------------------------------")
model.eval()

print("ACTUAL POSITIONS AT ORIGINAL TIMESTEP: ", data.x[:, 1:4][3894], "\n")


print("ACTUAL POSITIONS FROM FUTURE TIMESTEP: ", data.y_pos[3894], "\n")
print("SHAPE OF ACTUAL POSTITIONS TENSOR: ", np.shape(data.y_pos), "\n")
data = Batch.from_data_list([data])

with torch.no_grad():
    output = model(data)

loss_fn = torch.nn.MSELoss()

print("PREDICTED POSITIONS FROM FUTURE TIMESTEP: ", output[3894], "\n")
print("SHAPE OF PREDICTED POSITIONS TENSOR: ", np.shape(output), "\n")

loss = loss_fn(output, data.y_pos)
print("MSE LOSS: ", loss)







