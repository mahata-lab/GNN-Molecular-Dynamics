import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch_geometric.nn import MessagePassing, radius_graph
from torch_geometric.loader import DataLoader 
from torch_geometric.data import Data
from torch_geometric.utils import softmax
import numpy as np
import os
import random
import glob 
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

#   DDP Initialization  

dist.init_process_group(backend="nccl")
rank = int(os.environ["RANK"])      
local_rank = int(os.environ["LOCAL_RANK"])  
world_size = int(os.environ["WORLD_SIZE"])  
device = torch.device(f"cuda:{local_rank}")
torch.cuda.set_device(device)


#   Model Definition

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
    def __init__(self, hidden_dim, edge_feat_dim, heads=4): 
        super().__init__(aggr='add', node_dim=0)
        self.heads = heads
        self.hidden_dim = hidden_dim
        self.head_dim = hidden_dim // heads
        self.scale = self.head_dim ** -0.5

        # All layers now uniformly accept hidden_dim
        self.to_q = nn.Linear(hidden_dim, hidden_dim)
        self.to_k = nn.Linear(hidden_dim + edge_feat_dim, hidden_dim)
        self.to_v = nn.Linear(hidden_dim + edge_feat_dim, hidden_dim) 

        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim)
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.mlp_out_pos = nn.Linear(hidden_dim, 3) 

    def forward(self, h, edge_index, edge_attr): 
        # h is passed as 'x', triggering message() under the hood
        aggr_out = self.propagate(edge_index, x=h, edge_attr=edge_attr)
        
        h_res = self.norm1(h + aggr_out) 
        ffn_out = self.ffn(h_res)
        h_out = self.norm2(h_res + ffn_out)
        
        delta_R = self.mlp_out_pos(h_out)
        
        return h_out, delta_R

    def message(self, x_i, x_j, edge_attr, index, ptr, size_i):
        # x_i and x_j are automatically derived from 'h'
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

        self.node_embedding = nn.Linear(self.node_feat_dim, hidden_dim)

        self.attention_blocks = nn.ModuleList([
            CustomAttentionBlock(
                #node_feat_dim=self.node_feat_dim,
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

        x_in = torch.cat([R_0, v_0, static_node_feats], dim=-1)
        h = self.node_embedding(x_in)

        R_updated = R_0
        #v_updated = v_0
        

        for block in self.attention_blocks:
            #x_in = torch.cat([R_updated, v_updated, static_node_feats], dim=-1)
            #delta_R = block(x_in, data.edge_index, edge_attr) 
            #R_updated = R_updated + delta_R

            h, delta_R = block(h, data.edge_index, edge_attr) 
            R_updated = R_updated + delta_R

        return R_updated


#   Dataset  

class PrecomputedGraphDataset(torch.utils.data.Dataset):
    def __init__(self, data_dir, mode="train", sample_ratio=1.0):
        super().__init__()
        self.data_dir = data_dir
        self.mode = mode
        
        self.file_paths = glob.glob(os.path.join(self.data_dir, "graph_*.pt"))
        self.file_paths.sort() 
        
        if not self.file_paths:
            raise FileNotFoundError(f"No preprocessed graph_*.pt files found in {self.data_dir}")
            
        if sample_ratio < 1.0:
            random.shuffle(self.file_paths) 
            num_files = int(len(self.file_paths) * sample_ratio)
            self.file_paths = self.file_paths[:num_files]
            
        if rank == 0:
            print(f"[{mode}] Loaded {len(self.file_paths)} graphs (Sample Ratio: {sample_ratio})")

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        try:
            data = torch.load(self.file_paths[idx], weights_only=False)
            return data
        except Exception as e:
            print(f"Error loading graph {self.file_paths[idx]}: {e}. Loading item 0 instead.")
            return torch.load(self.file_paths[0])


#   Autoregressive Training Loop  

def get_current_rollout_steps(epoch, schedule):
    #Determines the number of unroll steps based on the current epoch
    steps = 1
    for milestone_epoch, step_count in sorted(schedule.items()):
        if epoch >= milestone_epoch:
            steps = step_count
    return steps

def train(model, train_loader, val_loader=None, epochs=50, lr=1e-3, 
          log_file="training_log.txt", checkpoint_path=None, 
          dist_cutoff=6.287, rollout_schedule={0: 1}):
    
    global rank, local_rank, world_size, device
    
    model = model.to(device)
    model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    loss_fn = torch.nn.MSELoss()
    
    start_epoch = 0
    best_val_loss = float('inf')

    if checkpoint_path and os.path.exists(checkpoint_path):
        if rank == 0: print(f"Found checkpoint at {checkpoint_path}. Resuming training...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        if 'validation_loss' in checkpoint:
            best_val_loss = checkpoint['validation_loss']
        if rank == 0: print(f"Resumed from Epoch {start_epoch}")

    if rank == 0:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        if start_epoch == 0:
            with open(log_file, 'w') as f:
                f.write("Epoch,Rollout_Steps,Train_Loss,Val_Loss,Learning_Rate\n")
    
    dist.barrier()
    
    for epoch in range(start_epoch, epochs):
        if train_loader.sampler is not None:
            train_loader.sampler.set_epoch(epoch)
            
        # Determine rollout steps via Curriculum Learning
        current_rollout_steps = get_current_rollout_steps(epoch, rollout_schedule)

        if epoch in rollout_schedule and epoch != 0:
            if rank == 0: 
                print(f"*** Curriculum Shift Detected! Resetting LR and Scheduler ***")
            
            # move lr back to reasobale level
            warm_restart_lr = 5.0e-4 
            for param_group in optimizer.param_groups:
                param_group['lr'] = warm_restart_lr
            
            #reset the scheduler's internal state 
            
            scheduler._reset()
            
        model.train()
        total_train_loss = 0.0
        train_iterator = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train | Steps: {current_rollout_steps}]") if rank == 0 else train_loader
        
        for batch in train_iterator:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            loss = 0.0
            current_data = batch
            
            
            #actual_steps = min(current_rollout_steps, batch.y_pos.shape[1])

            local_max_steps = min(current_rollout_steps, batch.y_pos.shape[1])
            step_tensor = torch.tensor([local_max_steps], dtype=torch.long, device=device)
            dist.all_reduce(step_tensor, op=dist.ReduceOp.MIN)
            actual_steps = step_tensor.item()
            
            for t in range(actual_steps):
                pred_R = model(current_data) 
                
                target_R = batch.y_pos[:, t, :]
                step_loss = loss_fn(pred_R, target_R)
                loss = loss + step_loss
                
                if t < actual_steps - 1:
                    v_next = (pred_R - current_data.x[:, 1:4])/(current_data.x[:, 12].unsqueeze(-1)/1000)
                    
                    new_edge_index = radius_graph(
                        pred_R, r=dist_cutoff, batch=batch.batch, 
                        loop=False, max_num_neighbors=64
                    )
                    
                    src, dst = new_edge_index
                    rel_pos = pred_R[dst] - pred_R[src]
                    rel_vel = v_next[dst] - v_next[src]
                    new_edge_attr = torch.cat([rel_pos, rel_vel], dim=-1)
                    
                    new_x = current_data.x.clone()
                    new_x[:, 1:4] = pred_R
                    new_x[:, 4:7] = v_next
                    
                    # Create new graph based on predicted positions and calculated velocities
                    current_data = Data(
                        x=new_x, edge_index=new_edge_index, edge_attr=new_edge_attr,
                        temperature=batch.temperature, batch=batch.batch, ptr=getattr(batch, 'ptr', None)
                        ).to(device)


                    # Decided not to mutate existing graph to avoid issues with batching
                    #current_data.x = new_x
                    #current_data.edge_index = new_edge_index
                    #current_data.edge_attr = new_edge_attr
                    #current_data.temperature = batch.temperature

            loss = loss / actual_steps
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_train_loss += loss.item()
            
        avg_train_loss_tensor = torch.tensor(total_train_loss).to(device)
        dist.all_reduce(avg_train_loss_tensor, op=dist.ReduceOp.SUM)
        avg_train_loss = avg_train_loss_tensor.item() / (world_size * len(train_loader))
        
        current_lr = optimizer.param_groups[0]['lr']

        # Validation: same autoregressive logic as with training loop
        avg_val_loss = float('inf')
        if val_loader is not None:
            model.eval()
            total_val_loss = 0.0
            val_iterator = tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]") if rank == 0 else val_loader

            with torch.no_grad():
                for batch in val_iterator:
                    batch = batch.to(device)
                    loss = 0.0
                    current_data = batch
                    actual_steps = min(current_rollout_steps, batch.y_pos.shape[1])
                    
                    for t in range(actual_steps):
                        pred_R = model(current_data)
                        target_R = batch.y_pos[:, t, :]
                        step_loss = loss_fn(pred_R, target_R)
                        loss = loss + step_loss
                        
                        if t < actual_steps - 1:
                            v_next = (pred_R - current_data.x[:, 1:4])/(current_data.x[:, 12].unsqueeze(-1)/1000)
                            new_edge_index = radius_graph(
                                pred_R, r=dist_cutoff, batch=batch.batch, 
                                loop=False, max_num_neighbors=64
                            )
                            src, dst = new_edge_index
                            rel_pos = pred_R[dst] - pred_R[src]
                            rel_vel = v_next[dst] - v_next[src]
                            new_edge_attr = torch.cat([rel_pos, rel_vel], dim=-1)
                            
                            new_x = current_data.x.clone()
                            new_x[:, 1:4] = pred_R
                            new_x[:, 4:7] = v_next
                            
                            current_data = Data(
                                x=new_x, edge_index=new_edge_index, edge_attr=new_edge_attr,
                                temperature=batch.temperature, batch=batch.batch
                            ).to(device)

                            #current_data.x = new_x
                            #current_data.edge_index = new_edge_index
                            #current_data.edge_attr = new_edge_attr
                            #current_data.temperature = batch.temperature
                            

                    loss = loss / actual_steps
                    total_val_loss += loss.item()

            avg_val_loss_tensor = torch.tensor(total_val_loss).to(device)
            dist.all_reduce(avg_val_loss_tensor, op=dist.ReduceOp.SUM)
            avg_val_loss = avg_val_loss_tensor.item() / (world_size * len(val_loader))

        if val_loader is not None:
            scheduler.step(avg_val_loss)
        else:
            scheduler.step(avg_train_loss)

        if rank == 0:
            if val_loader is not None:
                print(f"Epoch {epoch+1} | Steps: {current_rollout_steps} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f} | LR: {current_lr:.2e}")
                with open(log_file, 'a') as f:
                    f.write(f"{epoch+1},{current_rollout_steps},{avg_train_loss:.6f},{avg_val_loss:.6f},{current_lr:.2e}\n")
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    save_path =  'YOUR-PATH-HERE'
                    os.makedirs(os.path.dirname(save_path), exist_ok=True)
                    torch.save(model.module.state_dict(), save_path)
                    print("  -> New best model saved!")
            else:
                print(f"Epoch {epoch+1} | Steps: {current_rollout_steps} | Train Loss: {avg_train_loss:.6f} | LR: {current_lr:.2e}")
                with open(log_file, 'a') as f:
                    f.write(f"{epoch+1},{current_rollout_steps},{avg_train_loss:.6f},N/A,{current_lr:.2e}\n")

            print()

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss': avg_train_loss,
                'validation_loss': avg_val_loss
            }, f"PATH-OF-FILE-TO-SAVE")

    dist.barrier()
    dist.destroy_process_group()
    
    if rank == 0: print(f"Training complete. Log saved to {log_file}")


#   Main Execution  

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(142)
    
    PROCESSED_PATH_ROOT = r'path root of training data'
    PROCESSED_TRAIN_PATH = os.path.join(PROCESSED_PATH_ROOT, 'train')
    PROCESSED_VAL_PATH = os.path.join(PROCESSED_PATH_ROOT, 'val')
    LOG_FILE_PATH = r"-log-file-path-as-text-file"
    CHECKPOINT_PATH = r'if-resuming-training-from-chekcpoint'
    
    MAX_DT = 10
    T_CUTOFF = float(MAX_DT + 1)
    DIST_CUTOFF = 6.287
    TEMP_CUTOFF = 1000.0
    NUM_WORKERS = 8
    
    # trying Curriculum Learning: can change to make task harder or easier
    CURRICULUM_SCHEDULE = {
        0: 1,
        10: 2,
        20: 3,
        35: 4,
        50: 5
    }

    if rank == 0: print("Loading pre-computed datasets...")
    
    train_dataset = PrecomputedGraphDataset(PROCESSED_TRAIN_PATH, mode="train", sample_ratio=1)
    val_dataset = PrecomputedGraphDataset(PROCESSED_VAL_PATH, mode="val", sample_ratio=1)
    
    train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
    val_sampler = DistributedSampler(val_dataset, num_replicas=world_size, rank=rank, shuffle=False)
    
    if rank == 0:
        print(f"Total training graphs: {len(train_dataset)}")
        print(f"Total validation graphs: {len(val_dataset)}\n")
        print("Building DataLoaders...")
        
    train_loader = DataLoader(
        train_dataset, batch_size=1, sampler=train_sampler, 
        num_workers=NUM_WORKERS, pin_memory=True, 
        persistent_workers=True, prefetch_factor=2,
        drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, sampler=val_sampler, 
        num_workers=NUM_WORKERS, pin_memory=True, 
        persistent_workers=True, prefetch_factor=2,
        drop_last=True
    )
    
    model = AlloyMD(
        n_blocks=4, hidden_dim=128, heads=8, n_species=27, 
        z_embed_dim=64, vel_embed_dim=64, new_feat_embed_dim=64,
        t_cutoff=T_CUTOFF, dist_cutoff=DIST_CUTOFF, temp_cutoff=TEMP_CUTOFF, n_rbf=32 
    )

    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}\n")
        print(f"Training using {world_size} GPUs (Local Rank: {local_rank})\n")
        print("Starting training run...")
    
    train(
        model, train_loader, val_loader, epochs=100, lr=1e-3, 
        log_file=LOG_FILE_PATH, checkpoint_path=CHECKPOINT_PATH,
        dist_cutoff=DIST_CUTOFF, rollout_schedule=CURRICULUM_SCHEDULE
    )