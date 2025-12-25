import torch
import numpy as np
import os
import random
import pickle
import glob
from torch_geometric.data import Data
from torch_geometric.nn import radius_graph
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import gc 

# Data Processing

class LAMMPSLazySimulation:
    
    def __init__(self, filename):
        self.filename = filename
        self.atom_count = 0
        self.data_fields = []
        self.timestep_offsets = [] 
        self.temperature = self._get_temp_from_filename()
        
        self.index_file = self.filename + ".index"

        if os.path.exists(self.index_file):
            try:
                self._load_index()
            except Exception as e:
                print(f"Warning: Failed to load index {self.index_file}. Re-building... Error: {e}")
                self._build_and_save_index()
        else:
            self._build_and_save_index()

    # Loads the pre-computed index from a pickle file.
    def _load_index(self):
        with open(self.index_file, 'rb') as f:
            index_data = pickle.load(f)
            self.atom_count = index_data['atom_count']
            self.timestep_offsets = index_data['timestep_offsets']
            self.data_fields = index_data['data_fields']
        del index_data 
    
    # Scans the file to build the index, then saves it to disk.
    def _build_and_save_index(self):
       
        print(f"  Building new index for {os.path.basename(self.filename)}")
        try:
            with open(self.filename, 'r') as f:
                line = f.readline()
                if not line: 
                    print(f"Warning: Empty file {self.filename}")
                    return 
                
                f.readline() 
                f.readline() 
                self.atom_count = int(f.readline())
                f.readline() 
                f.readline() 
                f.readline()
                f.readline()
                line = f.readline() 
                self.data_fields = line.strip().split()[2:] 
                
                f.seek(0) 
                
                self.timestep_offsets = []
                offset = f.tell()
                line = f.readline()
                while line:
                    if line.startswith("ITEM: TIMESTEP"):
                        self.timestep_offsets.append(offset)
                    
                    offset = f.tell()
                    line = f.readline()
            
                index_data = {
                    'atom_count': self.atom_count,
                    'timestep_offsets': self.timestep_offsets,
                    'data_fields': self.data_fields
                }
                with open(self.index_file, 'wb') as f:
                    pickle.dump(index_data, f)
                print(f"  -> Index built and saved to {os.path.basename(self.index_file)}")
                del index_data 

        except FileNotFoundError:
            print(f"Error: File not found {self.filename}")
        except Exception as e:
            print(f"Error building index for {self.filename}: {e}")

    def _get_temp_from_filename(self):
        
        try:
            parts = os.path.basename(self.filename).split('.')
            temp_str = next(part for part in parts if part.endswith('k'))
            temp = int(temp_str[:-1])
            return temp
        except Exception:
            try:
                parts = os.path.basename(self.filename).split('.')
                temp = int(parts[2][:-1])
                return temp
            except Exception:
                print(f"Warning: Could not parse temp from {self.filename}, using 300.")
                return 300

    def __len__(self):
        return len(self.timestep_offsets)

    def get_timestep_data(self, t_index):
        if t_index >= len(self.timestep_offsets):
            raise IndexError(f"Timestep index {t_index} out of range for {self.filename} (len={len(self)})")
        
        offset = self.timestep_offsets[t_index]
        
        with open(self.filename, 'r') as f:
            f.seek(offset)
            
            f.readline() 
            f.readline() 
            f.readline() 
            f.readline() 
            f.readline() 
            f.readline() 
            f.readline()
            f.readline()
            f.readline() 
            
            timestep_data = []
            for _ in range(self.atom_count):
                line = f.readline()
                if not line:
                    break 
                nums = [float(num) for num in line.strip().split()]
                if len(nums) == 16:
                    timestep_data.append(nums)
            
            if len(timestep_data) != self.atom_count:
                 print(f"Warning: Mismatch atom count in {self.filename} at T={t_index}. Expected {self.atom_count}, got {len(timestep_data)}")
                 return None 

            timestep_data = np.array(timestep_data, dtype=np.float32)
            timestep_data = timestep_data[np.argsort(timestep_data[:, 0])]
            
            return timestep_data


# Graph Construction Function

def pbc_radius_graph(pos, cutoff, batch=None, max_num_neighbors=64):
    edge_index = radius_graph(
        pos, 
        r=cutoff, 
        batch=batch, 
        loop=False, 
        max_num_neighbors=max_num_neighbors
    )
    return edge_index

def make_graph(node_feats, target_pos, target_vel, cutoff=6.287, dt=None, max_num_neighbors=64):
    node_feats_np = np.array(node_feats, dtype=np.float32)
    global_feat_value = node_feats_np[0, -1]
    node_features = node_feats_np[:, :-1]

    if dt is not None:
        dt_column = np.full((node_features.shape[0], 1), dt, dtype=np.float32)
        node_features = np.concatenate([node_features, dt_column], axis=1)

    node_features_tensor = torch.tensor(node_features, dtype=torch.float32)
    target_pos_tensor = torch.tensor(target_pos, dtype=torch.float32)
    target_vel_tensor = torch.tensor(target_vel, dtype=torch.float32)
    temperature_tensor = torch.tensor([global_feat_value], dtype=torch.float32)

    pos = node_features_tensor[:, 1:4]
    vel = node_features_tensor[:, 4:7]

    edge_index = pbc_radius_graph(
        pos, 
        cutoff=cutoff, 
        max_num_neighbors=max_num_neighbors
    )

    src, dst = edge_index
    rel_pos = pos[dst] - pos[src] 
    rel_vel = vel[dst] - vel[src] 
    edge_attr = torch.cat([rel_pos, rel_vel], dim=-1)
    
    return Data(
        x=node_features_tensor,
        pos=pos,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y_pos=target_pos_tensor,
        y_vel=target_vel_tensor,
        temperature=temperature_tensor 
    )


# Multiprocessing Worker

sims_global = []

# Worker function for multiprocessing
# Takes a tuple of arguments, processes one pair, and saves the graph.
def process_and_save_pair(args):
    sim_idx, i, j, save_dir, file_id, cutoff = args
    
    try:
        sim = sims_global[sim_idx]
        
        # Load data (these are the large numpy arrays)
        raw_data_i = sim.get_timestep_data(i)
        raw_data_j = sim.get_timestep_data(j) 

        if raw_data_i is None or raw_data_j is None:
            print(f"Warning: Can't read {sim.filename}, index {i} or {j}. Skipping.")
            return None

        data_indices = [1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
        node_feats = raw_data_i[:, data_indices]
        
        temp_col = np.full((node_feats.shape[0], 1), sim.temperature, dtype=np.float32)
        node_feats = np.concatenate((node_feats, temp_col), axis=1)

        label_indices = [5, 6, 7, 8, 9, 10]
        all_targets = raw_data_j[:, label_indices]
        
        target_pos = all_targets[:, :3] 
        target_vel = all_targets[:, 3:6]
        
        dt = j - i
        
        # Explicitly delete large arrays after use to save memory
        del raw_data_i
        del raw_data_j
        del all_targets
        
        data = make_graph(
            node_feats, 
            target_pos, 
            target_vel, 
            cutoff=cutoff, 
            dt=dt
        )
        
        del node_feats
        del target_pos
        del target_vel

        # Save the graph
        save_path = os.path.join(save_dir, f"graph_{file_id:08d}.pt")
        torch.save(data, save_path)
        
        del data # Delete the graph object from worker memory
        
        return True
    
    except Exception as e:
        print(f"Error processing pair (sim:{sim_idx}, i:{i}, j:{j}): {e}")
        # Clean up in case of error
        if 'raw_data_i' in locals(): del raw_data_i
        if 'raw_data_j' in locals(): del raw_data_j
        if 'data' in locals(): del data
        return None
    finally:
        # Just in case, run garbage collection in the worker
        gc.collect() 


# Generator Function for Pairs
# Generates (sim_idx, i, j) pairs based on a time-split logic.

def generate_pairs_iter(sims, num_pairs_per_sim, max_dt, seed, used_pairs_set, mode='train', split_ratio=0.8):
    """
    Args:
        mode (str): 'train' or 'val'
        split_ratio (float): Fraction of file to use for train (e.g., 0.8).
    """
    random.seed(seed)
    
    for sim_idx, sim in enumerate(sims):
        T = len(sim)
        
        # Determine split index
        split_idx = int(T * split_ratio)
        
        # Define boundaries based on mode
        if mode == 'train':
            # Use first 80%. i and j must both be < split_idx
            start_bound = 0
            end_bound = split_idx 
        elif mode == 'val':
            # Use last 20%. i and j must both be >= split_idx
            start_bound = split_idx
            end_bound = T
        else:
            raise ValueError("Mode must be 'train' or 'val'")

        # Calculate effective length of this segment
        segment_len = end_bound - start_bound
        
        # If segment is too short to generate a pairs
        if segment_len < 2:
            print(f"Warning: Sim {sim_idx} segment too short for {mode} (len={segment_len}). Skipping.")
            continue
        
        count = 0
        attempts = 0
        max_attempts = num_pairs_per_sim * 10 
        
        while count < num_pairs_per_sim and attempts < max_attempts:
            attempts += 1
            
            # 1. Select 'i' within the allowed range
            # We subtract 2 from end_bound to ensure there is at least one frame for 'j'
            # (since j > i).
            i_max = end_bound - 2
            
            # Safety check if segment became too small due to -2
            if i_max < start_bound:
                break
                
            i = random.randint(start_bound, i_max)
            
            # 2. Select 'j'
            if max_dt is not None:
                # j can be at most end_bound - 1
                # j can be at most i + max_dt
                max_j_possible = min(end_bound - 1, i + random.randint(1, max_dt))
		#to generate graphs of specific timestep, change min(..., i + max_dt)
                
                # In edge cases (like end of validation), max_j might equal i if range is tight
                if max_j_possible <= i:
                    j = i + 1 
                else:
                    j = max_j_possible
            else:
                j = random.randint(i + 1, end_bound - 1)
                
            # Final bounds check (just to be safe)
            if j >= end_bound: 
                continue
            
            pair_signature = (sim_idx, i, j)
            
            if pair_signature in used_pairs_set:
                continue
            
            used_pairs_set.add(pair_signature)
            
            yield (sim_idx, i, j)
            count += 1


# Main Execution

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Configuration 
    RAW_DATA_PATH = PATH_OF_RAW_SIM_FILES
    PROCESSED_PATH_ROOT = DIRECTORY_WHERE_YOU_WANT_GRAPHS
    PROCESSED_TRAIN_PATH = os.path.join(PROCESSED_PATH_ROOT, 'train')
    PROCESSED_VAL_PATH = os.path.join(PROCESSED_PATH_ROOT, 'val')
    
    MAX_DT = 10
    DIST_CUTOFF = 6.287
    NUM_WORKERS = max(1, cpu_count() - 2)

    print(f"Starting preprocessing...")
    print(f"Raw data from: {RAW_DATA_PATH}")
    print(f"Processed data to: {PROCESSED_PATH_ROOT}")
    print(f"Using {NUM_WORKERS} workers.")
    
    os.makedirs(PROCESSED_TRAIN_PATH, exist_ok=True)
    os.makedirs(PROCESSED_VAL_PATH, exist_ok=True)

    #Load simulation objects
    print("Scanning/Loading simulation fileS")
    all_files = [
        os.path.join(RAW_DATA_PATH, f) for f in os.listdir(RAW_DATA_PATH) 
        if f.endswith('.txt') and f.startswith('dump')
    ]
    if not all_files:
        print(f"Error: No simulation files found in {RAW_DATA_PATH}. Exiting.")
        exit()
        
    sims_global.extend([LAMMPSLazySimulation(f) for f in all_files])
    sims_global = [s for s in sims_global if len(s) > 1]
    print(f"Loaded {len(sims_global)} valid simulation files.")

    # GLOBAL REGISTRY FOR PAIRS
    # This ensures uniqueness of pairs, though train/val are now index-separated.
    used_pairs_registry = set()

    # Process Training DatA
    print("\nProcessing training data")
    
    train_pairs_iter = generate_pairs_iter(
        sims=sims_global, 
        num_pairs_per_sim=4000, 
        max_dt=MAX_DT,
        seed=142,
        used_pairs_set=used_pairs_registry,
        mode='train',       
        split_ratio=0.8     
    )
    
    train_args_iter = (
        (sim_idx, i, j, PROCESSED_TRAIN_PATH, file_id, DIST_CUTOFF)
        for file_id, (sim_idx, i, j) in enumerate(train_pairs_iter)
    )

    with Pool(NUM_WORKERS) as pool:
        list(tqdm(pool.imap_unordered(process_and_save_pair, train_args_iter)))
        
    print(f"Training processing complete. Unique pairs used so far: {len(used_pairs_registry)}")

    # process Validation Data (Last 20% of each file)
    print("\nProcessing validation data (80-100% of sim files)")
    
    val_pairs_iter = generate_pairs_iter(
        sims=sims_global, 
        num_pairs_per_sim=1000, 
        max_dt=MAX_DT,
        seed=42,
        used_pairs_set=used_pairs_registry,
        mode='val',         
        split_ratio=0.8     
    )
    
    val_args_iter = (
        (sim_idx, i, j, PROCESSED_VAL_PATH, file_id, DIST_CUTOFF)
        for file_id, (sim_idx, i, j) in enumerate(val_pairs_iter)
    )
    
    with Pool(NUM_WORKERS) as pool:
        list(tqdm(pool.imap_unordered(process_and_save_pair, val_args_iter)))
        
    print(f"Validation processing complete. Total unique pairs (Train + Val): {len(used_pairs_registry)}")
    print("\n--- Preprocessing Finished ---")