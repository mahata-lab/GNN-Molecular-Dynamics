## AlloyMD: Graph Neural Networks for Molecular Dynamics Trajectory Prediction



AlloyMD is a PyTorch-based Graph Neural Network (GNN) framework designed to predict the future positions of atoms in molecular dynamics (MD) simulations. By learning from historical simulation data (LAMMPS dumps), the model predicts atomic trajectories over variable time horizons, (Δt), using a custom attention-based message-passing architecture.

Additional info regarding the code, architecture, and results can be found in our Arxiv pre-print, "Toward Generalizable Surrogate Models for Molecular Dynamics via Graph Neural Networks": https://arxiv.org/abs/2512.21822



#### Repository Structure



###### GraphBuilding\_v3.py: 

Data Preprocessing. Converts raw LAMMPS dump files into PyTorch Geometric graph data (.pt files). Handles train/val splitting and "lazy" loading of massive text files.



###### TrainingGNN\_MultiGPU.py:

Model Training. Contains the training loop, distributed data parallel (DDP) setup for multi-GPU training, and logging logic.



###### GNN Inference.py: 

Inference \& Evaluation. Loads a trained checkpoint to make predictions on specific graph samples and calculates error metrics (MSE).



##### Installation \& Requirements



run
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install torch\_geometric pyg\_lib torch\_scatter torch\_sparse torch\_cluster torch\_spline\_conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
pip install numpy tqdm



Note: Ensure your CUDA version matches the PyTorch installation.

#### 

#### Usage Workflow



Before training, raw LAMMPS simulation data must be converted into graph objects. The script GraphBuilding\_v3.py scans simulation files, indexes them for memory efficiency, and generates training pairs.



run
python GraphBuilding\_v3.py



###### Configure


RAW\_DATA\_PATH: Directory containing .txt LAMMPS dump files.

PROCESSED\_PATH\_ROOT: Output directory for .pt files.

MAX\_DT: Maximum timesteps into the future to predict (default: 10).



The training script TrainingGNN\_MultiGPU.py is built for multi-GPU environments using DistributedDataParallel (DDP).



run
torchrun --nproc\_per\_node=4 TrainingGNN\_MultiGPU.py



(Replace 4 with your number of GPUs)



#### Inference \& Eval



To test the model on specific samples, use GNN Inference.py. This script loads a saved checkpoint and a specific graph file to compare the predicted positions against the ground truth. For pure inference, i.e. use graphs of current frame to predict future frame, you can modify the GraphBuilding\_v3.py file in the following way to generate graphs that only hold the current frame:

1. In the make\_graph() function, you must remove the arguments and tensor creation related to the "future" targets. This means removing the target\_pos\_tensor and target\_vel\_tensor. You will also return the Data() object without y\_pos.
2. In the process\_and\_save\_pair() function, you need to remove the reading of the second timestep (raw\_data\_j) and the calculation of dt.
3. Finally, update the generator function generate\_pairs\_iter() to simply iterate over every valid i in the file.



run
python "GNN Inference.py"



The script prints the actual future positions, the shape of the tensors, and the predicted positions, followed by the Mean Squared Error (MSE) loss. If



