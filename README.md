# DEGNN: Efficient Distributed Mini-batch GNN Training with Decentralized Batch Processing

## Quick Start
To run DEGNN, use the script located in `scripts/`. 

For example, execute the following command:
```bash
bash scripts/Reddit.sh
```
This command will first download the Reddit dataset, partition it according to the number of distributed ranks, and then initiate the training process.

## Instructions

### Environment Setup
We recommend using Conda to set up the running environment. A `spec-list.txt` file is provided to facilitate the creation of the Conda environment. You can create the environment by executing:
```bash
conda create --name degnn --file spec-list.txt
```

### Training Configuration
The core training code is located in the `chunkgnn_opt/` directory, where `train.Trainer` outlines the DEGNN training procedure for each rank.

Hydra is used for configuring the runtime settings, which are found in `chunkgnn_opt/conf/`. You can modify the training settings by editing the Hydra configuration files or by providing overridden configurations in the execution script.
## Citation
If you find DEGNN useful in your research, please cite our paper:
```bibtex
@article{li2026degnn,
  title   = {Efficient Distributed Mini-Batch {GNN} Training With Decentralized Batch Processing},
  author  = {Li, Hongzheng and Lou, Siyu and Shao, Yingxia and Li, Yawen and Zhang, Lixing and Yin, Hongbo and Zhang, Wentao},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  volume  = {38},
  number  = {11},
  pages   = {7430--7444},
  year    = {2026},
  doi     = {10.1109/TKDE.2026.3721629}
}
```
