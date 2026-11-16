import torch
import torch.nn as nn
import random
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torch.utils.data as data
from tqdm import tqdm
import argparse
import models as models
import numpy as np
import torch.jit
from copy import deepcopy
import os





class ModelNeth5(data.Dataset):
    def __init__(self):
        self.data_root = '/home/jczh2023/dataset/modelnet40_ply_hdf5_2048'
        self.npoints = 1024

        self.data_path = self.get_path(self.data_root, 'train')

        data, labels = self.load_h5py(self.data_path)

        self.data = np.concatenate(data)
        self.labels = np.concatenate(labels)
        print(len(self.data))
        self.permutation = np.arange(self.npoints)

    def get_path(self, root, type):
        import glob
        path_h5py_all = list()

        path_h5py = os.path.join(root, 'ply_data_%s*.h5' % type)
        paths = glob.glob(path_h5py)
        paths_sort = [os.path.join(root, 'ply_data_' + type + str(i) + '.h5') for i in range(len(paths))]
        path_h5py_all += paths_sort
        return path_h5py_all

    
    def load_h5py(self, path):
        import h5py
        all_data = []
        all_label = []
        for h5_name in path:
            f = h5py.File(h5_name, 'r+')
            data = f['data'][:].astype('float32')
            label = f['label'][:].astype('int64')
            all_data.append(data)
            all_label.append(label)
        return all_data, all_label
        

    def random_sample(self, pc, num):
        np.random.shuffle(self.permutation)
        pc = pc[self.permutation[:num]]
        return pc
        
    def __getitem__(self, idx):

        # data = self.random_sample(data, self.sample_points_num)
        # data = self.pc_norm(data)
        data = torch.from_numpy(self.data[idx]).float()
        label = torch.from_numpy(self.labels[idx]).float()
        return data, label

    def __len__(self):
        return len(self.data)




@torch.jit.script
def softmax_entropy(x: torch.Tensor, dim:int=-1) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(dim) * x.log_softmax(dim)).sum(dim)




def generate_intermediate_embeddings(source_model):
    def update_stats(x, count, mean, M2):
        count += 1
        delta = x - mean
        mean = mean + delta / count
        delta2 = x - mean
        M2 = M2 + delta * delta2
        return count, mean, M2

    def finalize_stats(count, mean, M2):
        if count < 2:
            # Not enough data points to compute variance
            return mean, torch.full_like(M2, float("nan"))
        variance = M2 / (count - 1)
        std = torch.sqrt(variance)
        return mean.cuda(), std.cuda()

    clean_dataloader = torch.utils.data.DataLoader(ModelNeth5(), batch_size=64, shuffle=False, drop_last=False)
    count = 0
    mean = torch.zeros(12, 384, dtype=float)
    M2 = torch.zeros(12, 384, dtype=float)
    for points, label in tqdm(clean_dataloader):
        points = points.cuda()
        with torch.no_grad():
            intermediates = source_model.forward_out_intermediate(points)
        intermediates = torch.stack(
            intermediates, dim=0
        )  # (num_layers, batch_size * tokens, emb_dim)

        for i in range(intermediates.shape[1]):
            x = intermediates[:, i, :]  # x has shape (L, C)
            count, mean, M2 = update_stats(x, count, mean, M2)
        # break

    return finalize_stats(count, mean, M2)


class PurgeGate(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.clean_intermediates_mean, self.clean_intermediates_std = (
                generate_intermediate_embeddings(self.model.cuda())
            )
        # self.clean_intermediates_mean, self.clean_intermediates_std = [], []
    
    @ torch.no_grad()
    def forward_and_adapt(self, points, label):
        self.model.eval()

        # reset batchnorm running stats
        # if args.BN_reset:
        for m in self.model.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.running_mean = None  # for original implementation of tent
                m.running_var = None  # for original implementation of tent
        purge_sizes = [0, 2, 4, 8, 16, 32]
        logits = []
        for i in range(len(purge_sizes)):

            with torch.no_grad():
                logits.append(
                    self.model.forward_prototype_purge(
                        points,
                        source_stats=(
                            self.clean_intermediates_mean,
                            self.clean_intermediates_std,
                        ),
                        layer_idx=[0],
                        purge_size=purge_sizes[i],
                    ).unsqueeze(1)
                )
            # elif args.method == "cls_purge":
            # with torch.no_grad():
            #     logits.append(
            #         self.model.forward_cls_purge(
            #             points,
            #             purge_size=purge_sizes[i],
            #         ).unsqueeze(1)
            #     )
        logits = torch.cat(logits, dim=1)
        entropy = softmax_entropy(logits, dim=-1)
        # entropy_list.append(entropy.mean().cpu())
        logits = logits[torch.arange(logits.shape[0]), entropy.argmin(dim=-1)]

        return logits, 0        


def setup_purge(model):
    return PurgeGate(model)