from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import os


import PIL
import torchvision.transforms as transforms
from time import time
import logging
from torchvision.transforms import InterpolationMode
from typing import List, Tuple
import math
import torch.nn.functional as F
from torchvision.datasets import ImageFolder
import timm
from tqdm import tqdm
import gc
from torchvision.datasets import VisionDataset, CIFAR10, CIFAR100
from torch.utils.data import DataLoader, Dataset
import numpy as np
import torch.utils.data as data
from utils import misc


logger = logging.getLogger(__name__)

    
class DORA_ALIGN(nn.Module):
    def __init__(self, model, optimizer, steps=1, episodic=False, lamda=1.0):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        assert steps > 0, "vida requires >= 1 step(s) to forward and update"
        self.episodic = episodic
        self.lamda = lamda
        self.train_info = None

    # def forward(self, x):
    #     if self.episodic:
    #         self.reset()

    #     for _ in range(self.steps):
    #         outputs = self.forward_and_adapt(x, self.model, self.optimizer)

    #     return outputs
    
    @torch.enable_grad()
    def forward_and_adapt(self, x, label):
        accum_steps = 1
        # split_x = torch.chunk(x, accum_steps, dim=0)
        # total_output = []

        self.optimizer.zero_grad()

        # for sub_x in split_x:
            # sub_x = sub_x.cuda()
        output, cls_features = self.model(x)
        # print(output)
        # input()
        batch_std, batch_mean = torch.std_mean(cls_features, dim=0)

        std_loss = torch.norm(batch_std - self.train_info[0].cuda(), p=2)
        mean_loss = torch.norm(batch_mean - self.train_info[1].cuda(), p=2)
        loss = self.lamda * std_loss + mean_loss

        (loss / accum_steps).backward()
        # output = self.model.forward_head(features)
            # total_output.append(output)

        self.optimizer.step()
        self.optimizer.zero_grad()
        return output, 0
        # return torch.cat(total_output, dim=0)

    @torch.enable_grad()
    def forward_inference(self, x):
        output, cls_features = self.model(x)
        return output
    
    def obtain_src_stat(self, source_model, num_samples=3000):
        net = source_model.eval().cuda()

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
                perm = torch.randperm(pc.shape[0])
                pc = pc[perm[:num]]
                return pc
                
            def __getitem__(self, idx):

                # data = self.random_sample(self.data, self.sample_points_num)
                # data = self.pc_norm(data)
                data = torch.from_numpy(self.data[idx]).float()
                data = self.random_sample(data, self.npoints)
                label = torch.from_numpy(self.labels[idx]).float()
                return data, label

            def __len__(self):
                return len(self.data)

        class ShapeNeth5(data.Dataset):
            def __init__(self):
                self.data_root = '/home/jczh2023/dataset/shapenetcorev2_hdf5_2048'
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

                path_h5py = os.path.join(root, '%s*.h5' % type)
                paths = glob.glob(path_h5py)
                paths_sort = [os.path.join(root, type + str(i) + '.h5') for i in range(len(paths))]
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


        dataset = ModelNeth5()
        # dataset = ShapeNeth5()
        loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=4)

        features = []
        num = 0
        with torch.no_grad():
            for pts, _ in tqdm(loader):
                pts = misc.fps(pts.cuda(), 1024)

                # print(pts.shape)
                # print(torch.mean(pts[0], axis=0))
                # print(torch.max(torch.sqrt(torch.sum(pts[0]**2, axis=1))))
                # input()
                out, feat = net(pts.cuda())
                # print(out)
                ent = -torch.sum(F.softmax(out, dim=1) * F.log_softmax(out, dim=1), dim=1)
                selected = torch.where(ent < math.log(40)/2 - 1)[0]
                # print(ent.max())
                # print(ent.min())
                # print(selected)
                # input()
                features.append(feat[selected])
                num += len(selected)
                if num >= num_samples:
                    break

        features = torch.cat(features, dim=0)[:num_samples]
        print(f"[INFO] Source Statistics computed with {features.shape[0]} examples.")
        self.train_info = torch.std_mean(features, dim=0)

        del features
        del net
        gc.collect()
        torch.cuda.empty_cache()
        return self.train_info

    
    
        
@torch.jit.script
def softmax_entropy_align(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    temprature = 1
    x = x/ temprature
    x = -(x.softmax(1) * x.log_softmax(1)).sum(1)
    return x

    
def copy_model_and_optimizer_align(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer_align(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=True)
    optimizer.load_state_dict(optimizer_state)


def configure_model_qkvom_align(model):
    for param in model.parameters():
        param.requires_grad = False
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.cpu()
    hra_params, names = inject_hra_qkvom(model, 14)
    # if cfg.TEST.ckpt != None:
    #     checkpoint = torch.load(cfg.TEST.ckpt)
    #     model.load_state_dict(checkpoint, strict=True)
    #     logger.info('load warmup ckpt successful')
    model.to(device)
    model.train()
    for p in hra_params:
        p.requires_grad = True
    return model, hra_params


class HRAInjectedLinear(nn.Module):
    def __init__(self, in_features, out_features, r=8, weight=None, bias=None):
        super().__init__()
        self.r = r
        self.in_features = in_features
        self.out_features = out_features

        m = weight.norm(p=2, dim=1, keepdim=True)
        unit_w = weight / (m+1e-8)
        # unit_w = weight / m
        if (m == 0).any():
            print('init 0')
            # raise ValueError("Fatal Error: Zero norm detected in pre-trained weights during initialization!")

        self.m = nn.Parameter(m, requires_grad=True)
        self.unit_w = nn.Parameter(unit_w, requires_grad=False)

        half_u = torch.zeros(in_features, r // 2)
        nn.init.kaiming_uniform_(half_u, a=math.sqrt(5))
        self.hra_u = nn.Parameter(torch.repeat_interleave(half_u, 2, dim=1), requires_grad=True)

        if bias is not None:
            self.bias = nn.Parameter(bias, requires_grad=False)
        else:
            self.register_parameter("bias", None)

    def apply_chain_reflection(self, mat):
        for i in range(self.r):
            u = self.hra_u[:, i].view(-1, 1)
            u = u / u.norm(dim=0, keepdim=True)
            mat = mat - 2 * (mat @ u) @ u.t()
            # u = self.hra_u[:, i].view(-1, 1)
            # u = u / (u.norm(dim=0, keepdim=True) + 1e-8) 
            # # 或者： u = torch.nn.functional.normalize(u, p=2, dim=0, eps=1e-8)
            # mat = mat - 2 * (mat @ u) @ u.t()
            if (u.norm(dim=0, keepdim=True) == 0).any():
                print('norm 0')
                # raise RuntimeError(f"Fatal Error: Zero norm detected in HRA direction vector 'u' at chain step {i}!")

        return mat

    def forward(self, x):
        rotated_unit = self.apply_chain_reflection(self.unit_w)
        final_weight = self.m * rotated_unit
        outputs = F.linear(x, final_weight, self.bias)
        if torch.isnan(outputs).any():
            print('nan!!!')
            input()
        return outputs

def inject_hra_qkvom(model: nn.Module, r: int = 8) -> Tuple[List[nn.Parameter], List[str]]:
    require_grad_params = []
    names = []

    for module_name, module in model.named_modules():
        if module.__class__.__name__ == "Attention" or "Attention" in module_name:
            if hasattr(module, 'qkv') and hasattr(module, 'proj'):
                # 处理 QKV
                qkv = module.qkv
                in_features = qkv.in_features
                out_features = qkv.out_features
                bias = qkv.bias is not None
                qkv_weight = qkv.weight.data.clone()
                qkv_bias = qkv.bias.data.clone() if bias else None

                head_dim = out_features // 3
                q_weight = qkv_weight[:head_dim]
                k_weight = qkv_weight[head_dim:2 * head_dim]
                v_weight = qkv_weight[2 * head_dim:]

                q_bias = qkv_bias[:head_dim] if bias else None
                k_bias = qkv_bias[head_dim:2 * head_dim] if bias else None
                v_bias = qkv_bias[2 * head_dim:] if bias else None

                q_proj = HRAInjectedLinear(in_features, head_dim, r=r, weight=q_weight, bias=q_bias)
                k_proj = HRAInjectedLinear(in_features, head_dim, r=r, weight=k_weight, bias=k_bias)
                v_proj = HRAInjectedLinear(in_features, head_dim, r=r, weight=v_weight, bias=v_bias)

                class HRAQKVWrapper(nn.Module):
                    def __init__(self, q_proj, k_proj, v_proj):
                        super().__init__()
                        self.q = q_proj
                        self.k = k_proj
                        self.v = v_proj

                    def forward(self, x):
                        return torch.cat([self.q(x), self.k(x), self.v(x)], dim=-1)

                module.qkv = HRAQKVWrapper(q_proj, k_proj, v_proj)

                for proj, name_suffix in [(q_proj, "q"), (k_proj, "k"), (v_proj, "v")]:
                    require_grad_params.append(proj.hra_u)
                    names.append(module_name + f".qkv.{name_suffix}.hra_u")

                    require_grad_params.append(proj.m)
                    names.append(module_name + f".qkv.{name_suffix}.m")

                # 处理 attention 的输出投影 proj
                proj = module.proj
                proj_weight = proj.weight.data.clone()
                proj_bias = proj.bias.data.clone() if bias else None

                o_proj = HRAInjectedLinear(proj.in_features, proj.out_features, r=r,
                                           weight=proj_weight, bias=proj_bias)
                module.proj = o_proj

                require_grad_params.append(o_proj.hra_u)
                names.append(module_name + f".proj.hra_u")

                require_grad_params.append(o_proj.m)
                names.append(module_name + f".proj.m")
                
        if module.__class__.__name__ == "Mlp" or "mlp" in module_name:
            for fc_name in ["fc1", "fc2"]:
                if hasattr(module, fc_name):
                    fc = getattr(module, fc_name)
                    if isinstance(fc, nn.Linear):
                        fc_weight = fc.weight.data.clone()
                        fc_bias = fc.bias.data.clone() if fc.bias is not None else None

                        hra_fc = HRAInjectedLinear(fc.in_features, fc.out_features, r=r,
                                                   weight=fc_weight, bias=fc_bias)
                        setattr(module, fc_name, hra_fc)

                        require_grad_params.append(hra_fc.hra_u)
                        names.append(module_name + f".{fc_name}.hra_u")
                        require_grad_params.append(hra_fc.m)
                        names.append(module_name + f".{fc_name}.m")
    return require_grad_params, names

def setup_optimizer(params):

    print(f"lr={8e-5:.8f}, rank={14:d}, lamda={1.0:.2f}")

    return torch.optim.AdamW(params,
                lr=8e-5,
                betas=(0.9, 0.999),
                weight_decay=0.)
    # else:
    #     raise NotImplementedError


def setup_paid(model):
    global train_info
    source_model = deepcopy(model)
    model, dora_param = configure_model_qkvom_align(model)
    optimizer = setup_optimizer(dora_param)
    # optimizer = None
    dora_model = DORA_ALIGN(model, optimizer,
                           steps=1,
                           episodic=False,
                           lamda=1.0
                           )
    # logger.info(f"model for adaptation: %s", model.vit)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total trainable parameters: {total_params:,}")
    
    # if train_info is not None:
    #     dora_model.train_info = train_info
    #     logger.info("Loaded existing global train_info.")
    # else:
    train_info_capture = dora_model.obtain_src_stat(source_model,
        num_samples=3000
    )
    dora_model.train_info = train_info_capture
    logger.info("Obtained new train_info and saved globally.")

    return dora_model