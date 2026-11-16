import torch
import torch.nn as nn
from pointnet2_ops import pointnet2_utils
import open3d as o3d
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
import scipy.io
import scipy.linalg
from utils import misc
import sklearn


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

def load_data_c(data_path,corruption,severity):
    if corruption == 'clean':
        DATA_DIR = os.path.join(data_path, 'data_' + corruption + '.npy')
    else:
        DATA_DIR = os.path.join(data_path, 'data_' + corruption + '_' +str(severity) + '.npy')
    # if corruption in ['occlusion']:
    #     LABEL_DIR = os.path.join(data_path, 'label_occlusion.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label
    
class ModelNetTest(data.Dataset):

    def __init__(self):
        # assert split == 'test'
        # print("Source "+split+" used.")
        self.data_path = '/home/jczh2023/dataset/modelnet40_c'
        self.severity = '5'
        self.corruption = 'clean'

        self.data, self.label = load_data_c(self.data_path, self.corruption, self.severity)
        # self.num_points = num_points
        self.partition =  'test'

    def __getitem__(self, item):
        pointcloud = self.data[item]#[:self.num_points]
        label = self.label[item]
        return pointcloud, label.item()

    def __len__(self):
        return self.data.shape[0]


class ShapeNetTest(data.Dataset):

    def __init__(self):
        # assert split == 'test'
        # print("Source "+split+" used.")
        self.data_path = '/home/jczh2023/dataset/shapenet_c/shapenetcore_c'
        self.severity = '5'
        self.corruption = 'clean'

        DATA_DIR = os.path.join(self.data_path, 'clean.npy')
   
        LABEL_DIR = os.path.join(self.data_path, 'label.npy')
        self.data = np.load(DATA_DIR)
        self.label = np.load(LABEL_DIR)
        # self.data, self.label = load_data_c(self.data_path, self.corruption, self.severity)
        # self.num_points = num_points
        self.partition =  'test'

    def __getitem__(self, item):
        pointcloud = self.data[item]#[:self.num_points]
        label = self.label[item]
        return pointcloud, label.item()

    def __len__(self):
        return self.data.shape[0]
        
@torch.no_grad()
class PosE_Geo(nn.Module):
    def __init__(self, in_dim, out_dim, alpha, beta):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta
        
    def forward(self, knn_xyz, knn_x):
        B, _, G, K = knn_xyz.shape
        feat_dim = self.out_dim // (self.in_dim * 2)

        feat_range = torch.arange(feat_dim).float().cuda()     
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)
        div_embed = torch.div(self.beta * knn_xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        position_embed = torch.stack([sin_embed, cos_embed], dim=5).flatten(4)
        position_embed = position_embed.permute(0, 1, 4, 2, 3).reshape(B, self.out_dim, G, K)

        # Weigh
        knn_x_w = knn_x + position_embed
        knn_x_w *= position_embed
        # no reweight
        # knn_x_w = knn_x
        return knn_x_w

@torch.no_grad()
def kernel(ker, X1, X2, gamma):
    K = None
    if not ker or ker == 'primal':
        K = X1
    elif ker == 'linear':
        if X2 is not None:
            K = sklearn.metrics.pairwise.linear_kernel(
                np.asarray(X1).T, np.asarray(X2).T)
        else:
            K = sklearn.metrics.pairwise.linear_kernel(np.asarray(X1).T)
    elif ker == 'rbf':
        if X2 is not None:
            K = sklearn.metrics.pairwise.rbf_kernel(
                np.asarray(X1).T, np.asarray(X2).T, gamma)
        else:
            K = sklearn.metrics.pairwise.rbf_kernel(
                np.asarray(X1).T, None, gamma)
    return K

@torch.no_grad()
class TCA:
    def __init__(self, kernel_type='primal', dim=200, lamb=1, gamma=1):
        '''
        Init func
        :param kernel_type: kernel, values: 'primal' | 'linear' | 'rbf'
        :param dim: dimension after transfer
        :param lamb: lambda value in equation
        :param gamma: kernel bandwidth for rbf kernel
        '''
        self.kernel_type = kernel_type
        self.dim = dim
        self.lamb = lamb
        self.gamma = gamma

    def fit(self, Xs, Xt):
        '''
        Transform Xs and Xt
        :param Xs: ns * n_feature, source feature
        :param Xt: nt * n_feature, target feature
        :return: Xs_new and Xt_new after TCA
        '''
        X = np.hstack((Xs.T, Xt.T))
        X /= np.linalg.norm(X, axis=0)
        m, n = X.shape
        ns, nt = len(Xs), len(Xt)
        e = np.vstack((1 / ns * np.ones((ns, 1)), -1 / nt * np.ones((nt, 1))))
        M = e * e.T
        M = M / np.linalg.norm(M, 'fro')
        H = np.eye(n) - 1 / n * np.ones((n, n))
        K = kernel(self.kernel_type, X, None, gamma=self.gamma)
        n_eye = m if self.kernel_type == 'primal' else n
        a, b = K @ M @ K.T + self.lamb * np.eye(n_eye), K @ H @ K.T
        w, V = scipy.linalg.eig(a, b)
        ind = np.argsort(w)
        A = V[:, ind[:self.dim]]
        Z = A.T @ K
        Z /= np.linalg.norm(Z, axis=0)

        Xs_new, Xt_new = Z[:, :ns].T, Z[:, ns:].T
        return Xs_new, Xt_new

    def fit_predict(self, Xs, Ys, Xt, Yt):
        '''
        Transform Xs and Xt, then make predictions on target using 1NN
        :param Xs: ns * n_feature, source feature
        :param Ys: ns * 1, source label
        :param Xt: nt * n_feature, target feature
        :param Yt: nt * 1, target label
        :return: Accuracy and predicted_labels on the target domain
        '''
        Xs_new, Xt_new = self.fit(Xs, Xt)
        clf = KNeighborsClassifier(n_neighbors=1)
        clf.fit(Xs_new, Ys.ravel())
        y_pred = clf.predict(Xt_new)
        acc = sklearn.metrics.accuracy_score(Yt, y_pred)

        return acc, y_pred

@torch.no_grad()
def index_points(points, idx):
    """
    Input:
        points: input points data, [B, N, C]
        idx: sample index data, [B, S]
    Return:
        new_points:, indexed points data, [B, S, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


@torch.no_grad()
class FPS_kNN(nn.Module):
    def __init__(self, group_num, k_neighbors):
        super().__init__()
        self.group_num = group_num
        self.k_neighbors = k_neighbors

    def forward(self, xyz, x):
        B, N, _ = xyz.shape

        # # grid sample
        # smp_points = []
        # test_point = o3d.geometry.PointCloud()
        # for i in range(B):
        #     tmp = xyz[i].permute(1,0)
        #     test_point.points, rs_idx = o3d.utility.voxel_down_sample_and_trace(xyz[i].cpu())
        #     smp_points.append(test_point.points)

        # # Random Sampling
        # rs_idx = torch.randperm(N)[:self.group_num].long().cuda().repeat(B, 1)
        # lc_xyz = index_points(xyz, rs_idx)
        # lc_x = index_points(x, rs_idx)

        # poission Sampling
        # sampler = PoissonDiskSampler(min_dist=0.1, max_attempts=30)
        # ps_idx = sampler.generate_poisson_disk_sample_indices(xyz, self.group_num).long()
        # lc_xyz = index_points(xyz, ps_idx)
        # lc_x = index_points(x, ps_idx)        
        
        # FPS
        fps_idx = pointnet2_utils.furthest_point_sample(xyz, self.group_num).long()
        lc_xyz = index_points(xyz, fps_idx)
        lc_x = index_points(x, fps_idx)

        # FPS modified
        # fps_idx = torch.stack([modified_fps_outlier_removal_torch(xyz[b], self.group_num) for b in range(B)], dim=0)
        # lc_xyz = index_points(xyz, fps_idx)
        # lc_x = index_points(x, fps_idx)

        # kNN
        knn_idx = knn_point(self.k_neighbors, xyz, lc_xyz)
        knn_xyz = index_points(xyz, knn_idx)
        knn_x = index_points(x, knn_idx)

        return lc_xyz, lc_x, knn_xyz, knn_x


# Local Geometry Aggregation
@torch.no_grad()
class LGA(nn.Module):
    def __init__(self, out_dim, alpha, beta):
        super().__init__()
        self.geo_extract = PosE_Geo(3, out_dim, alpha, beta)

    def forward(self, lc_xyz, lc_x, knn_xyz, knn_x):

        # Normalize x (features) and xyz (coordinates)
        mean_x = lc_x.unsqueeze(dim=-2)
        std_x = torch.std(knn_x - mean_x)

        mean_xyz = lc_xyz.unsqueeze(dim=-2)
        std_xyz = torch.std(knn_xyz - mean_xyz)

        knn_x = (knn_x - mean_x) / (std_x + 1e-5)
        knn_xyz = (knn_xyz - mean_xyz) / (std_xyz + 1e-5)

        # Feature Expansion
        B, G, K, C = knn_x.shape
        knn_x = torch.cat([knn_x, lc_x.reshape(B, G, 1, -1).repeat(1, 1, K, 1)], dim=-1)

        # Geometry Extraction
        knn_xyz = knn_xyz.permute(0, 3, 1, 2)
        knn_x = knn_x.permute(0, 3, 1, 2)
        knn_x_w = self.geo_extract(knn_xyz, knn_x)

        return knn_x_w

@torch.no_grad()
def knn_point(nsample, xyz, new_xyz):
    """
    Input:
        nsample: max sample number in local region
        xyz: all points, [B, N, C]
        new_xyz: query points, [B, S, C]
    Return:
        group_idx: grouped points index, [B, S, nsample]
    """
    sqrdists = square_distance(new_xyz, xyz)
    _, group_idx = torch.topk(sqrdists, nsample, dim=-1, largest=False, sorted=False)
    return group_idx


@torch.no_grad()
def square_distance(src, dst):
    """
    Calculate Euclid distance between each two points.
    src^T * dst = xn * xm + yn * ym + zn * zm；
    sum(src^2, dim=-1) = xn*xn + yn*yn + zn*zn;
    sum(dst^2, dim=-1) = xm*xm + ym*ym + zm*zm;
    dist = (xn - xm)^2 + (yn - ym)^2 + (zn - zm)^2
         = sum(src**2,dim=-1)+sum(dst**2,dim=-1)-2*src^T*dst
    Input:
        src: source points, [B, N, C]
        dst: target points, [B, M, C]
    Output:
        dist: per-point square distance, [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


# Pooling
@torch.no_grad()
class Pooling(nn.Module):
    def __init__(self, out_dim):
        super().__init__()
        self.out_transform = nn.Sequential(
                nn.BatchNorm1d(out_dim),
                nn.GELU())

    def forward(self, knn_x_w):
        # Feature Aggregation (Pooling)
        lc_x = knn_x_w.max(-1)[0] + knn_x_w.mean(-1)
        lc_x = self.out_transform(lc_x)
        return lc_x


@torch.no_grad()
class PosE_Initial(nn.Module):
    def __init__(self, in_dim, out_dim, alpha, beta):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.alpha, self.beta = alpha, beta

    def forward(self, xyz):
        B, _, N = xyz.shape    
        feat_dim = self.out_dim // (self.in_dim * 2)
        
        feat_range = torch.arange(feat_dim).float().cuda()     
        dim_embed = torch.pow(self.alpha, feat_range / feat_dim)
        div_embed = torch.div(self.beta * xyz.unsqueeze(-1), dim_embed)

        sin_embed = torch.sin(div_embed)
        cos_embed = torch.cos(div_embed)
        position_embed = torch.stack([sin_embed, cos_embed], dim=4).flatten(3)
        position_embed = position_embed.permute(0, 1, 3, 2).reshape(B, self.out_dim, N)
        
        return position_embed


@torch.no_grad()
class EncNP(nn.Module):  
    def __init__(self, input_points, num_stages, embed_dim, k_neighbors, alpha, beta):
        super().__init__()
        self.input_points = input_points
        self.num_stages = num_stages
        self.embed_dim = embed_dim
        self.alpha, self.beta = alpha, beta

        # Raw-point Embedding
        self.raw_point_embed = PosE_Initial(3, self.embed_dim, self.alpha, self.beta)

        self.FPS_kNN_list = nn.ModuleList() # FPS, kNN
        self.LGA_list = nn.ModuleList() # Local Geometry Aggregation
        self.Pooling_list = nn.ModuleList() # Pooling
        
        out_dim = self.embed_dim
        group_num = self.input_points

        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            out_dim = out_dim * 2
            group_num = group_num // 2
            self.FPS_kNN_list.append(FPS_kNN(group_num, k_neighbors))
            self.LGA_list.append(LGA(out_dim, self.alpha, self.beta))
            self.Pooling_list.append(Pooling(out_dim))


    def forward(self, xyz, x):

        # Raw-point Embedding
        x = self.raw_point_embed(x)

        # Multi-stage Hierarchy
        for i in range(self.num_stages):
            # FPS, kNN
            xyz, lc_x, knn_xyz, knn_x = self.FPS_kNN_list[i](xyz, x.permute(0, 2, 1))
            # Local Geometry Aggregation
            knn_x_w = self.LGA_list[i](xyz, lc_x, knn_xyz, knn_x)
            # Pooling
            x = self.Pooling_list[i](knn_x_w)

        # Global Pooling
        x = x.max(-1)[0] + x.mean(-1)

        return x


# Non-Parametric Network
@torch.no_grad()
class Point_NN(nn.Module):
    def __init__(self, input_points=1024, num_stages=4, embed_dim=72, k_neighbors=90, beta=1000, alpha=100):
        super().__init__()
        # Non-Parametric Encoder
        self.EncNP = EncNP(input_points, num_stages, embed_dim, k_neighbors, alpha, beta)


    def forward(self, x):
        # xyz: point coordinates
        # x: point features
        xyz = x.permute(0, 2, 1)

        # Non-Parametric Encoder
        x = self.EncNP(xyz, x)
        return x


@torch.no_grad()
def compute_source_feat():
    point_nn = Point_NN(num_stages=3,
                        embed_dim=72, k_neighbors=120,
                        alpha=1000, beta=100).cuda()
    point_nn.eval()
    print('==> Preparing data..')
    train_loader = DataLoader(ShapeNetTest(), batch_size=64, shuffle=False, drop_last=False)
                                             
    print('==> Constructing Memory Bank..')
    feature_memory, label_memory = [], []
    i = 0
    for points, labels in train_loader:
        points = misc.fps(points.cuda(), 1024)

        points = points.permute(0, 2, 1)
        # Pass through the Non-Parametric Encoder
        point_features = point_nn(points).detach().cpu()
        feature_memory.append(point_features)
        label_memory.append(labels.long())
        # if i==10:
        #     break
        # i += 1


    # Label Memory
    label_memory_ys = torch.cat(label_memory, dim=0)
    label_memory = F.one_hot(label_memory_ys).squeeze().float()


    # Feature Memory
    feature_memory = torch.cat(feature_memory, dim=0)
    feature_memory /= feature_memory.norm(dim=-1, keepdim=True)

    # Prototype
    feature_memory, label_memory = protoype_cal(feature_memory, label_memory_ys, label_memory.shape[1], herding = True)
    feature_memory.cuda()
    label_memory = label_memory.cuda()


    # feature_memory /= feature_memory.norm(dim=-1, keepdim=True)
    print('==> Saving Test Point Cloud Features..')
    return feature_memory, label_memory, point_nn


@torch.no_grad()
class BTFF3D(nn.Module):
    
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.feature_memory, self.label_memory, self.point_nn = compute_source_feat()

    @torch.no_grad()
    def forward_and_adapt(self, points, labels):
        self.model.eval()

        logits_source_curr = self.model(points).detach()
        # self.logits_source_list.append(logits_source)

        # Pass through the Non-Parametric Encoder
        test_features_curr = self.point_nn(points.permute(0,2,1))
        # self.label_domain_list.append(labels)


        # Feature
        # test_features = torch.cat(test_features, dim=0)
        test_features_curr /= test_features_curr.norm(dim=-1, keepdim=True)

        # logits_source_list = torch.cat(logits_source_list)
        # label_domain_list = torch.cat(label_domain_list)
        
        #  sperate batch test
        # bz = 128
        # n_batches = math.ceil(test_features.shape[0] / bz)

        # for counter in range(n_batches):
        # test_feature_curr = test_features[counter*bz : (counter+1)*bz]
        # logits_source_curr = logits_source_list[counter*bz : (counter+1)*bz]
        # Subspace learning

        feature_memory_aligned, test_features_aligned = self.feature_shift(test_features_curr)
        feature_memory_aligned = feature_memory_aligned.permute(1, 0)

        Sim = test_features_aligned @ feature_memory_aligned
        # print('==> Starting Predicition..')
        logits = (-205 * (1 - Sim)).exp() @ self.label_memory

        s_entropy = softmax_entropy(logits_source_curr).mean(0)
        nn_entropy = softmax_entropy(logits).mean(0)

        # Label Integrate
        p = 1 - (s_entropy / (s_entropy + nn_entropy))
        f_logits = (1 - p) * logits + p * logits_source_curr
        return f_logits, 0
        
        
    # # print("<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<")
    # print(f"Mean classification error source: {sum(error_list_source) / len(error_list_source):.2f}.")
    # print(f"Mean classification error mixed: {sum(error_list_mixed) / len(error_list_mixed):.2f}.")
    def feature_shift(self, test_features):
    # feature_memory_shift = coral_project.fit(feature_memory.cpu().numpy(), test_features.cpu().numpy())
    # feature_memory_shift = torch.tensor(feature_memory_shift, dtype=torch.float).cuda()
    # feature_memory_shift = feature_memory_shift.permute(1, 0)
    # feature_memory_shift, test_features_shift = jda_project.fit(feature_memory.cpu().numpy(), test_features.cpu().numpy())
    
        tca_project = TCA()
        feature_memory_shift, test_features_shift = tca_project.fit(self.feature_memory.detach().cpu().numpy(), test_features.detach().cpu().numpy())
        
        feature_memory_shift = torch.tensor(feature_memory_shift, dtype=torch.float).cuda()
        test_features_shift = torch.tensor(test_features_shift, dtype=torch.float).cuda()
        
        feature_memory_shift /= feature_memory_shift.norm(dim=-1, keepdim=True)
        test_features_shift /= test_features_shift.norm(dim=-1, keepdim=True)
        return feature_memory_shift, test_features_shift 


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

@torch.no_grad()
def mean_square_distance_batch(batch_vector1, vector2):
    squared_differences = (batch_vector1 - vector2)**2
    msd = torch.mean(squared_differences, dim=1)
    return msd
    
@torch.no_grad()
def protoype_cal(features, label, class_num, herding = True):
    prototye_list, label_memory_list = [], []
    for i in range(class_num):
        idx = torch.squeeze((label==i))
        mean_emb = features[idx].mean(0).unsqueeze(0)
        if herding:
            class_emb = features[idx]
            k = int(class_emb.shape[0]/4)
            _, closese_emb_index = torch.topk(mean_square_distance_batch(class_emb, torch.squeeze(mean_emb)), k, largest=False)
            prototye_list.append(class_emb[closese_emb_index])
            label_memory_list.append(torch.ones(k)*i)
        else:
            prototye_list.append(mean_emb)
            label_memory_list.append((torch.tensor(i).unsqueeze(0)))
    prototye_list = torch.cat(prototye_list, dim=0)
    # Label Memory
    label_memory_list = torch.cat(label_memory_list, dim=0).type(torch.LongTensor)
    label_memory_list = F.one_hot(label_memory_list).squeeze().float()
    return prototye_list, label_memory_list


def setup_btff3d(model):
    return BTFF3D(model)
