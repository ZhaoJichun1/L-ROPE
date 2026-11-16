import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from timm.models.layers import DropPath, trunc_normal_
import numpy as np
from .build import MODELS
from utils import misc
from utils.checkpoint import get_missing_parameters_message, get_unexpected_parameters_message
from utils.logger import *
import random
from knn_cuda import KNN
from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
from copy import deepcopy



class Encoder(nn.Module):   ## Embedding module
    def __init__(self, encoder_channel):
        super().__init__()
        self.encoder_channel = encoder_channel
        self.first_conv = nn.Sequential(
            nn.Conv1d(3, 128, 1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Conv1d(128, 256, 1)
        )
        self.second_conv = nn.Sequential(
            nn.Conv1d(512, 512, 1),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, self.encoder_channel, 1)
        )

    def forward(self, point_groups):
        '''
            point_groups : B G N 3
            -----------------
            feature_global : B G C
        '''
        bs, g, n , _ = point_groups.shape
        point_groups = point_groups.reshape(bs * g, n, 3)
        # encoder
        feature = self.first_conv(point_groups.transpose(2,1))  # BG 256 n
        feature_global = torch.max(feature,dim=2,keepdim=True)[0]  # BG 256 1
        feature = torch.cat([feature_global.expand(-1,-1,n), feature], dim=1)# BG 512 n
        feature = self.second_conv(feature) # BG 1024 n
        feature_global = torch.max(feature, dim=2, keepdim=False)[0] # BG 1024
        return feature_global.reshape(bs, g, self.encoder_channel)


class Group(nn.Module):  # FPS + KNN
    def __init__(self, num_group, group_size):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        # fps the centers out
        center = misc.fps(xyz, self.num_group) # B G 3
        # knn to get the neighborhood
        _, idx = self.knn(xyz, center) # B G M
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center




class SimpleNoiseFilter(nn.Module):
    """
    Simple geometric noise filtering:
    - isolate points by nearest neighbor distance
    """
    def __init__(self, k=2, alpha=2.5):
        """
        k:     use kNN, k=2 means nearest neighbor
        alpha: threshold factor
        """
        super().__init__()
        self.k = k
        self.alpha = alpha
        self.knn = KNN(k=k, transpose_mode=True)

    def forward(self, xyz):
        """
        xyz: B N 3
        return:
            mask: B N (True = keep, False = noise)
            nn_dist: B N (for debug / visualization)
        """
        B, N, _ = xyz.shape

        # self-knn
        _, idx = self.knn(xyz, xyz)  # B N k

        # take nearest neighbor excluding itself
        idx = idx[:, :, 1]  # B N

        idx_base = torch.arange(B, device=xyz.device).view(-1, 1) * N
        idx = idx + idx_base

        neighbor = xyz.view(B * N, 3)[idx.view(-1)]
        neighbor = neighbor.view(B, N, 3)

        nn_dist = torch.norm(xyz - neighbor, dim=-1)  # B N

        # robust threshold (batch-wise)
        mean = nn_dist.mean(dim=1, keepdim=True)
        std = nn_dist.std(dim=1, keepdim=True)

        thresh = mean + self.alpha * std

        mask = nn_dist < thresh
        return mask, nn_dist



def filter_xyz(xyz, mask, min_points=128):
    """
    xyz:  B N 3
    mask: B N
    return:
        xyz_filtered: list of tensors, each (Ni, 3)
    """
    B, N, _ = xyz.shape
    xyz_list = []

    for b in range(B):
        kept = xyz[b][mask[b]]
        # safety: avoid empty or too small
        # Fall back to the original cloud when filtering leaves too few points.
        if kept.size(0) < min_points:
            kept = xyz[b]
        xyz_list.append(kept)

    return xyz_list


def vanilla_fps(xyz, num_group, seed=42):
    """
    xyz: B N 3
    return: center B G 3
    """
    B, N, _ = xyz.shape
    device = xyz.device

    centroids = torch.zeros(B, num_group, dtype=torch.long, device=device)
    dist = torch.full((B, N), 1e10, device=device)

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    farthest = torch.randint(0, N, (B,), generator=g, device=device)

    for i in range(num_group):
        centroids[:, i] = farthest
        centroid = xyz[torch.arange(B), farthest]  # B 3
        d = torch.norm(xyz - centroid[:, None, :], dim=-1)
        dist = torch.minimum(dist, d)
        farthest = torch.argmax(dist, dim=1)

    # print(xyz.shape)
    # print(centroids.shape)
    # input()
    center = xyz.gather(
        1, centroids.unsqueeze(-1).expand(-1, -1, 3)
    )

    return center, centroids


def fps_on_filtered(xyz_list, num_group, seed=42):
    centers = []
    idx_list = []
    for pts in xyz_list:
        pts = pts.unsqueeze(0)  # 1 Ni 3
        c, idx = vanilla_fps(pts, num_group, seed=seed)  # 1 G 3
        # c = misc.fps(pts, num_group)
        centers.append(c)
        idx_list.append(idx)
    return torch.cat(centers, dim=0), idx_list


class GroupFilter(nn.Module):  # FPS + KNN
    def __init__(self, num_group, group_size, k=2, alpha=2.5, min_points=128, fps_seed=42):
        super().__init__()
        self.num_group = num_group
        self.group_size = group_size
        self.knn = KNN(k=self.group_size, transpose_mode=True)
        if not isinstance(k, int) or k < 2:
            raise ValueError('group_filter.k must be an integer >= 2')
        if not isinstance(min_points, int) or min_points < 1:
            raise ValueError('group_filter.min_points must be a positive integer')
        self.min_points = min_points
        self.fps_seed = fps_seed
        self.noise_filter = SimpleNoiseFilter(k=k, alpha=alpha)

    def forward(self, xyz):
        '''
            input: B N 3
            ---------------------------
            output: B G M 3
            center : B G 3
        '''
        batch_size, num_points, _ = xyz.shape
        # Choose FPS centers from filtered points, then query KNN on the original cloud.
        mask, nn_dist = self.noise_filter(xyz)
        xyz_list = filter_xyz(xyz, mask, min_points=self.min_points)
        # fps the centers out
        center, c_idx = fps_on_filtered(xyz_list, self.num_group, seed=self.fps_seed) # B G 3
        # knn to get the neighborhood
        _, idx = self.knn(xyz, center) # B G M
        assert idx.size(1) == self.num_group
        assert idx.size(2) == self.group_size
        idx_base = torch.arange(0, batch_size, device=xyz.device).view(-1, 1, 1) * num_points
        idx = idx + idx_base
        idx = idx.view(-1)
        neighborhood = xyz.view(batch_size * num_points, -1)[idx, :]
        neighborhood = neighborhood.view(batch_size, self.num_group, self.group_size, 3).contiguous()
        # normalize
        neighborhood = neighborhood - center.unsqueeze(2)
        return neighborhood, center


## Transformers
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        # (q, k, v) = self.qkv(x)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)
        # B*head*Group+1*C
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        self.last_attn = attn.detach()  

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)

        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        
    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        self.attn_feat = deepcopy(x.detach())
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class TransformerEncoder(nn.Module):
    def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
        super().__init__()
        
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, 
                drop_path = drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
                )
            for i in range(depth)])

    def forward(self, x, pos):
        for _, block in enumerate(self.blocks):
            x = block(x + pos)
        return x


class TransformerDecoder(nn.Module):
    def __init__(self, embed_dim=384, depth=4, num_heads=6, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1, norm_layer=nn.LayerNorm):
        super().__init__()
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate,
                drop_path=drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
            )
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.head = nn.Identity()

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x, pos, return_token_num):
        for _, block in enumerate(self.blocks):
            x = block(x + pos)

        x = self.head(self.norm(x[:, -return_token_num:]))  # only return the mask tokens predict pixel
        return x


# Pretrain model
class MaskTransformer(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config
        # define the transformer argparse
        self.mask_ratio = config.transformer_config.mask_ratio 
        self.trans_dim = config.transformer_config.trans_dim
        self.depth = config.transformer_config.depth 
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.num_heads = config.transformer_config.num_heads 
        print_log(f'[args] {config.transformer_config}', logger = 'Transformer')
        # embedding
        self.encoder_dims =  config.transformer_config.encoder_dims
        self.encoder = Encoder(encoder_channel = self.encoder_dims)

        self.mask_type = config.transformer_config.mask_type

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim),
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim = self.trans_dim,
            depth = self.depth,
            drop_path_rate = dpr,
            num_heads = self.num_heads,
        )

        self.norm = nn.LayerNorm(self.trans_dim)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _mask_center_block(self, center, noaug=False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()
        # mask a continuous part
        mask_idx = []
        for points in center:
            # G 3
            points = points.unsqueeze(0)  # 1 G 3
            index = random.randint(0, points.size(1) - 1)
            distance_matrix = torch.norm(points[:, index].reshape(1, 1, 3) - points, p=2,
                                         dim=-1)  # 1 1 3 - 1 G 3 -> 1 G

            idx = torch.argsort(distance_matrix, dim=-1, descending=False)[0]  # G
            ratio = self.mask_ratio
            mask_num = int(ratio * len(idx))
            mask = torch.zeros(len(idx))
            mask[idx[:mask_num]] = 1
            mask_idx.append(mask.bool())

        bool_masked_pos = torch.stack(mask_idx).to(center.device)  # B G

        return bool_masked_pos

    def _mask_center_rand(self, center, noaug = False):
        '''
            center : B G 3
            --------------
            mask : B G (bool)
        '''
        B, G, _ = center.shape
        # skip the mask
        if noaug or self.mask_ratio == 0:
            return torch.zeros(center.shape[:2]).bool()

        self.num_mask = int(self.mask_ratio * G)

        overall_mask = np.zeros([B, G])
        for i in range(B):
            mask = np.hstack([
                np.zeros(G-self.num_mask),
                np.ones(self.num_mask),
            ])
            np.random.shuffle(mask)
            overall_mask[i, :] = mask
        overall_mask = torch.from_numpy(overall_mask).to(torch.bool)

        return overall_mask.to(center.device) # B G

    def forward(self, neighborhood, center, noaug = False):
        # generate mask
        if self.mask_type == 'rand':
            bool_masked_pos = self._mask_center_rand(center, noaug = noaug) # B G
        else:
            bool_masked_pos = self._mask_center_block(center, noaug = noaug)

        group_input_tokens = self.encoder(neighborhood)  #  B G C

        batch_size, seq_len, C = group_input_tokens.size()

        x_vis = group_input_tokens[~bool_masked_pos].reshape(batch_size, -1, C)
        # add pos embedding
        # mask pos center
        masked_center = center[~bool_masked_pos].reshape(batch_size, -1, 3)
        pos = self.pos_embed(masked_center)

        # transformer
        x_vis = self.blocks(x_vis, pos)
        x_vis = self.norm(x_vis)

        return x_vis, bool_masked_pos


@MODELS.register_module()
class Point_MAE(nn.Module):
    def __init__(self, config):
        super().__init__()
        print_log(f'[Point_MAE] ', logger ='Point_MAE')
        self.config = config
        self.trans_dim = config.transformer_config.trans_dim
        self.MAE_encoder = MaskTransformer(config)
        self.group_size = config.group_size
        self.num_group = config.num_group
        self.drop_path_rate = config.transformer_config.drop_path_rate
        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.decoder_pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        self.decoder_depth = config.transformer_config.decoder_depth
        self.decoder_num_heads = config.transformer_config.decoder_num_heads
        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.decoder_depth)]
        self.MAE_decoder = TransformerDecoder(
            embed_dim=self.trans_dim,
            depth=self.decoder_depth,
            drop_path_rate=dpr,
            num_heads=self.decoder_num_heads,
        )

        print_log(f'[Point_MAE] divide point cloud into G{self.num_group} x S{self.group_size} points ...', logger ='Point_MAE')
        self.group_divider = Group(num_group = self.num_group, group_size = self.group_size)

        # prediction head
        self.increase_dim = nn.Sequential(
            # nn.Conv1d(self.trans_dim, 1024, 1),
            # nn.BatchNorm1d(1024),
            # nn.LeakyReLU(negative_slope=0.2),
            nn.Conv1d(self.trans_dim, 3*self.group_size, 1)
        )

        trunc_normal_(self.mask_token, std=.02)
        self.loss = config.loss
        # loss
        self.build_loss_func(self.loss)

    def build_loss_func(self, loss_type):
        if loss_type == "cdl1":
            self.loss_func = ChamferDistanceL1().cuda()
        elif loss_type =='cdl2':
            self.loss_func = ChamferDistanceL2().cuda()
        else:
            raise NotImplementedError
            # self.loss_func = emd().cuda()


    def forward(self, pts, vis = False, **kwargs):
        neighborhood, center = self.group_divider(pts)

        x_vis, mask = self.MAE_encoder(neighborhood, center)
        B,_,C = x_vis.shape # B VIS C

        pos_emd_vis = self.decoder_pos_embed(center[~mask]).reshape(B, -1, C)

        pos_emd_mask = self.decoder_pos_embed(center[mask]).reshape(B, -1, C)

        _,N,_ = pos_emd_mask.shape
        mask_token = self.mask_token.expand(B, N, -1)
        x_full = torch.cat([x_vis, mask_token], dim=1)
        pos_full = torch.cat([pos_emd_vis, pos_emd_mask], dim=1)

        x_rec = self.MAE_decoder(x_full, pos_full, N)

        B, M, C = x_rec.shape
        rebuild_points = self.increase_dim(x_rec.transpose(1, 2)).transpose(1, 2).reshape(B * M, -1, 3)  # B M 1024

        gt_points = neighborhood[mask].reshape(B*M,-1,3)
        loss1 = self.loss_func(rebuild_points, gt_points)

        if vis: #visualization
            vis_points = neighborhood[~mask].reshape(B * (self.num_group - M), -1, 3)
            full_vis = vis_points + center[~mask].unsqueeze(1)
            full_rebuild = rebuild_points + center[mask].unsqueeze(1)
            full = torch.cat([full_vis, full_rebuild], dim=0)
            # full_points = torch.cat([rebuild_points,vis_points], dim=0)
            full_center = torch.cat([center[mask], center[~mask]], dim=0)
            # full = full_points + full_center.unsqueeze(1)
            ret2 = full_vis.reshape(-1, 3).unsqueeze(0)
            ret1 = full.reshape(-1, 3).unsqueeze(0)
            # return ret1, ret2
            return ret1, ret2, full_center
        else:
            return loss1



@MODELS.register_module()
class PointTransformer(nn.Module):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth
        self.drop_path_rate = config.drop_path_rate
        self.cls_dim = config.cls_dim
        self.num_heads = config.num_heads

        self.group_size = config.group_size
        self.num_group = config.num_group
        self.encoder_dims = config.encoder_dims

        use_fps_filter = config.get('use_fps_filter', True)
        if not isinstance(use_fps_filter, bool):
            raise ValueError('model.use_fps_filter must be a boolean')
        if use_fps_filter:
            self.group_divider = GroupFilter(
                num_group=self.num_group, group_size=self.group_size,
                **dict(config.get('group_filter', {})))
        else:
            self.group_divider = Group(
                num_group=self.num_group, group_size=self.group_size)


        self.encoder = Encoder(encoder_channel=self.encoder_dims)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
        self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))

        self.pos_embed = nn.Sequential(
            nn.Linear(3, 128),
            nn.GELU(),
            nn.Linear(128, self.trans_dim)
        )

        dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
        self.blocks = TransformerEncoder(
            embed_dim=self.trans_dim,
            depth=self.depth,
            drop_path_rate=dpr,
            num_heads=self.num_heads,
        )

        self.norm = nn.LayerNorm(self.trans_dim)

        self.cls_head_finetune = nn.Sequential(
                nn.Linear(self.trans_dim * 2, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.5),
                nn.Linear(256, self.cls_dim)
            )

        self.build_loss_func()

        trunc_normal_(self.cls_token, std=.02)
        trunc_normal_(self.cls_pos, std=.02)

    def build_loss_func(self):
        self.loss_ce = nn.CrossEntropyLoss()

    def get_loss_acc(self, ret, gt):
        loss = self.loss_ce(ret, gt.long())
        pred = ret.argmax(-1)
        acc = (pred == gt).sum() / float(gt.size(0))
        return loss, acc * 100

    def load_model_from_ckpt(self, bert_ckpt_path):
        if bert_ckpt_path is not None:
            ckpt = torch.load(bert_ckpt_path)
            base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

            for k in list(base_ckpt.keys()):
                if k.startswith('MAE_encoder'):
                    base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('base_model'):
                    base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
                    del base_ckpt[k]
                elif k.startswith('class_head'):
                    base_ckpt['cls_head_finetune.' + k[len('class_head.'):]] = base_ckpt[k]
                    del base_ckpt[k]

            incompatible = self.load_state_dict(base_ckpt, strict=False)

            if incompatible.missing_keys:
                print_log('missing_keys', logger='Transformer')
                print_log(
                    get_missing_parameters_message(incompatible.missing_keys),
                    logger='Transformer'
                )
            if incompatible.unexpected_keys:
                print_log('unexpected_keys', logger='Transformer')
                print_log(
                    get_unexpected_parameters_message(incompatible.unexpected_keys),
                    logger='Transformer'
                )

            print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
        else:
            print_log('Training from scratch!!!', logger='Transformer')
            self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, pts):

        neighborhood, center = self.group_divider(pts)
        # neighborhood, center = self.group_divider(pts)
        group_input_tokens = self.encoder(neighborhood)  # B G C

        cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
        cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

        pos = self.pos_embed(center)

        x = torch.cat((cls_tokens, group_input_tokens), dim=1)
        pos = torch.cat((cls_pos, pos), dim=1)
        # transformer
        x = self.blocks(x, pos)
        x = self.norm(x)
        concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
        ret = self.cls_head_finetune(concat_f)

        return ret, concat_f



# purge-gate


# class TransformerEncoderPurge(nn.Module):
#     def __init__(self, embed_dim=768, depth=4, num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None,
#                  drop_rate=0., attn_drop_rate=0., drop_path_rate=0.):
#         super().__init__()
        
#         self.blocks = nn.ModuleList([
#             Block(
#                 dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                 drop=drop_rate, attn_drop=attn_drop_rate, 
#                 drop_path = drop_path_rate[i] if isinstance(drop_path_rate, list) else drop_path_rate
#                 )
#             for i in range(depth)])

#     def forward(self, x, pos):
#         feature_list = []
#         fetch_idx = [3, 7, 11]
#         for i, block in enumerate(self.blocks):
#             x = block(x + pos)
#             if i in fetch_idx:
#                 feature_list.append(x)
#         return x, feature_list

#     def forward_out_intermediate(self, x, pos):
#         intermediates = []
#         for i, block in enumerate(self.blocks):
#             x = block(x + pos)
#             x_ = (x + pos)[:, 1:, :]  # remove the [CLS] token
#             x_ = x_ - x_.mean(dim=(2), keepdim=True)
#             x_ = x_ / (x_.std(dim=(2), keepdim=True) + 1e-6)
#             intermediates.append(x_.flatten(0, 1).detach().cpu())
#         return intermediates

#     def forward_analyze(self, x, pos, source_stats=None, threshold_percentile=20):
#         for i, block in enumerate(self.blocks):
#             if source_stats is not None:
#                 if i in [0]:
#                     surce_mean = source_stats[0][i][None, None, :]
#                     surce_std = source_stats[1][i][None, None, :]

#                     x_ = x[:, 1:] + pos[:, 1:]  # No CLS Token
#                     x_ = x_ - x_.mean(dim=(2), keepdim=True)
#                     x_ = x_ / (x_.std(dim=(2), keepdim=True) + 1e-6)

#                     x_distance = misc.mahalanobis_distance(x_, surce_mean, surce_std)
#                     # z_score = (x_distance - x_distance.mean()) / x_distance.std()
#                     dist_min = x_distance.min()
#                     dist_max = x_distance.max()
#                     dist_mean = x_distance.mean()
#                     threshold = dist_min + (dist_max - dist_min) * threshold_percentile
#                     x_mask = x_distance <= threshold
#                     # x_mask = x_distance <= 1.2
#                     # remove the tokens from x based on the mask
#                     masked_x = x[:, 1:][0][x_mask[0]].unsqueeze(0)

#                     x = torch.cat([x[:, 0:1], masked_x], dim=1)
#                     pos = torch.cat(
#                         [pos[:, 0:1], pos[:, 1:][0][x_mask[0]].unsqueeze(0)], dim=1
#                     )
#                     # x = x * x_mask

#             x = block(x + pos)

#         return x, (dist_min, dist_max, dist_mean, threshold)

#     def forward_prototype_purge(self, x, pos, source_stats, layer_idx, purge_size=16):
#         for i, block in enumerate(self.blocks):
#             if i in layer_idx:
#                 B, N, C = x.shape
#                 source_mean = source_stats[0][i][None, None, :].to(x.dtype)
#                 source_std = source_stats[1][i][None, None, :].to(x.dtype)

#                 x_ = x[:, 1:] + pos[:, 1:]  # No CLS Token
#                 x_ = x_ - x_.mean(dim=(2), keepdim=True)
#                 x_ = x_ / (x_.std(dim=(2), keepdim=True) + 1e-6)

#                 # sub_vector = misc.compute_coral_subspace(source_mean, source_std, 200)
#                 # x_distance = misc.mahalanobis_distance_subspace(x_, source_mean, source_std, sub_vector)

#                 x_distance = misc.mahalanobis_distance(x_, source_mean, source_std)
#                 # z_score = (x_distance - x_distance.mean()) / x_distance.std()
#                 threshold_max = misc.best_threshold_model(x_distance)
#                 x_mask_max = x_distance <= max(threshold_max, x_distance.min() + 2)
#                 to_mask_count = purge_size  # (~x_mask_max).sum(dim=-1).float().mean().int()
#                 to_keep_indices = x_distance.argsort(dim=-1)[:, : N - 1 - to_mask_count]
#                 to_keep_indices = to_keep_indices.sort(dim=-1)[0]
#                 to_keep_indices = to_keep_indices.unsqueeze(-1).expand(-1, -1, C)

#                 masked_x = torch.gather(x[:, 1:], 1, to_keep_indices)
#                 masked_pose = torch.gather(pos[:, 1:], 1, to_keep_indices)

#                 x = torch.cat([x[:, 0:1], masked_x], dim=1)
#                 pos = torch.cat([pos[:, 0:1], masked_pose], dim=1)

#             x = block(x + pos)
#         return x

#     def forward_cls_purge(self, x, pos,  purge_size=16):
#         for i, block in enumerate(self.blocks):
#             if i in [0]:
#                 B, N, C = x.shape
#                 cls_token = x[:, 0:1]
#                 pos_cls = pos[:, 0:1]

#                 cls_query = (
#                     block.attn.qkv(block.norm1(cls_token + pos_cls))
#                     .reshape(B, 1, 3, C)
#                     .permute(2, 0, 1, 3)
#                 )[0]

#                 token = x[:, 1:]
#                 pos_token = pos[:, 1:]

#                 token_key = (
#                     block.attn.qkv(block.norm1(token + pos_token))
#                     .reshape(B, N - 1, 3, C)
#                     .permute(2, 0, 1, 3)
#                 )[1]

#                 cosine_distance = misc.cosine_distance(cls_query, token_key)

#                 to_keep_indices = cosine_distance.argsort(dim=-1)[
#                     :, : N - 1 - purge_size
#                 ]
#                 to_keep_indices = to_keep_indices.sort(dim=-1)[0]
#                 to_keep_indices = to_keep_indices.unsqueeze(-1).expand(-1, -1, C)

#                 masked_x = torch.gather(x[:, 1:], 1, to_keep_indices)
#                 masked_pose = torch.gather(pos[:, 1:], 1, to_keep_indices)

#                 x = torch.cat([x[:, 0:1], masked_x], dim=1)
#                 pos = torch.cat([pos[:, 0:1], masked_pose], dim=1)

#             x = block(x + pos)

#         return x

# @MODELS.register_module()
# class PointTransformer(nn.Module):
#     def __init__(self, config, **kwargs):
#         super().__init__()
#         self.config = config

#         self.trans_dim = config.trans_dim
#         self.depth = config.depth
#         self.drop_path_rate = config.drop_path_rate
#         self.cls_dim = config.cls_dim
#         self.num_heads = config.num_heads

#         self.group_size = config.group_size
#         self.num_group = config.num_group
#         self.encoder_dims = config.encoder_dims

#         self.group_divider = Group(num_group=self.num_group, group_size=self.group_size)

#         self.encoder = Encoder(encoder_channel=self.encoder_dims)

#         self.cls_token = nn.Parameter(torch.zeros(1, 1, self.trans_dim))
#         self.cls_pos = nn.Parameter(torch.randn(1, 1, self.trans_dim))

#         self.pos_embed = nn.Sequential(
#             nn.Linear(3, 128),
#             nn.GELU(),
#             nn.Linear(128, self.trans_dim)
#         )

#         dpr = [x.item() for x in torch.linspace(0, self.drop_path_rate, self.depth)]
#         self.blocks = TransformerEncoderPurge(
#             embed_dim=self.trans_dim,
#             depth=self.depth,
#             drop_path_rate=dpr,
#             num_heads=self.num_heads,
#         )

#         self.norm = nn.LayerNorm(self.trans_dim)

#         self.cls_head_finetune = nn.Sequential(
#                 nn.Linear(self.trans_dim * 2, 256),
#                 nn.BatchNorm1d(256),
#                 nn.ReLU(inplace=True),
#                 nn.Dropout(0.5),
#                 nn.Linear(256, 256),
#                 nn.BatchNorm1d(256),
#                 nn.ReLU(inplace=True),
#                 nn.Dropout(0.5),
#                 nn.Linear(256, self.cls_dim)
#             )

#         self.build_loss_func()

#         trunc_normal_(self.cls_token, std=.02)
#         trunc_normal_(self.cls_pos, std=.02)

#     def build_loss_func(self):
#         self.loss_ce = nn.CrossEntropyLoss()

#     def get_loss_acc(self, ret, gt):
#         loss = self.loss_ce(ret, gt.long())
#         pred = ret.argmax(-1)
#         acc = (pred == gt).sum() / float(gt.size(0))
#         return loss, acc * 100

#     def load_model_from_ckpt(self, bert_ckpt_path):
#         if bert_ckpt_path is not None:
#             ckpt = torch.load(bert_ckpt_path)
#             base_ckpt = {k.replace("module.", ""): v for k, v in ckpt['base_model'].items()}

#             for k in list(base_ckpt.keys()):
#                 if k.startswith('MAE_encoder') :
#                     base_ckpt[k[len('MAE_encoder.'):]] = base_ckpt[k]
#                     del base_ckpt[k]
#                 elif k.startswith('base_model'):
#                     base_ckpt[k[len('base_model.'):]] = base_ckpt[k]
#                     del base_ckpt[k]

#             incompatible = self.load_state_dict(base_ckpt, strict=False)

#             if incompatible.missing_keys:
#                 print_log('missing_keys', logger='Transformer')
#                 print_log(
#                     get_missing_parameters_message(incompatible.missing_keys),
#                     logger='Transformer'
#                 )
#             if incompatible.unexpected_keys:
#                 print_log('unexpected_keys', logger='Transformer')
#                 print_log(
#                     get_unexpected_parameters_message(incompatible.unexpected_keys),
#                     logger='Transformer'
#                 )

#             print_log(f'[Transformer] Successful Loading the ckpt from {bert_ckpt_path}', logger='Transformer')
#         else:
#             print_log('Training from scratch!!!', logger='Transformer')
#             self.apply(self._init_weights)

#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#         elif isinstance(m, nn.Conv1d):
#             trunc_normal_(m.weight, std=.02)
#             if m.bias is not None:
#                 nn.init.constant_(m.bias, 0)

#     def forward(self, pts):

#         neighborhood, center = self.group_divider(pts)
#         group_input_tokens = self.encoder(neighborhood)  # B G N

#         cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
#         cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

#         pos = self.pos_embed(center)

#         x = torch.cat((cls_tokens, group_input_tokens), dim=1)
#         pos = torch.cat((cls_pos, pos), dim=1)
#         # transformer
#         x = self.blocks(x, pos)[0]
#         x = self.norm(x)
#         concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
#         ret = self.cls_head_finetune(concat_f)
#         return ret


#     def forward_out_intermediate(self, pts):
#         neighborhood, center = self.group_divider(pts)
#         group_input_tokens = self.encoder(neighborhood)  # B G N
#         cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
#         cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

#         pos = self.pos_embed(center)

#         x = torch.cat((cls_tokens, group_input_tokens), dim=1)
#         pos = torch.cat((cls_pos, pos), dim=1)
#         # transformer
#         intermediates = self.blocks.forward_out_intermediate(x, pos)

#         return intermediates

#     def forward_analyze(self, pts, source_stats=None, threshold_percentile=20):
#         neighborhood, center = self.group_divider(pts)
#         group_input_tokens = self.encoder(neighborhood)  # B G N
#         cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
#         cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

#         pos = self.pos_embed(center)

#         x = torch.cat((cls_tokens, group_input_tokens), dim=1)
#         pos = torch.cat((cls_pos, pos), dim=1)
#         # transformer
#         x, (dist_min, dist_max, dist_mean, threshold) = self.blocks.forward_analyze(
#             x, pos, source_stats, threshold_percentile=threshold_percentile
#         )
#         x = self.norm(x)
#         concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
#         ret = self.class_head(concat_f)

#         return ret, (dist_min, dist_max, dist_mean, threshold)

#     def forward_prototype_purge(self, pts, source_stats, layer_idx=None, purge_size=16):
#         if layer_idx is None:
#             layer_idx = range(self.depth)
#         neighborhood, center = self.group_divider(pts)
#         group_input_tokens = self.encoder(neighborhood)  # B G N
#         cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
#         cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

#         pos = self.pos_embed(center)

#         x = torch.cat((cls_tokens, group_input_tokens), dim=1)
#         pos = torch.cat((cls_pos, pos), dim=1)
#         # transformer
#         x = self.blocks.forward_prototype_purge(
#             x, pos, source_stats, layer_idx, purge_size=purge_size
#         )
#         x = self.norm(x)
#         concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
#         ret = self.cls_head_finetune(concat_f)

#         return ret

#     def forward_cls_purge(self, pts, purge_size=16):
#         neighborhood, center = self.group_divider(pts)
#         group_input_tokens = self.encoder(neighborhood)  # B G N
#         cls_tokens = self.cls_token.expand(group_input_tokens.size(0), -1, -1)
#         cls_pos = self.cls_pos.expand(group_input_tokens.size(0), -1, -1)

#         pos = self.pos_embed(center)

#         x = torch.cat((cls_tokens, group_input_tokens), dim=1)
#         pos = torch.cat((cls_pos, pos), dim=1)
#         # transformer
#         x = self.blocks.forward_cls_purge(x, pos, purge_size=purge_size)
#         x = self.norm(x)
#         concat_f = torch.cat([x[:, 0], x[:, 1:].max(1)[0]], dim=-1)
#         ret = self.cls_head_finetune(concat_f)

#         return ret
