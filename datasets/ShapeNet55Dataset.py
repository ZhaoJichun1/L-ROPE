import os
import torch
import json
import numpy as np
import torch.utils.data as data
from .io import IO
from .build import DATASETS
from utils.logger import *

@DATASETS.register_module()
class ShapeNet(data.Dataset):
    def __init__(self, config):
        self.data_root = config.DATA_PATH
        self.pc_path = config.PC_PATH
        self.subset = config.subset
        self.npoints = config.N_POINTS
        
        self.data_list_file = os.path.join(self.data_root, 'files', f'{self.subset}.txt')
        test_data_list_file = os.path.join(self.data_root, 'files', 'test.txt')
        
        self.sample_points_num = config.npoints
        self.whole = config.get('whole')

        print_log(f'[DATASET] sample out {self.sample_points_num} points', logger = 'ShapeNet-55')
        print_log(f'[DATASET] Open file {self.data_list_file}', logger = 'ShapeNet-55')
        with open(self.data_list_file, 'r') as f:
            lines = f.readlines()
        if self.whole:
            with open(test_data_list_file, 'r') as f:
                test_lines = f.readlines()
            print_log(f'[DATASET] Open file {test_data_list_file}', logger = 'ShapeNet-55')
            lines = test_lines + lines
        self.file_list = []
        for line in lines:
            line = line.strip()
            taxonomy_id = line.split('-')[0]
            model_id = line.split('-')[1].split('.')[0]
            self.file_list.append({
                'taxonomy_id': taxonomy_id,
                'model_id': model_id,
                'file_path': line
            })
        print_log(f'[DATASET] {len(self.file_list)} instances were loaded', logger = 'ShapeNet-55')

        self.permutation = np.arange(self.npoints)
    def pc_norm(self, pc):
        """ pc: NxC, return NxC """
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        pc = pc / m
        return pc
        

    def random_sample(self, pc, num):
        np.random.shuffle(self.permutation)
        pc = pc[self.permutation[:num]]
        return pc
        
    def __getitem__(self, idx):
        sample = self.file_list[idx]

        data = IO.get(os.path.join(self.pc_path, sample['file_path'])).astype(np.float32)

        data = self.random_sample(data, self.sample_points_num)
        data = self.pc_norm(data)
        data = torch.from_numpy(data).float()
        return sample['taxonomy_id'], sample['model_id'], data

    def __len__(self):
        return len(self.file_list)


@DATASETS.register_module()
class ShapeNet55(data.Dataset):
    def __init__(self, config):
        self.data_root = config.DATA_PATH
        self.pc_path = config.PC_PATH
        self.subset = config.subset
        self.npoints = config.N_POINTS
        
        self.data_list_file = os.path.join(self.data_root, 'files', f'{self.subset}.txt')
        self.sample_points_num = config.N_POINTS
        self.whole = config.get('whole')

        self.id2label = dict()
        self.id2label_file = os.path.join(self.data_root, 'files', 'shapenet_synset_dict.json') 

        with open(self.id2label_file, 'r', encoding='utf-8') as file:
            
            id_dict = json.load(file)
        
        for idx, key in enumerate(id_dict.keys()):
            self.id2label[key] = idx


        print_log(f'[DATASET] sample out {self.sample_points_num} points', logger = 'ShapeNet-55')
        print_log(f'[DATASET] Open file {self.data_list_file}', logger = 'ShapeNet-55')
        with open(self.data_list_file, 'r') as f:
            lines = f.readlines()
        self.file_list = []
        for line in lines:
            line = line.strip()
            taxonomy_id = line.split('-')[0]
            self.file_list.append({
                'label': self.id2label[taxonomy_id],
                'file_path': line
            })
        print_log(f'[DATASET] {len(self.file_list)} instances were loaded', logger = 'ShapeNet-55')

        self.permutation = np.arange(self.npoints)
    def pc_norm(self, pc):
        """ pc: NxC, return NxC """
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        pc = pc / m
        return pc
        

    def random_sample(self, pc, num):
        np.random.shuffle(self.permutation)
        pc = pc[self.permutation[:num]]
        return pc
        
    def __getitem__(self, idx):
        sample = self.file_list[idx]

        data = IO.get(os.path.join(self.pc_path, sample['file_path'])).astype(np.float32)

        data = self.random_sample(data, self.sample_points_num)
        data = self.pc_norm(data)
        data = torch.from_numpy(data).float()
        return 'ShapeNet', 'sample', (data, sample['label'])

    def __len__(self):
        return len(self.file_list)


@DATASETS.register_module()
class ShapeNeth5(data.Dataset):
    def __init__(self, config):
        self.data_root = config.DATA_PATH
        self.subset = config.subset
        self.npoints = config.N_POINTS
        
        self.sample_points_num = config.N_POINTS

        print_log(f'[DATASET] sample out {self.sample_points_num} points', logger = 'ShapeNetcore')

        self.data_path = self.get_path(self.data_root, self.subset)
        data, labels = self.load_h5py(self.data_path)

        self.data = np.concatenate(data)
        self.labels = np.concatenate(labels)

        print_log(f'[DATASET] {len(self.data)} instances were loaded', logger = 'ShapeNetcore')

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


# @DATASETS.register_module()
# class ShapeNet55(data.Dataset):
#     def __init__(self, config):

#         self.data_path = config.PC_PATH           
#         DATA_DIR = os.path.join(self.data_path, 'clean.npy')
#         LABEL_DIR = os.path.join(self.data_path, 'label.npy')
#         self.data = np.load(DATA_DIR)
#         self.label = np.load(LABEL_DIR)
#         train_split = self.data.shape[0] // 10 * 8
#         if config.subset == 'train':
#             self.data = self.data[:train_split]
#             self.label = self.label[:train_split]

#         else:
#             self.data = self.data[train_split:]
#             self.label = self.label[train_split:]


#         # self.num_points = num_points

#     def __getitem__(self, item):
#         pointcloud = self.data[item]#[:self.num_points]
#         label = self.label[item]
#         return pointcloud, label.item()

#     def __len__(self):
#         return self.data.shape[0]



def load_data_c(data_path,corruption,severity):
    if corruption == 'clean':
        DATA_DIR = os.path.join(data_path, corruption + '.npy')
    else:
        DATA_DIR = os.path.join(data_path, 'data_' + corruption + '_' +str(severity) + '.npy')
    # if corruption in ['occlusion']:
    #     LABEL_DIR = os.path.join(data_path, 'label_occlusion.npy')
    LABEL_DIR = os.path.join(data_path, 'label.npy')
    all_data = np.load(DATA_DIR)
    all_label = np.load(LABEL_DIR)
    return all_data, all_label


@DATASETS.register_module()
class ShapeNetC(data.Dataset):
    def __init__(self, config):
        # assert split == 'test'
        # print("Source "+split+" used.")
        self.data_path = config.TEST_DATA_PATH
        self.severity = config.severity
        self.corruption = config.corruption            
        self.data, self.label = load_data_c(self.data_path, self.corruption, self.severity)
        # self.num_points = num_points
        self.partition =  'test'

    def __getitem__(self, item):
        pointcloud = self.data[item]#[:self.num_points]
        label = self.label[item]
        return 'ShapeNet', 'sample', (pointcloud, label.item())

    def __len__(self):
        return self.data.shape[0]