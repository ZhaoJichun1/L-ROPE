from pathlib import Path

import torch
from tqdm import tqdm

from tools import builder
from utils import misc
from utils.logger import get_logger, print_log
from .lrope import LayerWiseCTTAManager


def build_tta_model(base_model, method, tta_config=None):
    """Construct the selected adaptation method, importing baselines on demand."""
    tta_config = tta_config or {}
    method = method.strip().lower()
    aliases = {'bftt3d': 'btff3d', 'purge': 'purgegate'}
    method = aliases.get(method, method)
    if method == 'lrope':
        return LayerWiseCTTAManager(base_model, **dict(tta_config.get('lrope', {})))
    if method == 'vida':
        from .vida import setup_vida
        return setup_vida(base_model)
    if method == 'btff3d':
        from .btff3d import setup_btff3d
        return setup_btff3d(base_model)
    # if method == 'purgegate':
    #     from .purgegate import setup_purge
    #     return setup_purge(base_model)
    if method == 'paid':
        from .paid import setup_paid
        return setup_paid(base_model)
    raise ValueError(f'Unknown TTA method {method!r}. Choose lrope, vida, btff3d, purgegate or paid.')


class Acc_Metric:
    def __init__(self, acc=0.):
        if type(acc).__name__ == 'dict':
            self.acc = acc['acc']
        elif type(acc).__name__ == 'Acc_Metric':
            self.acc = acc.acc
        else:
            self.acc = acc

    def better_than(self, other):
        return self.acc > other.acc

    def state_dict(self):
        return {'acc': self.acc}


def run_net(args, config, train_writer=None, val_writer=None):
    logger = get_logger(args.log_name)
    tta_config = config.get('tta', {})
    method = getattr(args, 'method', None) or config.get('method', 'lrope')
    print_log(f'TTA method: {method}', logger=logger)
    pruning = dict(tta_config.get('pruning', {}))
    pruning_enabled = pruning.pop('enabled', True)
    prune_every = pruning.pop('every_n_corruptions', 1)
    if not isinstance(prune_every, int) or prune_every < 1:
        raise ValueError('tta.pruning.every_n_corruptions must be a positive integer')

    base_model = builder.model_builder(config.model)
    base_model.load_model_from_ckpt(args.ckpts)
    base_model = build_tta_model(base_model, method, tta_config)
    if args.use_gpu:
        base_model.to(args.local_rank)
    base_model.zero_grad()

    # Retain adapted experts between corruptions and prune at configured boundaries.
    for index, corruption in enumerate(config.dataset.corruption):
        print('Testing {}'.format(corruption))
        config.dataset.test.others.severity = config.dataset.severity
        config.dataset.test.others.corruption = corruption
        _, test_dataloader = builder.dataset_builder(args, config.dataset.test)
        validate(base_model, test_dataloader, val_writer, args, config, corruption, logger=logger)
        if (pruning_enabled and isinstance(base_model, LayerWiseCTTAManager)
                and (index + 1) % prune_every == 0):
            base_model.prune(**pruning)

    if tta_config.get('save_weights', True):
        weights_path = Path(tta_config.get('weights_path', 'checkpoints/tta_weights.pth'))
        if not weights_path.is_absolute():
            weights_path = Path(args.experiment_path) / weights_path
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(base_model.state_dict(), str(weights_path))
        print_log(f'Saved TTA weights to {weights_path}', logger=logger)
    if val_writer is not None:
        val_writer.close()


def validate(base_model, test_dataloader, val_writer, args, config, corrupt, logger=None):
    base_model.eval()
    test_pred = []
    test_label = []
    loss_list = []
    acc_list = []
    tta_config = config.get('tta', {})
    device = next(base_model.parameters()).device

    for _, _, data in tqdm(test_dataloader):
        points = data[0].to(device)
        label = data[1].to(device)
        if tta_config.get('sample_points', False):
            points = misc.fps(points, config.npoints)
        # Method losses use their own unsupervised objectives, labels serve evaluation.
        logits, loss = base_model.forward_and_adapt(points, label)
        # Evaluate every sample, including the final incomplete batch.
        target = label.view(-1)
        pred = logits.argmax(-1).view(-1)
        loss_list.append(loss)
        acc_list.append((target == pred).float().mean().detach().cpu().numpy())
        test_pred.append(pred.detach())
        test_label.append(target.detach())

    if not test_pred:
        raise ValueError(f'No test samples found for corruption {corrupt}')
    test_pred = torch.cat(test_pred)
    test_label = torch.cat(test_label)
    acc = (test_pred == test_label).float().mean() * 100.
    print_log('acc = %.4f' % acc, logger=logger)
    if args.distributed and device.type == 'cuda':
        torch.cuda.synchronize(device)
    return Acc_Metric(acc), loss_list, acc_list


@torch.no_grad()
def test(base_model, test_dataloader, val_writer, args, config, corrupt, logger=None, infer=False):
    base_model.eval()
    test_pred = []
    test_label = []
    loss_list = []
    acc_list = []
    tta_config = config.get('tta', {})
    device = next(base_model.parameters()).device

    for _, _, data in tqdm(test_dataloader):
        points = data[0].to(device)
        label = data[1].to(device)
        if tta_config.get('sample_points', False):
            points = misc.fps(points, config.npoints)
        logits = base_model.forward_inference(points)
        target = label.view(-1)
        pred = logits.argmax(-1).view(-1)
        acc_list.append((target == pred).float().mean().detach().cpu().numpy())
        test_pred.append(pred.detach())
        test_label.append(target.detach())

    if not test_pred:
        raise ValueError(f'No test samples found for corruption {corrupt}')
    test_pred = torch.cat(test_pred)
    test_label = torch.cat(test_label)
    acc = (test_pred == test_label).float().mean() * 100.
    print_log('acc = %.4f' % acc, logger=logger)
    if args.distributed and device.type == 'cuda':
        torch.cuda.synchronize(device)
    return Acc_Metric(acc), loss_list, acc_list
