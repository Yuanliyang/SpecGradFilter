import torch
import argparse
from utils import get_mdl_params
from models import client_model
from server import FedAvg, SCAFFOLD
from dataset import DatasetObject
from experiment import create_run_dir, save_json
import platform
from importlib.metadata import version
import math
import random
import sys
import numpy as np


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=['CIFAR10', 'CIFAR100','tinyimagenet'], type=str, default='CIFAR10')
parser.add_argument('--model', choices=['ResNet18','DenseNet121','ViT','ResNet20','WideResNet', 'VGG','ResNet20_tiny'], type=str, default='ResNet20')
split_group = parser.add_mutually_exclusive_group()
split_group.add_argument('--non-iid', dest='non_iid', action='store_true', default=True)
split_group.add_argument('--iid', dest='non_iid', action='store_false')
parser.add_argument('--split-rule', choices=['Dirichlet', 'Pathological'], type=str, default='Dirichlet')
parser.add_argument('--split-coef', default=0.6, type=float)
parser.add_argument('--active-ratio', default=0.1, type=float)
parser.add_argument('--total-client', default=100, type=int)
parser.add_argument('--comm-rounds', default=300, type=int)
parser.add_argument('--local-epochs', default=5, type=int)
parser.add_argument('--batchsize', default=50, type=int)
parser.add_argument('--weight-decay', default=0.001, type=float)
parser.add_argument('--local-learning-rate', default=0.1, type=float)
parser.add_argument('--global-learning-rate', default=1.0, type=float)
parser.add_argument('--lr-decay', default=0.998, type=float)
parser.add_argument('--seed', default=20, type=int)
parser.add_argument('--cuda', default=0, type=int)
parser.add_argument('--data-file', default='./', type=str)
parser.add_argument('--use-RI', action='store_true', default=False)

parser.add_argument('--beta', default=0.1, type=float)

parser.add_argument('--optimizer', default='sgd', choices=['sgd','gradientfft'] ,type=str)
parser.add_argument('--filter-ratio', default=0.05, type=float)
parser.add_argument('--filter-type',choices=['fft', 'pool','gaussian'],default='fft',type=str)
parser.add_argument('--filter-scope', default='all', type=str,
                    help='Gradient filtering scope: all, classifier/head, patch_embed, attn, mlp, shallow, middle, deep, conv, none; comma/+ combinations are allowed.')
parser.add_argument('--suppression-mode',choices=['low', 'high'],default='low',type=str)
parser.add_argument('--save-name', default='', type=str)
parser.add_argument('--method', choices=['FedAvg','SCAFFOLD'], type=str, default='FedAvg')


parser.add_argument('--output-dir', default='logs', help='Root directory for experiment outputs.')
parser.add_argument('--save-every', default=10, type=int,
                    help='Save last_model.pth every N rounds; 0 saves only at the end.')
parser.add_argument('--save-client-models', action='store_true',
                    help='Save selected clients model weights at the artifact interval.')
parser.add_argument('--save-local-updates', action='store_true',
                    help='Save selected clients local parameter updates at the artifact interval.')
parser.add_argument('--artifact-every', default=30, type=int,
                    help='Client artifacts: first round, every N rounds, and final round.')


def parse_args(argv=None):
    args = parser.parse_args(argv)
    for name in ('total_client', 'comm_rounds', 'local_epochs', 'batchsize', 'artifact_every'):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not 0 < args.active_ratio <= 1:
        parser.error('--active-ratio must be in (0, 1]')
    if not 0 <= args.filter_ratio <= 1:
        parser.error('--filter-ratio must be in [0, 1]')
    if not 0 <= args.seed < 2 ** 32:
        parser.error('--seed must be in [0, 2**32)')
    if args.save_every < 0:
        parser.error('--save-every must be non-negative')
    if not all(math.isfinite(getattr(args, name)) for name in
               ('local_learning_rate', 'global_learning_rate', 'lr_decay', 'weight_decay', 'split_coef', 'beta')):
        parser.error('Numeric hyperparameters must be finite')
    if args.weight_decay < 0:
        parser.error('--weight-decay must be non-negative')
    if args.local_learning_rate <= 0 or args.lr_decay <= 0:
        parser.error('--local-learning-rate and --lr-decay must be positive')
    if args.non_iid:
        if args.split_rule == 'Dirichlet' and args.split_coef <= 0:
            parser.error('--split-coef must be positive for Dirichlet')
        n_classes = {'CIFAR10': 10, 'CIFAR100': 100, 'tinyimagenet': 200}[args.dataset]
        if args.split_rule == 'Pathological' and not (
            args.split_coef.is_integer() and 1 <= args.split_coef <= n_classes
        ):
            parser.error('--split-coef must be an integer between 1 and the class count for Pathological')
    if args.dataset == 'tinyimagenet' and args.model in ('ViT', 'ResNet20', 'WideResNet', 'DenseNet121'):
        parser.error('For tinyimagenet use ResNet20_tiny, ResNet18 or VGG (64x64 inputs)')
    if args.optimizer == 'gradientfft':
        from optimizer import GradientFFTFilter
        try:
            GradientFFTFilter._parse_filter_scopes(args.filter_scope)
        except ValueError as exc:
            parser.error(str(exc))
    return args


def main(argv=None):
    args = parse_args(argv)
    print("## Federated Learning Simulator ##")
    print(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.deterministic = True

    if torch.cuda.is_available() and args.cuda >= 0:
        if args.cuda >= torch.cuda.device_count():
            parser.error('--cuda is outside the available CUDA device range; use -1 for CPU')
        device = torch.device(f"cuda:{args.cuda}")
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    try:
        run_dir = create_run_dir(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.run_dir = str(run_dir)
    print(f"Experiment outputs: {run_dir}", flush=True)
    save_json({
        'args': vars(args),
        'command': [sys.executable, *sys.argv] if argv is None else [sys.executable, 'train.py', *argv],
        'environment': {
            'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'torchvision': version('torchvision'),
            'Pillow': version('Pillow'),
            'timm': version('timm') if args.model == 'ViT' else None,
            'device': str(device),
            'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        },
    }, run_dir / 'config.json')

    data_obj = DatasetObject(
        dataset=args.dataset, n_client=args.total_client, seed=args.seed,
        unbalanced_sgm=0, rule=args.split_rule if args.non_iid else 'iid',
        rule_arg=args.split_coef if args.non_iid else '', data_path=args.data_file,
    )
    classes = {'CIFAR10': 10, 'CIFAR100': 100, 'tinyimagenet': 200}[args.dataset]
    model_func = lambda: client_model(args.model, classes)
    init_model = model_func()
    print(f"Model: {args.model}; parameters: {sum(p.numel() for p in init_model.parameters() if p.requires_grad)}")
    init_par_list = get_mdl_params(init_model)
    server_func = {'FedAvg': FedAvg, 'SCAFFOLD': SCAFFOLD}[args.method]
    server = server_func(
        device=device, model_func=model_func, init_model=init_model,
        init_par_list=init_par_list, datasets=data_obj, method=args.method, args=args,
    )
    server.train()


if __name__ == '__main__':
    main()
