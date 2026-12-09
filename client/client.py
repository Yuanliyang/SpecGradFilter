import torch
import functools
from utils import *
from dataset import Dataset
from torch.utils import data
from pathlib import Path
from experiment import save_torch, cpu_state_dict
from optimizer import *


class Client():
    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        train_fn = cls.__dict__.get('train', None)
        if train_fn is not None and not getattr(train_fn, '_resource_stats_wrapped', False):
            cls.train = Client._wrap_train_with_resource_stats(train_fn)

    def __init__(self, device, model_func, received_vecs, dataset, lr, args, client_id, round_idx):
        self.args = args
        self.device = device
        self.model_func = model_func
        self.received_vecs = received_vecs
        self.client_id = client_id
        self.round_idx = round_idx
        self.comm_vecs = {
            'local_update_list': None,
            'local_model_param_list': None,
            'resource_stats': None,
        }
        if self.received_vecs['Params_list'] is None:
            raise Exception("CommError: invalid vectors Params_list received")
        self.model = set_client_from_params(device=self.device, model=self.model_func(), params=self.received_vecs['Params_list'])

        
        self.loss = torch.nn.CrossEntropyLoss(reduction='mean')
        self.dataset = data.DataLoader(Dataset(dataset[0], dataset[1], train=True, dataset_name=self.args.dataset), batch_size=self.args.batchsize, shuffle=True)
        self.max_norm = 10

        if self.args.optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=self.args.weight_decay)

        elif self.args.optimizer == 'gradientfft':
            self.base_optimizer = torch.optim.SGD(self.model.parameters(), lr=lr, weight_decay=self.args.weight_decay)
            self.optimizer = GradientFFTFilter(self.model.parameters(), self.base_optimizer, args=args, current_round=round_idx)
            self.optimizer.set_param_names(self.model)

    @staticmethod
    def _wrap_train_with_resource_stats(train_fn):
        @functools.wraps(train_fn)
        def wrapped(self, *args, **kwargs):
            self._begin_resource_stats()
            result = train_fn(self, *args, **kwargs)
            return self._finish_resource_stats(result)

        wrapped._resource_stats_wrapped = True
        return wrapped

    def _get_model_device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device('cpu')

    def _begin_resource_stats(self):
        model_device = self._get_model_device()
        if model_device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(model_device)

    def _finish_resource_stats(self, result):
        model_device = self._get_model_device()
        peak_memory_bytes = 0
        if model_device.type == 'cuda':
            peak_memory_bytes = int(torch.cuda.max_memory_allocated(model_device))

        stats = {
            'client_id': int(self.client_id),
            'round_idx': int(self.round_idx),
            'peak_gpu_memory_bytes': peak_memory_bytes,
            'peak_gpu_memory_mb': peak_memory_bytes / (1024 ** 2),
        }

        self.comm_vecs['resource_stats'] = stats
        # print(peak_memory_bytes / (1024 ** 2))
        if isinstance(result, dict):
            result['resource_stats'] = stats

        return result
        
    def _save_artifacts(self, local_update):
        completed = self.round_idx + 1
        if not (completed == 1 or completed % self.args.artifact_every == 0 or
                completed == self.args.comm_rounds):
            return
        if not (self.args.save_client_models or self.args.save_local_updates):
            return
        client_dir = (Path(self.args.run_dir) / 'clients' / f'round_{completed:04d}'
                      / f'client_{self.client_id:04d}')
        if self.args.save_client_models:
            save_torch(cpu_state_dict(self.model), client_dir / 'model.pt')
        if self.args.save_local_updates:
            save_torch(local_update.detach().cpu(), client_dir / 'local_update.pt')

    def train(self):
        # local training
        self.model.train()
        
        for k in range(self.args.local_epochs):
            for i, (inputs, labels) in enumerate(self.dataset):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).reshape(-1).long()
                
                predictions = self.model(inputs)
                loss = self.loss(predictions, labels)
                
                self.optimizer.zero_grad()
                loss.backward()

                # Clip gradients to prevent exploding
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=self.max_norm) 
                self.optimizer.step()
        
        last_state_params_list = get_mdl_params(self.model)
        local_update = last_state_params_list - self.received_vecs['Params_list']

        self._save_artifacts(local_update)
        self.comm_vecs['local_update_list'] = local_update
        self.comm_vecs['local_model_param_list'] = last_state_params_list

        return self.comm_vecs


Client.train = Client._wrap_train_with_resource_stats(Client.train)
