from utils import *
from .client import Client
from optimizer import *

class scaffold(Client):
    def __init__(self, device, model_func, received_vecs, dataset, lr, args, client_id, round_idx):
        super(scaffold, self).__init__(device, model_func, received_vecs, dataset, lr, args, client_id, round_idx)

    def train(self):
        # local training
        self.model.train()

        control_correction = self.received_vecs['Local_VR_correction'].to(self.device)

        local_steps = 0
        for k in range(self.args.local_epochs):
            for i, (inputs, labels) in enumerate(self.dataset):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).reshape(-1).long()

                predictions = self.model(inputs)
                loss_pred = self.loss(predictions, labels)

                self.optimizer.zero_grad()
                loss_pred.backward()

                if hasattr(self.optimizer, 'filter_gradients'):
                    self.optimizer.filter_gradients()

                with torch.no_grad():
                    idx = 0
                    for p in self.model.parameters():
                        numel = p.numel()
                        if p.grad is not None:
                            p.grad.add_(control_correction[idx:idx + numel].view_as(p.grad))
                        idx += numel

                # Clip gradients to prevent exploding
                torch.nn.utils.clip_grad_norm_(parameters=self.model.parameters(), max_norm=self.max_norm)
                
                if hasattr(self.optimizer, 'base_optimizer'):
                    self.optimizer.base_optimizer.step()
                else:
                    self.optimizer.step()
                local_steps += 1

        last_state_params_list = get_mdl_params(self.model)
        local_update = last_state_params_list - self.received_vecs['Params_list']
        self._save_artifacts(local_update)
        self.comm_vecs['local_update_list'] = local_update
        self.comm_vecs['local_model_param_list'] = last_state_params_list

        self.comm_vecs['local_steps'] = local_steps
        return self.comm_vecs