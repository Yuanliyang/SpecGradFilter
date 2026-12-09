import time
import numpy as np
import torch
from utils import set_client_from_params
from dataset import Dataset
from torch.utils import data
from pathlib import Path
from experiment import save_json, save_torch, cpu_state_dict


class Server(object):
    def __init__(self, device, model_func, init_model, init_par_list, datasets, method, args):
        # super(Server, self).__init__()
        self.args = args
        self.device = device
        self.datasets = datasets
        self.model_func = model_func
        
        self.server_model = init_model
        self.server_model_params_list = init_par_list 
        self.best_acc = 0
        self.best_round = 0
        self.run_dir = Path(args.run_dir)
        self.selected_clients_history = []

        self.global_weight_size = self._init_global_weights_by_samples()
        
        print("Initialize the Server      --->  {:s}".format(self.args.method))
        ### Generate Storage
        print("Initialize the Public Storage:")
        self.clients_params_list = init_par_list.repeat(args.total_client, 1)
        print("   Local Model Param List  --->  {:d} * {:d}".format(
                self.clients_params_list.shape[0], self.clients_params_list.shape[1]))
        
        self.clients_updated_params_list = torch.zeros((args.total_client, init_par_list.shape[0]))
        # self.clients_updated_params_list = np.expand_dims(init_par_list, axis=0).repeat(args.total_client, axis=0)
        print(" Local Updated Param List  --->  {:d} * {:d}".format(
                self.clients_updated_params_list.shape[0], self.clients_updated_params_list.shape[1]))

        ### Generate Log Storage : [[loss, acc]...] * T
        self.train_perf = np.zeros((self.args.comm_rounds, 2))
        self.test_perf = np.zeros((self.args.comm_rounds, 2))
        print("   Train/Test [loss, acc]  --->  {:d} * {:d}".format(self.train_perf.shape[0], self.train_perf.shape[1]))
        ### Generate Log Storage : [[E||wi - w||]...] * T
        self.divergence = np.zeros((args.comm_rounds))
        print("  Consistency (Divergence) --->  {:d}".format(self.divergence.shape[0]))

        self.sim = np.zeros(args.comm_rounds)
              
        self.time = np.zeros((args.comm_rounds))
        self.lr = self.args.local_learning_rate
        
        # transfer vectors (must be defined if use)
        self.comm_vecs = {
            'Params_list': None,
        }
        self.received_vecs = None
        self.Client = None
        
    
    def _see_the_divergence_(self, selected_clients, t):

        server_param = self.server_model_params_list
        server_device = server_param.device

        client_params = self.clients_params_list[selected_clients]

        if client_params.device != server_device:
            client_params = client_params.to(server_device)

        self.divergence[t] = torch.norm(client_params - server_param) ** 2 / len(selected_clients)
    

    
    def _activate_clients_(self, t):
        # select active clients ID
        inc_seed = 0
        while(True):
            np.random.seed(t + self.args.seed + inc_seed)
            act_list = np.random.uniform(size=self.args.total_client)
            act_clients = act_list <= self.args.active_ratio
            selected_clients = np.sort(np.where(act_clients)[0])
            inc_seed += 1
            if len(selected_clients) != 0:
                return selected_clients
            
            
    def _lr_scheduler_(self):
        self.lr *= self.args.lr_decay
    
    
    def _logs(self, t):
        """Only record completed rounds, and atomically replace each artifact."""
        completed = t + 1
        current_test_acc = float(self.test_perf[t, 1])
        improved = t == 0 or current_test_acc > self.best_acc
        if improved:
            self.best_acc = current_test_acc
            self.best_round = completed

        save_last = (completed == self.args.comm_rounds or
                     (self.args.save_every > 0 and completed % self.args.save_every == 0))
        if improved or save_last:
            checkpoint = {
                'epoch': t,  # Retained for readers of the previous checkpoint format.
                'round': completed,
                'model_state_dict': cpu_state_dict(self.server_model),
                'best_acc': self.best_acc,
                'best_round': self.best_round,
                'test_acc': current_test_acc,
                'args': vars(self.args).copy(),
            }
            if improved:
                save_torch(checkpoint, self.run_dir / 'best_model.pth')
            if save_last:
                save_torch(checkpoint, self.run_dir / 'last_model.pth')

        save_json({
            'rounds_completed': completed,
            'best_acc': self.best_acc,
            'best_round': self.best_round,
            'train_loss': self.train_perf[:completed, 0].tolist(),
            'train_acc': self.train_perf[:completed, 1].tolist(),
            'test_loss': self.test_perf[:completed, 0].tolist(),
            'test_acc': self.test_perf[:completed, 1].tolist(),
            'time': self.time[:completed].tolist(),
            'divergence': self.divergence[:completed].tolist(),
            'selected_clients': self.selected_clients_history,
        }, self.run_dir / 'log.json')

    def _test_(self, t, selected_clients):
        # test
        # validation on train set
        
        loss, acc = self._validate_((np.concatenate(self.datasets.client_x, axis=0), np.concatenate(self.datasets.client_y, axis=0)))
        if torch.is_tensor(loss):
            loss = loss.detach().cpu().item()
        if torch.is_tensor(acc):
            acc = acc.detach().cpu().item()
        self.train_perf[t] = [loss, acc]
        print("   Train    ----    Loss: {:.4f},   Accuracy: {:.4f}".format(self.train_perf[t][0], self.train_perf[t][1]), flush = True)
        # validation on test set
        loss, acc = self._validate_((self.datasets.test_x, self.datasets.test_y))
        if torch.is_tensor(loss):
            loss = loss.detach().cpu().item()
        if torch.is_tensor(acc):
            acc = acc.detach().cpu().item()
        self.test_perf[t] = [loss, acc]
        print("    Test    ----    Loss: {:.4f},   Accuracy: {:.4f}".format(self.test_perf[t][0], self.test_perf[t][1]), flush = True)
        # calculate consistency
        self._see_the_divergence_(selected_clients, t)
        print("            ----    Divergence: {:.4f}".format(self.divergence[t]), flush = True)

    
    def _summary_(self):
        # print results summary
        print("##=============================================##")
        print("##                   Summary                   ##")
        print("##=============================================##")
        print("     Communication round   --->   T = {:d}       ".format(self.args.comm_rounds))
        print("    Average Time / round   --->   {:.2f}s        ".format(np.mean(self.time)))
        print("     Top-1 Test Acc (T)    --->   {:.2f}% ({:d}) ".format(np.max(self.test_perf[:,1])*100., np.argmax(self.test_perf[:,1]) + 1))
    
    
    def _validate_(self, dataset):
        self.server_model.eval()
        self.loss = torch.nn.CrossEntropyLoss(reduction='mean')
        testdataset = data.DataLoader(Dataset(dataset[0], dataset[1], train=False, dataset_name=self.args.dataset), batch_size=1000, shuffle=False)
        
        total_loss = 0
        total_acc = 0
        with torch.no_grad():
            for i, (inputs, labels) in enumerate(testdataset):
                inputs = inputs.to(self.device)
                labels = labels.to(self.device).reshape(-1).long()
                
                predictions = self.server_model(inputs)
                loss = self.loss(predictions, labels)
                total_loss += loss.item() * labels.numel()
                
                predictions = predictions.cpu().numpy()            
                predictions = np.argmax(predictions, axis=1).reshape(-1)
                labels = labels.cpu().numpy().reshape(-1).astype(np.int32)
                batch_correct = np.sum(predictions == labels)
                total_acc += batch_correct
        
        total_loss /= dataset[0].shape[0]
        if self.args.weight_decay != 0.:
            total_loss += self.args.weight_decay / 2. * torch.sum(self.server_model_params_list ** 2).item()

        return total_loss, total_acc / dataset[0].shape[0]
                
    
    def process_for_communication(self):
        pass
        
    
    def global_update(self, selected_clients, Averaged_update, Averaged_model):
        pass
    
    
    def _init_global_weights_by_samples(self):
        client_sample_nums = []

        for client in range(self.args.total_client):
            n = len(self.datasets.client_x[client])
            client_sample_nums.append(n)

        client_sample_nums = torch.tensor(
            client_sample_nums, dtype=torch.float32
        )

        global_weight = client_sample_nums / client_sample_nums.sum()

        return global_weight

    def postprocess(self, client, received_vecs):
        pass
          
    def flatten_updates(self, update_list):
        return np.concatenate([u.flatten() for u in update_list])

    # def cosine_similarity(self, vec1, vec2):
    #     return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)
    
    # def compute_client_vs_global_similarity(self, updates):
    #     M = np.stack(updates, axis=0)   # N x d
    #     global_update = np.mean(M, axis=0)

    #     sims = [self.cosine_similarity(u, global_update) for u in M]
    #     return float(np.mean(sims)), sims
    
    def cosine_similarity(self, vec1, vec2):
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)

    def compute_client_vs_global_similarity(self, updates):

        M = np.stack(updates, axis=0)  
        global_update = np.mean(M, axis=0)

        cos_list = [self.cosine_similarity(u, global_update) for u in M]
        avg_cos = float(np.mean(cos_list))
        l2_list = [float(np.linalg.norm(u - global_update)) for u in M]
        avg_l2 = float(np.mean(l2_list))

        return avg_cos, cos_list, avg_l2, l2_list

    def train(self):
        print("##=============================================##")
        print("##           Training Process Starts           ##")
        print("##=============================================##")
        
        Averaged_update = torch.zeros(self.server_model_params_list.shape)
        

            
        for t in range(self.args.comm_rounds):
            start = time.time()
            # select active clients list
            selected_clients = self._activate_clients_(t)
            self.selected_clients_history.append(selected_clients.tolist())
            print('============= Communication Round', t + 1, '=============', flush = True)
            print('Selected Clients: %s' %(', '.join(['%2d' %item for item in selected_clients])))
            
            for client in selected_clients:
                dataset = (self.datasets.client_x[client], self.datasets.client_y[client])
                self.process_for_communication(client, Averaged_update)

                _edge_device = self.Client(device=self.device, model_func=self.model_func, received_vecs=self.comm_vecs,
                                            dataset=dataset, lr=self.lr, args=self.args, client_id=client, round_idx=t)
                
                self.received_vecs = _edge_device.train()
                
                
                self.clients_updated_params_list[client] = self.received_vecs['local_update_list']
                self.clients_params_list[client] = self.received_vecs['local_model_param_list']


                self.postprocess(client, self.received_vecs)

                # release the salloc
                del _edge_device



            selected_weight = self.global_weight_size[selected_clients]  # shape [K]
            selected_weight = selected_weight / selected_weight.sum()
            selected_weight = selected_weight.to(self.clients_params_list.device)


            Averaged_model = torch.sum(self.clients_params_list[selected_clients]
                        * selected_weight.unsqueeze(1), dim=0)

            Averaged_update = torch.sum(self.clients_updated_params_list[selected_clients]
                        * selected_weight.unsqueeze(1), dim=0)

            self.server_model_params_list = self.global_update(selected_clients, Averaged_update, Averaged_model)
            set_client_from_params(self.device, self.server_model, self.server_model_params_list)
            

            self._test_(t, selected_clients)
            self._lr_scheduler_()
            
            # time
            end = time.time()
            self.time[t] = end-start
            print("            ----    Time: {:.2f}s".format(self.time[t]), flush = True)
    
            self._logs(t)

            avg_sim, sims, avgl2, l2s = self.compute_client_vs_global_similarity(self.clients_updated_params_list[selected_clients])
            print(avg_sim,avgl2)
        
        self._summary_()