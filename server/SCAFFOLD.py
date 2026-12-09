import torch
from client import *
from .server import Server


class SCAFFOLD(Server):
    def __init__(self, device, model_func, init_model, init_par_list, datasets, method, args):
        super(SCAFFOLD, self).__init__(device, model_func, init_model, init_par_list, datasets, method, args)

        self.c_i_params_list = torch.zeros(
            (args.total_client, init_par_list.shape[0]),
            device=init_par_list.device,
            dtype=init_par_list.dtype
        )
        print(" Var Reduction Param List  --->  {:d} * {:d}".format(
                self.clients_updated_params_list.shape[0], self.clients_updated_params_list.shape[1]))
        self.c_params_list = torch.zeros_like(init_par_list)

        # rebuild
        self.comm_vecs = {
            'Params_list': init_par_list.clone().detach(),
            'Local_VR_correction': torch.zeros_like(init_par_list),
        }
        self.Client = scaffold

        self.delta_c_sum = torch.zeros_like(init_par_list)


    def process_for_communication(self, client, Averaged_update):
        if not self.args.use_RI:
            self.comm_vecs['Params_list'].copy_(self.server_model_params_list)
        else:
            # RI adopts the w(i,t) = w(t) + beta[w(t) - w(i,K,t-1)] as initialization
            self.comm_vecs['Params_list'].copy_(self.server_model_params_list + self.args.beta *\
                                    (self.server_model_params_list - self.clients_params_list[client]))

        self.comm_vecs['Local_VR_correction'].copy_(self.c_params_list - self.c_i_params_list[client])


    def global_update(self, selected_clients, Averaged_update, Averaged_model):
        # c <- c + (1/N) * sum(delta_c_i)
        self.c_params_list = self.c_params_list + self.delta_c_sum / self.args.total_client

        self.delta_c_sum.zero_()

        return self.server_model_params_list + self.args.global_learning_rate * Averaged_update


    def postprocess(self, client, received_vecs):

        delta_y = self.clients_updated_params_list[client]

        K = received_vecs['local_steps']
        new_c_i = self.c_i_params_list[client] - self.c_params_list - delta_y / (K * self.lr)

        delta_c_i = new_c_i - self.c_i_params_list[client]
        self.delta_c_sum = self.delta_c_sum + delta_c_i

        self.c_i_params_list[client] = new_c_i