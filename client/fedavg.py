from .client import Client
import torch
from optimizer import *

class fedavg(Client):
    def __init__(self, device, model_func, received_vecs, dataset, lr, args, client_id, round_idx):   
        super(fedavg, self).__init__(device, model_func, received_vecs, dataset, lr, args, client_id, round_idx)
