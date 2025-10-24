import torch
import torch.nn as nn
import torch.nn.functional as F
class SupConLoss_SoftLabel(nn.Module):
    def __init__(self, temperature=0.07, sigma=1.0):
        super(SupConLoss_SoftLabel, self).__init__()
        self.temperature = temperature
        self.sigma = sigma

    def forward(self, features, labels):
        """
        features: (N, D) normalized embeddings
        labels: (N,) scores
        """
        device = features.device
        sim_matrix = torch.matmul(features, features.T) / self.temperature

        logits_max, _ = torch.max(sim_matrix, dim=1, keepdim=True)
        sim_matrix = sim_matrix - logits_max.detach()
        diff = labels.unsqueeze(0) - labels.unsqueeze(1)
        pos_mask = torch.exp(-(diff ** 2) / (2 * self.sigma ** 2))
        pos_mask.fill_diagonal_(0)

        # log-prob
        exp_sim = torch.exp(sim_matrix) * (1 - torch.eye(labels.size(0)).to(device))
        log_prob = sim_matrix - torch.log(exp_sim.sum(1, keepdim=True) + 1e-12)

        mean_log_prob_pos = (pos_mask * log_prob).sum(1) / (pos_mask.sum(1) + 1e-12)
        loss = -mean_log_prob_pos.mean()
        return loss