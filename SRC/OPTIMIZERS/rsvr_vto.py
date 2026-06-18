import torch
import torch.nn as nn
import copy

class RSVRVTOOptimizer:
    """
    Official PyTorch implementation of Algorithm 1: 
    Robust Stochastic Variance-Reduced Virtual Try-On (RSVR-VTO).
    """
    def __init__(self, model, criterion, lr=1e-4, inner_m=10, gamma=2.0, rho=0.1):
        self.model = model
        self.criterion = criterion  # Composite loss: L_geom + L_percept + L_adv
        self.lr = lr                # Primal learning rate (\eta)
        self.M = inner_m            # Inner loop step capacity
        self.gamma = gamma          # Dual penalty scaling parameter
        self.rho = rho              # Wasserstein uncertainty budget radius

    def compute_full_anchor_gradient(self, data_loader):
        """
        Step 1: Compute the absolute full anchor gradient (\mu_s) 
        over the stable reference state at the start of each epoch.
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        
        # Initialize anchor gradient storage
        anchor_gradients = [torch.zeros_like(p) for p in self.model.parameters() if p.requires_grad]
        total_samples = 0
        
        with torch.no_grad():
            for x, c, y_true, noise in data_loader:
                x, c, y_true, noise = x.to(device), c.to(device), y_true.to(device), noise.to(device)
                
                with torch.enable_grad():
                    # Forward pass at baseline state
                    y_pred = self.model(x, c, noise)
                    loss = self.criterion(y_pred, y_true)
                    grads = torch.autograd.grad(loss, self.model.parameters(), allow_unused=True)
                    
                    batch_size = x.size(0)
                    total_samples += batch_size
                    
                    idx = 0
                    for g in grads:
                        if g is not None:
                            anchor_gradients[idx] += g * batch_size
                            idx += 1
                            
        # Compute dynamic average over empirical dataset (\mu_s)
        mu_s = [g / total_samples for g in anchor_gradients]
        return mu_s

    def adversarial_inner_maximization(self, x, c, noise, y_true):
        """
        Step 2b: Compute worst-case environmental perturbations within the latent space 
        via internal maximization constrained by Wasserstein penalty.
        """
        # Clone perturbation vector to track worst case z_t^*
        z_perturbed = noise.clone().detach().requires_grad_(True)
        z_nominal = noise.clone().detach()
        
        # Internal maximization step size
        inner_lr = 0.01 
        
        for _ in range(5): # Iterative tracking of saddle point
            y_pred = self.model(x, c, z_perturbed)
            
            # Robust Surrogate objective: L(theta; z) - gamma * ||z - z_0||_2^2
            loss_nominal = self.criterion(y_pred, y_true)
            penalty = self.gamma * torch.norm(z_perturbed - z_nominal, p=2)**2
            surrogate_objective = loss_nominal - penalty
            
            # Gradient Ascent for Maximization
            grads = torch.autograd.grad(surrogate_objective, z_perturbed)[0]
            z_perturbed = z_perturbed + inner_lr * torch.sign(grads)
            z_perturbed = torch.clamp(z_perturbed, -self.rho, self.rho) # Enforce budget constraint
            
        return z_perturbed.detach()

    def train_epoch(self, data_loader, primal_optimizer):
        """
        Complete Epoch training tracking both inner and outer loops.
        """
        device = next(self.model.parameters()).device
        
        # 1. Compute Anchor Gradient (\mu_s)
        mu_s = self.compute_full_anchor_gradient(data_loader)
        
        # Clone model to preserve outer anchor parameter state (\theta^s_0)
        anchor_model = copy.deepcopy(self.model)
        anchor_model.eval()
        
        self.model.train()
        
        for x, c, y_true, noise in data_loader:
            x, c, y_true, noise = x.to(device), c.to(device), y_true.to(device), noise.to(device)
            
            # Inner Loop for Step t = 0 to M-1
            for t in range(self.M):
                # Step 2b: Worst-case environmental perturbation
                z_star = self.adversarial_inner_maximization(x, c, noise, y_true)
                
                # Active parameter gradient evaluation
                y_pred_active = self.model(x, c, z_star)
                loss_active = self.criterion(y_pred_active, y_true)
                grads_active = torch.autograd.grad(loss_active, self.model.parameters(), retain_graph=True)
                
                # Anchor parameter gradient evaluation
                y_pred_anchor = anchor_model(x, c, noise)
                loss_anchor = self.criterion(y_pred_anchor, y_true)
                grads_anchor = torch.autograd.grad(loss_anchor, anchor_model.parameters())
                
                # Step 2c: Construct Variance-Reduced Robust Stochastic Gradient Estimate (G_t)
                primal_optimizer.zero_grad()
                
                idx = 0
                for param, g_act, g_anc, m_s in zip(self.model.parameters(), grads_active, grads_anchor, mu_s):
                    if param.requires_grad:
                        # G_t = [ \nabla L(theta_t, z*) - \nabla L(theta_0, z_i) ] + mu_s
                        param.grad = (g_act - g_anc) + m_s
                        idx += 1
                
                # Step 2d: Update primal virtual try-on weights
                primal_optimizer.step()
