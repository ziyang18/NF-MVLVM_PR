from models_utility.function_gp import lt_log_determinant
from torch import triangular_solve
from sklearn.decomposition import PCA
import numpy as np
import torch
from torch import nn
from torch.distributions.multivariate_normal import MultivariateNormal as MVN
from torch.distributions import kl_divergence
from torch.nn import functional as F
import gpytorch

torch.set_default_tensor_type(torch.DoubleTensor)
# torch.set_default_tensor_type(torch.FloatTensor)

zitter = 1e-8


class MV_NGLVM(nn.Module):
    def __init__(self, num_batch, num_sample_pt, param_dict, Y, device=None, ifPCA=True):
        super(MV_NGLVM, self).__init__()
        self.device = device
        self.name = "MV_NGLVM"
        self.num_view = len(Y)
        self.num_batch = num_batch
        self.num_samplept = num_sample_pt  # L/2 the number of spectral points
        self.latent_dim = param_dict['latent_dim']  # Q
        self.N = param_dict['N']                    # !!!
        self.num_m = param_dict['num_m']  #list
        #self.num_mv2 = param_dict['num_mv2']   # m the number of alpha
        self.noise = param_dict['noise_err']
        self.lr_hyp = param_dict['lr_hyp']

        Y_tep= []
        Y_dim = []
        for i in range(self.num_view):
            Y_dim.append(Y[i].shape[1])
            Y_tep.append(torch.tensor(Y[i],device=self.device))
        self.Y_dim = Y_dim #list
        self.Y = Y_tep

        total_num_sample = []
        for i in range(self.num_view):
            total_num_sample.append(self.num_samplept * self.num_m[i])
        self.total_num_sample = total_num_sample #list


        # self.likelihood = Gaussian(variance=self.noise, device=device) if likelihood == None else likelihood
        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()

        log_weight = []
        rho = []
        mu1=[]
        mu2=[]
        for i in range(self.num_view):
            log_weight.append(nn.Parameter(torch.randn(self.num_m[i], 1, device=self.device), requires_grad=True))
            rho.append(nn.Parameter(torch.zeros(self.num_m[i], device=self.device), requires_grad=True))
            # shape: m * 1
            if self.num_m[i] == 1:
                # if SE kernel is used, then self.mu = 0, and requires_grad=False
                mu1.append(nn.Parameter(torch.zeros(self.num_m[i], self.latent_dim, device=self.device),
                                          requires_grad=False))
                mu2.append(nn.Parameter(torch.zeros(self.num_m[i], self.latent_dim, device=self.device),
                                        requires_grad=False))
            else:
                mu1.append(nn.Parameter(torch.zeros(self.num_m[i], self.latent_dim, device=self.device),
                                        requires_grad=True))
                mu2.append(nn.Parameter(torch.zeros(self.num_m[i], self.latent_dim, device=self.device),
                                        requires_grad=True))

        self.log_weight = nn.ParameterList(log_weight)
        self.rho = nn.ParameterList(rho)
        self.mu1 = nn.ParameterList(mu1)
        self.mu2 = nn.ParameterList(mu2)

        log_std1 = []
        log_std2 = []
        for i in range(self.num_view):
            log_std1.append(nn.Parameter(torch.ones(self.num_m[i], self.latent_dim, device=self.device)))
            log_std2.append(nn.Parameter(torch.ones(self.num_m[i], self.latent_dim, device=self.device)))
        self.log_std1 = nn.ParameterList(log_std1)
        self.log_std2 = nn.ParameterList(log_std2)


        if ifPCA:
            pca = PCA(n_components=self.latent_dim)
            X = pca.fit_transform(self.Y[0].cpu())
        else:
            X = torch.randn(self.N, self.latent_dim, device=self.device)

        self.mu_x = nn.Parameter(torch.tensor(X, device=self.device), requires_grad=True)  # shape: N * Q
        self.log_sigma_x = nn.Parameter(torch.zeros(self.N, self.latent_dim, device=self.device), requires_grad=True)

    def _compute_sm_basis(self, x_star=None, f_eval=False, view=0):
        multiple_Phi = []
        current_sampled_spectral_list1 = []
        current_sampled_spectral_list2 = []

        if f_eval:  # use to evaluate the latent function 'f'
            x = self.mu_x
        else:
            std = F.softplus(self.log_sigma_x)   # shape: N * Q
            eps = torch.randn_like(std)          # don't preselect/prefix it in __init__ function
            x = self.mu_x + eps * std
        #x=self.mu_x
        # sample form q(x)
        SM_weight = F.softplus(self.log_weight[view]) #alpha m*1
        SM_std1 = F.softplus(self.log_std1[view]) #m * 2Q * 2Q
        SM_std2 = F.softplus(self.log_std2[view])  # m * 2Q * 2Q
        rho = self.rho[view]
        for i_th in range(self.num_m[view]):  # TODO: check if it can be improved without using for
            SM_eps1 = torch.randn(self.num_samplept, self.latent_dim, device=self.device) # L/2 * 2Q
            SM_eps2 = torch.randn(self.num_samplept, self.latent_dim, device=self.device)
            '''
            std = SM_std[i_th].t().matmul(SM_std[i_th])
            #std = (SM_std[i_th] + SM_std[i_th].t())/2 # sysmetric
            std =  std + (1e-06) * torch.eye(std.size(0))
            L1 = torch.linalg.cholesky(std) # 2Q * 2Q
            # torch.cat((self.mu1[i_th],self.mu2[i_th]),dim =0) 1 * 2Q
            sampled_spectral_pt = torch.cat((self.mu1[i_th],self.mu2[i_th]),dim =0) + SM_eps.matmul(L1)  #  L/2 * 2Q
            # 取前Q列
            sampled_spectral_pt1 =  sampled_spectral_pt[:, :self.latent_dim]
            sampled_spectral_pt2 = sampled_spectral_pt[:, -self.latent_dim:]
            '''
            sampled_spectral_pt1 = self.mu1[view][i_th] + SM_std1[i_th] * SM_eps1
            sampled_spectral_pt2 = self.mu2[view][i_th] + rho[i_th] * (SM_std2[i_th] / SM_std1[i_th]) * (
                        sampled_spectral_pt1 - self.mu1[view][i_th]) + torch.sqrt(1 - rho[i_th] ** 2) * SM_std1[i_th] * SM_eps2

            #reparemeteried trick sample form p(w)
            # # randomly change the sign of sampled spectral points
            # sign = torch.randint_like(sampled_spectral_pt,low=0,high=2)
            # sign[sign==0]=-1
            # sampled_spectral_pt = sign * sampled_spectral_pt

            if x_star is not None:
              current_sampled_spectral_list1.append(sampled_spectral_pt1)
              current_sampled_spectral_list2.append(sampled_spectral_pt2)

            x_spectral1 = (2 * np.pi) * x.matmul(sampled_spectral_pt1.t())    # N * L/2
            x_spectral2 = (2 * np.pi) * x.matmul(sampled_spectral_pt2.t())  # N * L/2

            Phi_i_th = (SM_weight[i_th] / (4 * self.num_samplept)).sqrt() * torch.cat([x_spectral1.cos()+x_spectral2.cos(), x_spectral1.sin()+ x_spectral1.sin()], 1)

            multiple_Phi.append(Phi_i_th)

        if x_star is None:
            #print(torch.cat(multiple_Phi, 1).size())
            return torch.cat(multiple_Phi, 1)  #  N * (m * L）
        else:
            multiple_Phi_star = []
            for i_th, current_sampled in enumerate(current_sampled_spectral_list1):
                current_sampled1 = current_sampled
                current_sampled2 = current_sampled_spectral_list2[i_th]
                xstar_spectral1 = (2 * np.pi) * x.matmul(current_sampled1.t())  # N * L/2
                xstar_spectral2 = (2 * np.pi) * x.matmul(current_sampled2.t())  # N * L/2
                #xstar_spectral = (2 * np.pi) * x_star.matmul(current_sampled.t())

                Phistar_i_th = (SM_weight[i_th] / (4 * self.num_samplept)).sqrt() * torch.cat([xstar_spectral1.cos()+xstar_spectral2.cos(), xstar_spectral1.sin()+ xstar_spectral1.sin()], 1)
                multiple_Phi_star.append(Phistar_i_th)
            return torch.cat(multiple_Phi, 1), torch.cat(multiple_Phi_star, 1)  #  N * (m * 2 L/2),  N_star * (M * L)


    def _compute_gram_approximate(self, Phi):  # shape:  (m*L) x (m*L)
        return Phi.t() @ Phi + (self.likelihood.noise + zitter).expand(Phi.shape[1], Phi.shape[1]).diag().diag()


    def _compute_gram_approximate_2(self, Phi):  # shape:  N x N
        return Phi @ Phi.T


    def _kl_div_qp(self):

        # shape: N x Q
        q_dist = torch.distributions.Normal(loc=self.mu_x, scale= F.softplus(self.log_sigma_x))
        p_dist = torch.distributions.Normal(loc=torch.zeros_like(q_dist.loc), scale=torch.ones_like(q_dist.loc))

        return kl_divergence(q_dist, p_dist).sum().div(self.N * self.latent_dim)

    def compute_lossv(self, batch_y, kl_option,view=0):
        """
        :param batch_y:
        :return: approximate lower bound of negative log marginal likelihood
        batch_y = Y[view]
        """
        obs_dim = batch_y.shape[1]
        obs_num = batch_y.shape[0]
        batch_y = torch.tensor(batch_y, device=self.device, dtype=torch.double)
        Phi = self._compute_sm_basis(view = view)

        # negative log-marginal likelihood
        if Phi.shape[0]>Phi.shape[1]:  # if N > (m*L)
        #if Phi.shape[0] > 0:  # if N > (m*L)

            Approximate_gram = self._compute_gram_approximate(Phi)  # shape:  (m * L） x  (m * L）
            L = torch.cholesky(Approximate_gram)
            Lt_inv_Phi_y = triangular_solve((Phi.t()).matmul(batch_y), L, upper=False)[0]

            # todo: need to double-check this part
            neg_log_likelihood = (0.5 / self.likelihood.noise) * (batch_y.pow(2).sum() - Lt_inv_Phi_y.pow(2).sum())
            neg_log_likelihood += lt_log_determinant(L)
            neg_log_likelihood += (-self.total_num_sample[view]) * 2 * self.likelihood.noise.sqrt()
            neg_log_likelihood += 0.5 * obs_num * (np.log(2 * np.pi) + 2 * self.likelihood.noise.sqrt())

        else:
            k_matrix = self._compute_gram_approximate_2(Phi=Phi) # shape: N x N
            C_matrix = k_matrix + self.likelihood.noise * torch.eye(self.N, device=self.device)
            L = torch.cholesky(C_matrix) # shape: N x N
            L_inv_y = triangular_solve(batch_y, L, upper=False)[0]

            # todo: I dont know why it does not work ...  # shape: y_dim x N (y_dim number of independent dimensions)
            # dist_y_mean = torch.zeros_like(batch_y.T)  # shape: y_dim x N
            # dist_y = MVN(loc=dist_y_mean, scale_tril=L)   # shape: y_dim x N x N
            # log_likelihood = dist_y.log_prob(batch_y.T).sum().div(obs_dim * obs_num)

            # compute log-likelihood by ourselves
            constant_term = 0.5 * obs_num * np.log(2 * np.pi) * obs_dim
            log_det_term = torch.diagonal(L, dim1=-2, dim2=-1).sum().log() * obs_dim
            yy = 0.5 * L_inv_y.pow(2).sum()
            neg_log_likelihood = (constant_term + log_det_term + yy).div(obs_dim * obs_num)
        return neg_log_likelihood


    def compute_loss(self, batch_y, kl_option):
        # mu_x = self.mu_x
        # std = F.softplus(self.log_sigma_x)   # shape: N * Q
        # loss = 0.5*torch.sum(torch.log(std))

        #loss = -0.5 * (torch.sum(std) + torch.sum(mu_x ** 2) - torch.sum(torch.log(std)))
        kl_x = self._kl_div_qp().div(self.N * 50)
        total_loss = 0.0
        for i in range(self.num_view) :
            total_loss = total_loss + self.compute_lossv(batch_y[i], kl_option,view = i )

        total_loss = total_loss + kl_x
        #total_loss = self.compute_losse(batch_y, kl_option) + self.compute_lossd(batch_y, kl_option)
        return  total_loss

    def f_eval(self, batch_y, x_star=None,view = 0):
        """
            evaluation of the latent mapping function

            x_star:         prediction input                            shape: N_star * Q
            batch_y:        observations for characterizing the GP      shape: N * obs_dim
        """
        batch_y = torch.tensor(batch_y[view], device=self.device, dtype=torch.double)

        if x_star is None:
            x_star = self.mu_x

        Phi, Phi_star = self._compute_sm_basis(x_star=x_star, f_eval=True, view=view)

        cross_matrix = Phi_star @ Phi.T                                  # shape: N_star * N

        k_matrix = self._compute_gram_approximate_2(Phi=Phi)             # shape: N * N
        C_matrix = k_matrix + self.likelihood.noise * torch.eye(self.N, device=self.device)

        L = torch.cholesky(C_matrix)                                    # shape: N x N
        L_inv_y = triangular_solve(batch_y, L, upper=False)[0]          # inv(L) * y
        K_L_inv = triangular_solve(cross_matrix.T, L, upper=False)[0]   # inv(L) * K_{N, N_star}

        f_star = K_L_inv.T @ L_inv_y                          # shape: N_star * obs_dim
        #print("K_L_inv.T", K_L_inv.T.shape)
        return f_star, k_matrix


def ssgpr_sm():
    return None

if __name__ == "__main__":
    Y1 = torch.tensor(np.arange(-5, 5, 0.1).reshape(-1, 5))
    Y2 = torch.tensor(np.arange(-5, 5, 0.1).reshape(-1, 5))
    Y = [Y1, Y2]
    setting_dict = {}
    setting_dict['num_m'] = [2,2]
    #setting_dict['num_mv2'] = 2  # if num_m = 1, it is using SE kernel
    setting_dict['num_sample_pt'] = 50
    setting_dict['num_total_pt'] =[setting_dict['num_m'][0]* setting_dict['num_sample_pt'],
                                   setting_dict['num_m'][1] * setting_dict['num_sample_pt']]
    print(setting_dict['num_total_pt'])
    setting_dict['num_batch'] = 1
    setting_dict['lr_hyp'] = .01
    setting_dict['iter'] = 100
    setting_dict['num_repexp'] = 1
    setting_dict['kl_option'] = True  # if adding X regularization in loss function
    setting_dict['noise_err'] = 100.0
    setting_dict['latent_dim'] = 2
    setting_dict['N'] = Y1.shape[0]

    #print(Y.shape)
    setting_dict['noise_err'] = .05 * Y1.std()

    GPLVM_model = MV_NSRFF_GPLVM2(setting_dict['num_batch'],
                            setting_dict['num_sample_pt'],
                            setting_dict,
                            Y,
                            device="cpu").to("cpu")
    # GPLVM_model.likelihood.noise=0.5
    # GPLVM_model.likelihood.requires_grad_(False)
    #phi = GPLVM_model._compute_sm_basisd()
    print(GPLVM_model.compute_loss(Y,kl_option=False))
    #print(GPLVM_model._compute_gram_approximate_2(phi).size())
    #print(GPLVM_model.compute_loss(batch_y = Y, kl_option=setting_dict['kl_option']))