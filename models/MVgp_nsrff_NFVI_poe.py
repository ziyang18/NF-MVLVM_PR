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
import itertools
import random
import normflows as nf

torch.set_default_tensor_type(torch.DoubleTensor)

zitter = 1e-6

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

# Define Encoders for mu_v and log_sigma_v
class ViewEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super(ViewEncoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        self.swish = Swish()

    def forward(self, x):
        h = self.swish(self.fc1(x))
        h = self.swish(self.fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)


class VINF_MVLVM_poe(nn.Module):
    def __init__(self, num_batch, num_sample_pt, param_dict, Y,VI = False, device=None, ifPCA=True):
        super(VINF_MVLVM_poe, self).__init__()
        self.VI = VI
        self.device = device
        self.name = "VINF_MVLVM_poe"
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

        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()


        if ifPCA:
            pca = PCA(n_components=self.latent_dim)
            X = pca.fit_transform(self.Y[0].cpu())
        else:
            X = torch.randn(self.N, self.latent_dim, device=self.device)

        # self.mu_x = nn.Parameter(torch.tensor(X, device=self.device), requires_grad=True)  # shape: N * Q
        # self.log_sigma_x = nn.Parameter(torch.zeros(self.N, self.latent_dim, device=self.device), requires_grad=True)

        # # Define MLPs for mu_v and log_sigma_v
        # self.mlp_mu_v_list = nn.ModuleList()
        # self.mlp_log_sigma_v_list = nn.ModuleList()
        # for i in range(self.num_view):
        #     self.mlp_mu_v_list.append(nn.Sequential(
        #         nn.Linear(self.Y_dim[i], 64),
        #         nn.ReLU(),
        #         nn.Linear(64, 16),
        #         nn.ReLU(),
        #         nn.Linear(16, self.latent_dim)
        #     ))
        #     self.mlp_log_sigma_v_list.append(nn.Sequential(
        #         nn.Linear(self.Y_dim[i], 64),
        #         nn.ReLU(),
        #         nn.Linear(64, 16),
        #         nn.ReLU(),
        #         nn.Linear(16, self.latent_dim)
        #     ))
        self.encoder_list = nn.ModuleList()
        for i in range(self.num_view):
            self.encoder_list.append(ViewEncoder(self.Y_dim[i], self.latent_dim))

        # Placeholder for final combined latent variables
        self.mu_x = None
        self.log_sigma_x = None

        self.sampled_subsets, self.sampled_index_subsets = self.random_sample_subsets(k=1, seed=123)



        self.nfm_list = nn.ModuleList()
        for view in range(self.num_view):
            K = 8
            torch.manual_seed(0)
            latent_size = 2 * self.latent_dim
            b = torch.Tensor([1 if i % 2 == 0 else 0 for i in range(latent_size)])
            flows = []
            for i in range(K):
                s = nf.nets.MLP([latent_size, 2 * latent_size, latent_size], init_zeros=True)
                t = nf.nets.MLP([latent_size, 2 * latent_size, latent_size], init_zeros=True)
                if i % 2 == 0:
                    flows += [nf.flows.MaskedAffineFlow(b, t, s)]
                else:
                    flows += [nf.flows.MaskedAffineFlow(1 - b, t, s)]
                flows += [nf.flows.ActNorm(latent_size)]

            # Define flows
            # K = 16
            # torch.manual_seed(0)
            #
            # latent_size = 2 * self.latent_dim
            # hidden_units = 128
            # hidden_layers = 2
            #
            # flows = []
            # for i in range(K):
            #     flows += [nf.flows.AutoregressiveRationalQuadraticSpline(latent_size, hidden_layers, hidden_units)]
            #     flows += [nf.flows.LULinearPermute(latent_size)]

            # flows = [nf.flows.Planar(shape=2 * self.latent_dim) for _ in range(16)] #3层 planer
            q0 = nf.distributions.DiagGaussian(2 * self.latent_dim)

            if VI:
                target = nf.distributions.GaussianMixture(n_modes=self.num_m[view], dim=2 * self.latent_dim, loc=None,
                                                          scale=None,
                                                          weights=None, trainable=True)
                nfm = nf.NormalizingFlow(q0=q0, flows=flows, p=target)
            else:
                nfm = nf.NormalizingFlow(q0=q0, flows=flows)

            nfm.to(self.device)
            self.nfm_list.append(nfm)

    # def forward(self):
    #     """
    #     Forward pass to compute mu_v and log_sigma_v for each view.
    #     Returns:
    #         mu_v_list: list of Tensors (N, latent_dim)
    #         log_sigma_v_list: list of Tensors (N, latent_dim)
    #     """
    #     mu_v_list = []
    #     log_sigma_v_list = []
    #     for i in range(self.num_view):
    #         mu_v = self.mlp_mu_v_list[i](self.Y[i].to(torch.float64))
    #         log_sigma_v = self.mlp_log_sigma_v_list[i](self.Y[i].to(torch.float64))
    #         mu_v_list.append(mu_v)
    #         log_sigma_v_list.append(log_sigma_v)
    #     return mu_v_list, log_sigma_v_list

    def forward(self):
        mu_v_list = []
        log_sigma_v_list = []
        for i in range(self.num_view):
            mu_v, log_sigma_v = self.encoder_list[i](self.Y[i].to(torch.float64))
            mu_v_list.append(mu_v)
            log_sigma_v_list.append(log_sigma_v)
        return mu_v_list, log_sigma_v_list

    # def ProductOfExperts(self, mu_v, log_sigma_v):
    #     eps = 1e-4
    #     mu_stack = torch.stack(mu_v)
    #     logvar_stack = torch.stack(log_sigma_v)
    #
    #     var = torch.exp(logvar_stack) + eps
    #     T = 1. / var
    #     pd_mu = torch.sum(mu_stack * T, dim=0) / torch.sum(T, dim=0)
    #     pd_var = 1. / torch.sum(T, dim=0)
    #     pd_logvar = torch.log(pd_var)
    #     return pd_mu, pd_logvar

    def ProductOfExperts(self, mu_v, log_sigma_v):
        eps = 1e-4
        mu_stack = torch.stack(mu_v)
        #logvar_stack = torch.clamp(torch.stack(log_sigma_v), min=-10.0, max=5.0)  # clamp logvar to avoid tiny variance
        logvar_stack = torch.stack(log_sigma_v) # clamp logvar to avoid tiny variance
        var = torch.exp(logvar_stack) + eps
        T = 1. / (var + eps)
        pd_mu = torch.sum(mu_stack * T, dim=0) / (torch.sum(T, dim=0) + eps)
        pd_var = 1. / (torch.sum(T, dim=0) + eps)
        pd_logvar = torch.log(pd_var + eps)
        return pd_mu, pd_logvar

    def Get_latent_varible(self):
        mu_v, log_sigma_v = self.forward()
        self.mu_x, self.log_sigma_x = self.ProductOfExperts(mu_v, log_sigma_v)
        return self.mu_x, self.log_sigma_x

    def random_sample_subsets(self, k=1, seed = 123):
        if seed is not None:
            random.seed(seed)
        # 生成所有非空子集和对应位置
        Y = self.Y
        subsets = []
        index_subsets = []
        for r in range(1, len(Y) + 1):
            for combination in itertools.combinations(enumerate(Y), r):
                indices, elements = zip(*combination)
                subsets.append(list(elements))
                index_subsets.append(list(indices))

        # 确保 k 不超过可能子集的总数量
        if k > len(subsets):
            k = len(subsets)

        # 随机采样 k 个子集
        sampled_indices = random.sample(range(len(subsets)), k)
        sampled_subsets = [subsets[i] for i in sampled_indices]
        sampled_index_subsets = [index_subsets[i] for i in sampled_indices]

        return sampled_subsets, sampled_index_subsets

    def _compute_sm_basis(self, x_star=None, f_eval=False, view=0, index_subset=[0]):
        multiple_Phi = []
        current_sampled_spectral_list1 = []
        current_sampled_spectral_list2 = []

        # 正确获取所有视图的 mu_v 和 log_sigma_v
        mu_all, logvar_all = self.forward()

        # 选取子集进行 PoE 聚合
        mu = [mu_all[i] for i in index_subset]
        logvar = [logvar_all[i] for i in index_subset]
        mu_x, log_sigma_x = self.ProductOfExperts(mu, logvar)

        if f_eval:  # use to evaluate the latent function 'f'
            x = mu_x
        else:
            std = F.softplus(log_sigma_x)   # shape: N * Q
            eps = torch.randn_like(std)          # don't preselect/prefix it in __init__ function
            x = mu_x + eps * std
        #x=self.mu_x
        nfm = self.nfm_list[view]  # 每个view用自己的flow
        w, _ = nfm.sample(num_samples=self.num_samplept)
        #w1, w2 = torch.chunk(w, chunks=2, dim=-1)

        w1, w2 = torch.chunk(w, chunks=2, dim=-1)

        sampled_spectral_pt1 = w1
        sampled_spectral_pt2 = w2

        if x_star is not None:
            current_sampled_spectral_list1.append(sampled_spectral_pt1)
            current_sampled_spectral_list2.append(sampled_spectral_pt2)

        x_spectral1 = (2 * np.pi) * x.matmul(sampled_spectral_pt1.t())  # N * L/2
        x_spectral2 = (2 * np.pi) * x.matmul(sampled_spectral_pt2.t())  # N * L/2

        Phi_i_th = (torch.tensor(1.0 / (4 * self.num_samplept), device=self.device)).sqrt() * torch.cat([x_spectral1.cos() + x_spectral2.cos(), x_spectral1.sin() + x_spectral1.sin()], 1)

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

                Phistar_i_th = (torch.tensor(1.0 / (4 * self.num_samplept), device=self.device)).sqrt() * torch.cat([xstar_spectral1.cos()+xstar_spectral2.cos(), xstar_spectral1.sin()+ xstar_spectral1.sin()], 1)
                multiple_Phi_star.append(Phistar_i_th)
            return torch.cat(multiple_Phi, 1), torch.cat(multiple_Phi_star, 1)  #  N * (m * 2 L/2),  N_star * (M * L)


    def _compute_gram_approximate(self, Phi):  # shape:  (m*L) x (m*L)
        return Phi.t() @ Phi + (self.likelihood.noise + zitter).expand(Phi.shape[1], Phi.shape[1]).diag().diag()


    def _compute_gram_approximate_2(self, Phi):  # shape:  N x N
        return Phi @ Phi.T


    def _kl_div_qp(self,index_subset=[0]):

        # 正确获取所有视图的 mu_v 和 log_sigma_v
        mu_all, logvar_all = self.forward()

        # 选取子集进行 PoE 聚合
        mu = [mu_all[i] for i in index_subset]
        logvar = [logvar_all[i] for i in index_subset]
        mu_x, log_sigma_x = self.ProductOfExperts(mu, logvar)
        if torch.isnan(mu_x).any():
            print("mu",mu)
            print("log",logvar)
        if torch.isnan(mu_x).any():

            raise ValueError("NaN detected in mu_x")

        if torch.isnan(log_sigma_x).any():
            print(logvar)
            raise ValueError("NaN detected in log_sigma_x")
        # print(mu_x)
        # print(log_sigma_x)

        # shape: N x Q
        q_dist = torch.distributions.Normal(loc=mu_x, scale=F.softplus(log_sigma_x))
        p_dist = torch.distributions.Normal(loc=torch.zeros_like(q_dist.loc), scale=torch.ones_like(q_dist.loc))

        return kl_divergence(q_dist, p_dist).sum().div(self.N * self.latent_dim)

    def compute_lossv(self, batch_y, kl_option,view=0,index_subset=[0]):
        """
        :param batch_y:
        :return: approximate lower bound of negative log marginal likelihood
        batch_y = Y[view]
        """
        obs_dim = batch_y.shape[1]
        obs_num = batch_y.shape[0]
        batch_y = torch.tensor(batch_y, device=self.device, dtype=torch.double)
        Phi = self._compute_sm_basis(view=view, index_subset=index_subset)

        # negative log-marginal likelihood
        if Phi.shape[0]>Phi.shape[1]:  # if N > (m*L)
            Approximate_gram = self._compute_gram_approximate(Phi)  # shape:  (m * L） x  (m * L）
            L = torch.cholesky(Approximate_gram)
            Lt_inv_Phi_y = triangular_solve((Phi.t()).matmul(batch_y), L, upper=False)[0]

            # todo: need to double-check this part
            neg_log_likelihood = (0.5 / self.likelihood.noise) * (batch_y.pow(2).sum() - Lt_inv_Phi_y.pow(2).sum())
            neg_log_likelihood += lt_log_determinant(L)
            #neg_log_likelihood += (-self.num_samplept[view]) * 2 * self.likelihood.noise.sqrt()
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

        # === 加flow的reverse_kld loss ===
        # self.nfm_list[view] 是当前view对应的flow
        # print("neg_log_likelihood",neg_log_likelihood)
        if self.VI:
            nfm = self.nfm_list[view]
            nf_loss = nfm.reverse_kld(self.num_samplept)
            neg_log_likelihood += nf_loss
        # print("nf_loss",nf_loss)
        return neg_log_likelihood

    def compute_loss(self, batch_y, kl_option):
        # mu_x = self.mu_x
        # std = F.softplus(self.log_sigma_x)   # shape: N * Q
        # loss = 0.5*torch.sum(torch.log(std))

        #loss = -0.5 * (torch.sum(std) + torch.sum(mu_x ** 2) - torch.sum(torch.log(std)))


        total_loss = 0.0
        #eblo of all the single view

        # for i in range(self.num_view) :
        #     kl_x = self._kl_div_qp(index_subset=[i]).div(self.N * 50)
        #     total_loss = total_loss + self.compute_lossv(batch_y[i], kl_option,view = i,index_subset=[i]) + kl_x

        #eblo of full view
        kl_x = self._kl_div_qp(index_subset=list(range(self.num_view))).div(self.N * 50)
        for i in range(self.num_view) :
            total_loss = total_loss + self.compute_lossv(batch_y[i], kl_option,view = i,index_subset=list(range(self.num_view)))
        total_loss = total_loss+ kl_x

        # #eblo of subsample
        # for i in range(len(self.sampled_index_subsets)):
        #     kl_x = self._kl_div_qp(index_subset=self.sampled_index_subsets[i]).div(self.N * 50)
        #     for j, y in enumerate(self.sampled_subsets[i]):
        #         # print("self.sampled_subsets[i]",len(self.sampled_subsets[i]))
        #         # print("view=self.sampled_index_subsets[i]",self.sampled_index_subsets[i])
        #         # print("view=self.sampled_index_subsets[i][j]",self.sampled_index_subsets[i][j])
        #         # print("y",y.size())
        #         total_loss = total_loss + self.compute_lossv(y, kl_option, view=self.sampled_index_subsets[i][j], index_subset=self.sampled_index_subsets[i])
        #     total_loss = total_loss + kl_x
        #
        #
        #     #total_loss = self.compute_losse(batch_y, kl_option) + self.compute_lossd(batch_y, kl_option)
        return  total_loss



    #
    # def compute_loss(self, batch_y, kl_option):
    #     # mu_x = self.mu_x
    #     # std = F.softplus(self.log_sigma_x)   # shape: N * Q
    #     # loss = 0.5*torch.sum(torch.log(std))
    #
    #     #loss = -0.5 * (torch.sum(std) + torch.sum(mu_x ** 2) - torch.sum(torch.log(std)))
    #     kl_x = self._kl_div_qp().div(self.N * 50)
    #     total_loss = 0.0
    #     for i in range(self.num_view) :
    #         total_loss = total_loss + self.compute_lossv(batch_y[i], kl_option,view = i )
    #
    #     total_loss = total_loss + kl_x
    #     #total_loss = self.compute_losse(batch_y, kl_option) + self.compute_lossd(batch_y, kl_option)
    #     return  total_loss

    def f_eval(self, batch_y, x_star=None,view = 0):
        """
            evaluation of the latent mapping function

            x_star:         prediction input                            shape: N_star * Q
            batch_y:        observations for characterizing the GP      shape: N * obs_dim
        """
        batch_y = torch.tensor(batch_y[view], device=self.device, dtype=torch.double)

        if x_star is None:
            x_star,_ = self.Get_latent_varible()

        Phi, Phi_star = self._compute_sm_basis(x_star=x_star, f_eval=True, view=view)

        cross_matrix = Phi_star @ Phi.T                                  # shape: N_star * N

        k_matrix = self._compute_gram_approximate_2(Phi=Phi)             # shape: N * N
        C_matrix = k_matrix + self.likelihood.noise * torch.eye(self.N, device=self.device)
        #C_matrix = k_matrix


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

    GPLVM_model = VINF_MVLVM_poe(setting_dict['num_batch'],
                            setting_dict['num_sample_pt'],
                            setting_dict,
                            Y,VI = False,
                            device="cpu").to("cpu")
    # GPLVM_model.likelihood.noise=0.5
    # GPLVM_model.likelihood.requires_grad_(False)
    #phi = GPLVM_model._compute_sm_basisd()
    print(GPLVM_model.compute_loss(Y,kl_option=False))
    #print(GPLVM_model._compute_gram_approximate_2(phi).size())
    #print(GPLVM_model.compute_loss(batch_y = Y, kl_option=setting_dict['kl_option']))

    # 查看模型的所有训练参数
    for name, param in GPLVM_model.named_parameters():
        print(f"Name: {name}, Shape: {param.shape}, Requires Grad: {param.requires_grad}")


    mu_x,log_sigma_x = GPLVM_model.Get_latent_varible()

    # Output the results
    print("mu_x:", mu_x)
    print("log_sigma_x:", log_sigma_x)