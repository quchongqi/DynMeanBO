import math

from typing import Optional, Dict
import torch
from torch import Tensor

from gpytorch.priors.torch_priors import GammaPrior
from botorch.models import (
    FixedNoiseGP,
    SingleTaskGP
)
from gpytorch.means import (
    ConstantMean
)

from gpytorch.kernels import (
    ScaleKernel,
    MaternKernel,
    RBFKernel
)
from gpytorch.priors import (
    NormalPrior,
    GammaPrior,
    LogNormalPrior
)
from gpytorch.constraints.constraints import GreaterThan
from gpytorch.likelihoods import GaussianLikelihood

from botorch.models.gp_regression import MIN_INFERRED_NOISE_LEVEL
MAP_KWARGS = ['likelihood', 'mean_module', 'covar_module']
PYRO_KWARGS = ['pyro_model', 'disable_progbar', 'warmup', 'num_samples', 'thinning']
MODELS = {
    'FixedNoiseGP': FixedNoiseGP,
    'SingleTaskGP': SingleTaskGP,
}

#---------------my new code---------------
from botorch.utils.prior import (
    DefaultPrior,
)

def parse_hyperparameters(gp_params, dims, prior_location: Optional[Tensor] = None, dim_scaling: bool = False):
    if prior_location is not None:
        poly_loc = convert_prior_to_mean(prior_location)
    else:
        poly_loc = torch.zeros((dims, 2))

    const_params = gp_params.get('const', {})
    ls_params = gp_params.get('ls', {})
    ops_params = gp_params.get('ops', {})
    noise_params = gp_params.get('noise', {})
    if dim_scaling:
        ls_params['loc'] = ls_params['loc'] + math.log(dims)

    
    p_params = gp_params.get('poly', {'magnitude': 0, 'scale': 1})
    poly_params = {'loc': poly_loc * p_params['magnitude'], 'scale': p_params['scale']}

    return const_params, poly_params, ls_params, ops_params, noise_params


def parse_constraints(gp_constraints):
    ls_constraint = gp_constraints.get('ls', 1e-4)
    scale_constraint = gp_constraints.get('scale', 1e-4)
    noise_constraint = gp_constraints.get('noise', 1e-4)

    return ls_constraint, scale_constraint, noise_constraint

# ------------------------ my new code-----------------
# Set mean function: DecayPriorMean
from gpytorch.means import Mean
class DecayPriorMean(Mean):
    ''''
    A: The amplitude of the prior distribution. Default value: A = 1
    B: Default value:B=0
    normal_dist_norm: A prior distribution between input values normalzed to [0,1]
    gamma: A prior attenuation factor. Default value: gamma = 1
    t: The number of times it has been currently evaluated
    user_prior: DefaultPrior
    '''
    def __init__(self, A, B, gamma, user_prior):
        super().__init__()
        if A is None:
            self.A = 1
        else:
            self.A = A  
        if B is None:
            self.B = 0
        else:
            self.B = B
        if gamma is None:
            self.gamma = torch.tensor(1.0).double()
        else:
            self.gamma = torch.tensor(gamma)
        self.t = 0
        self.user_prior = user_prior

    def update_t(self, t):
        self.t = t
 
    def forward(self, x):
        r_t = torch.exp(-self.gamma * self.t)
        pi_x = self.user_prior.normalized_evaluate(x)
        m_prior = self.A * pi_x + self.B
        return (r_t * m_prior).double()


def get_covar_module(model_name, dims, prior_location: Tensor = None, gp_params: Dict = None, gp_constraints: Dict = {}, user_prior: DefaultPrior = None, dynmeanbo_params: Tensor = None):

    const_params, poly_params, ls_params, ops_params, noise_params = parse_hyperparameters(
        gp_params, dims, prior_location=prior_location, dim_scaling=('highdim' in model_name))
    ls_constraint, scale_constraint, noise_constraint = parse_constraints(
        gp_constraints)
    
    #----------- my new code----------
    A = dynmeanbo_params.get('A', None)
    B = dynmeanbo_params.get('B', None)
    gamma = dynmeanbo_params.get('gamma', None)
    user_prior = user_prior
    #-------------------------------------------
    COVAR_MODULES = {
        'singletask_default':
        {
            'covar_module': None,
            'likelihood': None,
        },
        'singletask_lognormal_rbf':
        {
            'mean_module': ConstantMean(NormalPrior(**const_params)),
            'covar_module': ScaleKernel(
                base_kernel=RBFKernel(                         
                    ard_num_dims=dims,
                    lengthscale_prior=LogNormalPrior(**ls_params),
                    lengthscale_constraint=GreaterThan(ls_constraint)
                ),
                outputscale_prior=LogNormalPrior(**ops_params),
                outputscale_constraint=GreaterThan(scale_constraint)
            ),
            'likelihood': GaussianLikelihood(LogNormalPrior(**noise_params),
                                             noise_constraint=GreaterThan(
                                                 noise_constraint)
                                             ),
        },
        'singletask_lognormal_matern':
        {
            'mean_module': ConstantMean(NormalPrior(**const_params)),
            'covar_module': ScaleKernel(
                base_kernel=MaternKernel(                         # default:Matern2/5
                    ard_num_dims=dims,
                    lengthscale_prior=LogNormalPrior(**ls_params),
                    lengthscale_constraint=GreaterThan(ls_constraint)
                ),
                outputscale_prior=LogNormalPrior(**ops_params),
                outputscale_constraint=GreaterThan(scale_constraint)
            ),
            'likelihood': GaussianLikelihood(LogNormalPrior(**noise_params),
                                             noise_constraint=GreaterThan(
                                                 noise_constraint)
                                             ),
        },
        # --------------my new code: a prior mean function decay model---------------------
        'singletask_dynmeanbo_rbf':
        {
            'mean_module': DecayPriorMean(A, B, gamma, user_prior),
            'covar_module': ScaleKernel(
                base_kernel=RBFKernel(                         # default:Matern2/5
                    ard_num_dims=dims,
                    lengthscale_prior=LogNormalPrior(**ls_params),
                    lengthscale_constraint=GreaterThan(ls_constraint)
                ),
                outputscale_prior=LogNormalPrior(**ops_params),
                outputscale_constraint=GreaterThan(scale_constraint)
            ),
            'likelihood': GaussianLikelihood(LogNormalPrior(**noise_params),
                                             noise_constraint=GreaterThan(
                                                 noise_constraint)
                                             ),
        },
        'singletask_dynmeanbo_matern':
        {
            'mean_module': DecayPriorMean(A, B, gamma, user_prior),
            'covar_module': ScaleKernel(
                base_kernel=MaternKernel(                         # default:Matern2/5
                    ard_num_dims=dims,
                    lengthscale_prior=LogNormalPrior(**ls_params),
                    lengthscale_constraint=GreaterThan(ls_constraint)
                ),
                outputscale_prior=LogNormalPrior(**ops_params),
                outputscale_constraint=GreaterThan(scale_constraint)
            ),
            'likelihood': GaussianLikelihood(LogNormalPrior(**noise_params),
                                             noise_constraint=GreaterThan(
                                                 noise_constraint)
                                             ),
        },
    }
    return COVAR_MODULES[model_name]


def convert_prior_to_mean(prior_location, quad_norm: float = 0.25):
    dim = len(prior_location)
    unnorm_quad = torch.ones((dim, 1))
    unnorm_linear = -prior_location.reshape(-1, 1) * 2
    mean_prior = -torch.cat((unnorm_linear, unnorm_quad), dim=1)
    return mean_prior
