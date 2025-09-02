import numpy as np
from effpref_fof_abc import Effpref
from multiprocessing import Value, Lock, Pool, TimeoutError
import ctypes
import traceback

# Counters of how many sims we've run
sim_counter = Value(ctypes.c_int, 0)
sim_lock = Lock()


def calculate_T(ps, pb, a, N, N0):
    '''
    Calculates T for a network of size N to reach appropriate density.

    Arguments:
        ps (float)    - ps
        pb (float)    - pb
        a (float)     - scale parameter
        N (int array) - size of network
        N0 (int)      - starting nodes

    Returns:
        T (int array) - timesteps to run for needed density 

    '''
    return np.int32((1/(ps+pb))*(a*(N**(4/3)) - (2 - (ps + pb))*(N - N0)))

def distance_function(summary_stats):
    '''
    Computes a distance function incorporating the relevant summary stats.

    Arguments:
        summary_stats (dict) - dictionary with summary stats keyed to their names

    Returns:
        dist (float) - a distance value
    '''
    targets = {}
    targets['in_alpha']     = 2.5
    targets['out_alpha']    = 1.5
    targets['weight_alpha'] = 1.15
    targets['reciprocity']  = 0.04

    weights = {}
    weights['in_alpha']     = 1
    weights['out_alpha']    = 1
    weights['weight_alpha'] = 1
    weights['reciprocity']  = 1 / targets['reciprocity']

    dist = np.sum([weights[stat]*np.abs(summary_stats[stat]-targets[stat]) for stat in list(summary_stats)])
    return dist

    # target_in_alpha = 2.5
    # target_out_alpha = 1.5
    # target_weight_alpha = 1.15
    # target_reciprocity = 0.04

    # dist = (summary_stats['in_alpha'] - target_in_alpha)**2 + (summary_stats['out_alpha'] - target_out_alpha)**2 + (summary_stats)


def simulation(parameters):
    '''
    Contains one simulation run of the model.

    Arguments:
        parameters (dict) - dictionary containing ps, pb, pn_s, pn_b, and rho

    Returns:
        result_dict (dict) - dictionary containing summary stats
    '''

    ps = parameters['ps']
    pb = parameters['pb']
    pn_s = parameters['pn_s']
    pn_b = parameters['pn_b']
    rho  = parameters['rho']
    a = np.exp(-0.48)
    N0 = 4
    N = 3000
    T = calculate_T(ps, pb, a, N, N0)
    mean_deg = a*(N**(1/3))


    # stats = ["in_alpha", "out_alpha", "max_in_deg", "max_out_deg", "max_in_deg", "max_out_deg", "mean_deg", 
    #                "weight_alpha", "in_strength_alpha", "out_strength_alpha", "in-out_TLS", 
    #                "in-out_intercept", "in-out_strength_TLS", "in-out_strength_intercept", 
    #                "reciprocity"]
    
    stats = ["in_alpha", "out_alpha", "weight_alpha", "reciprocity"]

    # Define and run model
    mod = Effpref(num_nodes=N, 
                  ps=ps, 
                  pb=pb, 
                  tmax=T,
                  stats=stats,
                  mode="yule", 
                  rho=rho, 
                  start_num=N0,
                  mean_degree=mean_deg,
                  a_in=1.,
                  a_out=1.,
                  pn_s=pn_s,
                  pn_b=pn_b,
                  network_mode=2)
    
    mod.proceed()
    result_dict = mod.stat_dict[-1]

    return result_dict
    
    stats = ["in_alpha", "out_alpha", "weight_alpha", "reciprocity"]
    
def wrapped_model(parameters, t=None):
    #with Pool(1) as pool:
    try:
        result = simulation(parameters)
        #print(result)
        
        with sim_lock:
            sim_counter.value += 1
            if (sim_counter.value+1) % 10 == 0:
                print(f"{sim_counter.value+1} simulations run.")
        
        return result
        
    except Exception as e:
        pop_size = 100
        with open("simulation_errors2.log", "a") as f:
            f.write(f"Error with params {parameters}:\n")
            traceback.print_exc(file=f)
            f.write("\n---\n")
        if sim_counter.value <= 1.5*pop_size:
            return {'in_alpha': np.nan,
                    'out_alpha': np.nan,
                    'weight_alpha': np.nan,
                    'reciprocity': np.nan}
            #{k: np.nan for k in stats}
        else:
            return {'in_alpha': np.nan,
                    'out_alpha': np.nan,
                    'weight_alpha': np.nan,
                    'reciprocity': np.nan}
 

