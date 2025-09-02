import os

# Restrict each process to a single thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from effpref_fofp import Effpref
import numpy as np
import concurrent.futures
from tqdm import tqdm
from pandas import DataFrame
import time

print("All imported!")

master_seed = 6369 #42
rng_master = np.random.default_rng(master_seed)

def calculate_T(ps, pb, a, N, N0):
        return np.int32((1/(ps+pb))*(a*(N**(4/3)) - (2 - (ps + pb))*(N - N0)))

def simulation(parameters):
    np.random.seed(parameters['seed'])
    try:
        ps=parameters['ps']
        pb=parameters['pb']
        pn_s=parameters['pn_s']
        pn_b=parameters['pn_b']
        runs=parameters['runs']
        stats=parameters['stats']
        mode='yule'
        rho=parameters['rho']
        start_num=parameters['N0']
        mean_degree=parameters['mean_deg']
        a_in=parameters['a_in']
        a_out=parameters['a_out']
        rep = parameters['rep']
        
        mod = Effpref(
            ps=ps,
            pb=pb,
            pn_s=pn_s,
            pn_b=pn_b,
            runs=runs,
            stats=stats,
            mode=mode,
            rho=rho,
            start_num=start_num,
            mean_degree=mean_degree,
            a_in=a_in,
            a_out=a_out,
            rep=rep
            )

        mod.proceed()

        print(f"Rep {rep} of (ps, pb, pn_s, pn_b, rho): {(ps, pb, pn_s, pn_b, rho)} complete.")

        return mod.stat_dict
    
    except Exception as e:

        stat_dict = {stat: np.inf for stat in parameters['stats']}
        stat_dict['rep'] = parameters['rep']
        stat_dict['N'] = np.inf
        stat_dict['T'] = np.inf
        stat_dict['n'] = np.inf
        stat_dict['t'] = np.inf
        stat_dict['ps'] = parameters['ps']
        stat_dict['pb'] = parameters['pb']
        stat_dict['pn_s'] = parameters['pn_s']
        stat_dict['pn_b'] = parameters['pn_b']
        
        stat_list = []
        stat_list.append(stat_dict)

        return stat_list
        



def assemble_parameters(Ns, stats, param_options, num_reps=10, a=np.exp(-0.48), N0=5):

    param_list = []
    seeds = rng_master.integers(0, 2**32, size=num_reps)

    for ps in param_options:
        for pb in param_options:
            for pn_s in param_options:
                for pn_b in param_options:
                    for rho in param_options:
                        for rep in range(num_reps):
                            Ts = calculate_T(ps, pb, a, Ns, N0)

                            parameters={}
                            runs = {int(Ns[i]): int(Ts[i]) for i in range(len(Ns))[::-1]}
                            parameters['runs'] = runs
                            parameters['ps'] = ps
                            parameters['pb'] = pb
                            parameters['pn_s'] = pn_s
                            parameters['pn_b'] = pn_b
                            parameters['rho'] = rho
                            parameters['N0'] = 5
                            parameters['mean_deg'] = 50
                            parameters['a_in'] = 1
                            parameters['a_out'] = 1
                            parameters['stats'] = stats
                            parameters['rep'] = rep
                            parameters['seed'] = seeds[rep]

                            param_list.append(parameters)

    return param_list


def run_all(Ns, stats, param_options, max_workers, num_reps=10):
    start_time = time.time()
    param_list = assemble_parameters(Ns, stats, param_options, num_reps)
    
    local_time = time.strftime('%H:%M:%S', time.localtime())
    print(f"Getting started! Starting time is {local_time}")

    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for result in tqdm(executor.map(simulation, param_list), total=len(param_list)):
            print(f"Something's done! {time.time()-start_time:.2f} seconds elapsed.")
            results.extend(result)

    print(f"All done! {time.time()-start_time:.2f} seconds elapsed.")
    return results

Ns = 2000*np.arange(7) + 3000
stats = ["in_alpha", "out_alpha", "max_in_deg", "max_out_deg", "min_in_deg", "min_out_deg", "mean_deg", 
                   "weight_alpha", "in_strength_alpha", "out_strength_alpha", "in-out_TLS", 
                   "in-out_intercept", "in-out_strength_TLS", "in-out_strength_intercept", 
                   "reciprocity", "times_chosen_alpha"]

param_options = (0.3, 0.7)
max_workers = 48

results = run_all(Ns, stats, param_options, max_workers)

dff = DataFrame(results)

file_name = "scaling_experiment4.csv"
dff.to_csv(file_name, index=False)

print(f"Data saved to {file_name}")




