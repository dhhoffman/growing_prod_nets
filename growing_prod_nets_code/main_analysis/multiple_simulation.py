from run_effpref_fof import run_simulation
from time import time
from pandas import DataFrame
import os

# Set parameters
N_head    = 20
t_head    = 20
ps_tail   = 4.5
pb_tail   = 0.8
rho       = 0.29
start_num = 20
mean_deg  = 50
a_in      = 1
a_out     = 1
pn_s      = 0.29
pn_b      = 0.65
#seed      =  1111 #3325 4561 6287
mode      = "yule"
network_mode = 2

#file_tail = f"final{network_mode}_{N_head}k_{t_head}k_0{ps_tail}_0{pb_tail}_{mode}_{rho}_{start_num}_{a_in}_{a_out}_{pn_s}_{pn_b}"

stats = ["in_alpha", "out_alpha", "max_in_deg", "max_out_deg", "min_in_deg", "min_out_deg", "mean_deg", 
                   "weight_alpha", "in_strength_alpha", "out_strength_alpha", "in-out_TLS", 
                   "in-out_intercept", "in-out_strength_TLS", "in-out_strength_intercept", 
                   "reciprocity", "times_chosen_alpha", 
                   "clustering", "transitivity", "average_path_length", "assortativity",
                   "in_in_assortativity", "in_out_assortativity", "out_in_assortativity", "out_out_assortativity",
                   "deg_str_in_OLS", "deg_str_in_R2", "str_deg_in_OLS", "str_deg_in_R2", 
                   "deg_str_out_OLS", "deg_str_out_R2", "str_deg_out_OLS", "str_deg_out_R2"]

seeds = [18587, 6771, 11821, 55828, 9662, 82877, 26416, 61084, 91498, 69104]
#[88562, 27896, 24582, 51678, 57552, 88654, 23241, 26474, 21289, 58616]
#[629, 14800, 26427, 3465, 51018, 85923, 90821, 8848, 71054, 35642] 
#[15242, 29905, 78306, 70836, 46645, 58135, 47867, 31800, 87328, 32630]

overtime = time()
result_list = []

for i, seed in enumerate(seeds):
    res, file_tail = run_simulation(N_head=N_head,
                                    seed=seed)
    result_list.append(res)
    df = DataFrame([res])

    if i ==0:
        os.makedirs(f"Simulation data/{file_tail}", exist_ok=True)
        df.to_csv(f'Simulation data/{file_tail}/multiple_simulation_results.csv',
                  header=False,
                  index=False,
                  mode='a')
    else:
        df.to_csv(f'Simulation data/{file_tail}/multiple_simulation_results.csv',
                  header=False,
                  index=False,
                  mode='a')

    print(f"{seed} completed. {time() - overtime:.2f} total seconds elapsed.")

result_df = DataFrame(result_list)

#os.makedirs(f"Simulation data/{file_tail}", exist_ok=True)
print(result_df)
# result_df.to_csv(f'Simulation data/{file_tail}/multiple_simulation_results.csv',
#                  index=False,
#                  mode='a')
