import numpy as np
import os
import time
from effpref_fof import Effpref


# Set parameters
N_head    = 25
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
seed      =  1111 #3325 4561 6287
mode      = "yule"
network_mode = 2

stats = ["in_alpha", "out_alpha", "max_in_deg", "max_out_deg", "min_in_deg", "min_out_deg", "mean_deg", 
                   "weight_alpha", "in_strength_alpha", "out_strength_alpha", "in-out_TLS", 
                   "in-out_intercept", "in-out_strength_TLS", "in-out_strength_intercept", 
                   "reciprocity", "times_chosen_alpha", 
                   "clustering", "transitivity", "average_path_length", "assortativity",
                   "in_in_assortativity", "in_out_assortativity", "out_in_assortativity", "out_out_assortativity",
                   "deg_str_in_OLS", "deg_str_in_R2", "str_deg_in_OLS", "str_deg_in_R2", 
                   "deg_str_out_OLS", "deg_str_out_R2", "str_deg_out_OLS", "str_deg_out_R2"]

def run_simulation(
        N_head=N_head,
        t_head=t_head,
        ps_tail=ps_tail,
        pb_tail=pb_tail,
        rho=rho,
        start_num=start_num,
        mean_deg=mean_deg,
        a_in=a_in,
        a_out=a_out,
        pn_s=pn_s,
        pn_b=pn_b,
        seed=seed,
        mode=mode,
        network_mode=network_mode,
        stats=stats
        ):

      a = np.exp(-0.48) # correcting time factor

      # Calculate function parameters
      N = int(N_head * 1000)
      ps = 0.1 * ps_tail
      pb = 0.1 * pb_tail
      mean_deg = a*(N**(1/3))
      T = (1/(ps+pb))*(a*(N**(4/3)) - (2 - ps + pb)*(N - start_num))
      t_head = int(T/1000)
      #t_head = 2*int(N_head/rho)
      tmax = int(t_head * 1000)
      file_tail = f"final{network_mode}_{N_head}k_{t_head}k_0{ps_tail}_0{pb_tail}_{mode}_{rho}_{start_num}_{a_in}_{a_out}_{pn_s}_{pn_b}"

      # Make file for data
      os.makedirs(f"/Users/danielhoffman/Thesis_Local/Simulation data/{file_tail}", exist_ok=True)
      os.makedirs(f"/Users/danielhoffman/Thesis_Local/Simulation data/{file_tail}/{seed}", exist_ok=True)

      print(f"Folder Simulation data/{file_tail}/{seed} created?")
      print(f"N     = {N}, \
            \ntmax  = {tmax}, \
            \nps    = {ps}, \
            \npb    = {pb}, \
            \nmode  = {mode}, \
            \nmean  = {mean_deg:.2f}, \
            \nrho   = {rho}, \
            \nN0    = {start_num}, \
            \na_in  = {a_in}, \
            \na_out = {a_out}, \
            \npn_s  = {pn_s}, \
            \npn_b  = {pn_b}")

      # Define and run model
      mod = Effpref(num_nodes=N, 
                  ps=ps, 
                  pb=pb, 
                  tmax=tmax,
                  stats=stats,
                  file_tail=f"{file_tail}/{seed}", 
                  mode=mode, 
                  seed=seed, 
                  rho=rho, 
                  start_num=start_num,
                  mean_degree=mean_deg,
                  a_in=a_in,
                  a_out=a_out,
                  pn_s=pn_s,
                  pn_b=pn_b,
                  network_mode=network_mode)


      mod.proceed()

      print("fully proceeded")
      print(f"Total time elapsed: {time.time() - mod.start_time:.2f}")
      return mod.stat_dict[-1], file_tail

#run_simulation()