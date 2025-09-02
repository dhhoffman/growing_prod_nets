import os

# Restrict each process to a single thread
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import pyabc
from simulation_functions_2 import wrapped_model
import logging

# Set logging settings
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

# target statistics
observation = {'in_alpha': 2.2,
               'out_alpha': 1.6,
               'weight_alpha': 1.15,
               'reciprocity': 0.1}

# uniform prior
prior = pyabc.Distribution(ps=pyabc.RV("beta", 5, 2), #previously uniform 0.5, 1
                           pb=pyabc.RV("beta", 2, 5), #previously uniform 1, 0.5
                           pn_s=pyabc.RV("uniform", 0, 1),
                           pn_b=pyabc.RV("uniform", 0, 1),
                           rho=pyabc.RV("uniform", 0, 1))
                           
prior = pyabc.Distribution(ps=pyabc.RV("beta", 10, 2), #previously uniform 0.5, 1
                           pb=pyabc.RV("beta", 2, 2), #previously uniform 1, 0.5
                           pn_s=pyabc.RV("beta", 4, 8),
                           pn_b=pyabc.RV("beta", 8, 4),
                           rho=pyabc.RV("beta", 4, 8))
                           
b = 4
a = (0.1*b + 0.8)/0.9

d = 4
c = (0.3*b + 0.4)/0.7
                           
prior = pyabc.Distribution(ps=pyabc.RV("beta", b, a), #previously uniform 0.5, 1
                           pb=pyabc.RV("beta", a, b), #previously uniform 1, 0.5
                           pn_s=pyabc.RV("beta", c, d),
                           pn_b=pyabc.RV("beta", d, c),
                           rho=pyabc.RV("beta", c, d))

# database
#db_path = pyabc.create_sqlite_db_id(file_="abc_test2.db")
db_path = "sqlite:///abc_test9.db"

# distance function
distance = pyabc.AdaptivePNormDistance(
    p=1,
    scale_function=pyabc.distance.pcmad,
    scale_log_file='scaling_history9.csv'
)

# abc object
abc = pyabc.ABCSMC(
    models=wrapped_model,
    parameter_priors=prior,
    distance_function=distance,
    population_size=500,
    sampler=pyabc.MulticoreEvalParallelSampler(n_procs=48),
    eps=pyabc.QuantileEpsilon(initial_epsilon=5, alpha=0.35),
    acceptor=pyabc.UniformAcceptor(use_complete_history=True)
)

# setting observation and database
abc.new(db_path, observation)

# Actually run and record output
history = abc.run(minimum_epsilon=0.1,
                  max_nr_populations=5,
                  min_acceptance_rate=0.1)

# Posterior parameters
df, w = history.get_distribution(m=0, t=history.max_t)
df['weight'] = w
df.to_csv('posterior_particles9.csv', index=False)

#All accepted particles:
df_all = history.get_all_populations()
df_all.to_csv('full_population_data9.csv', index=False)
print('all done!')
# Acceptances and distances:
#acceptance_rates = history.get_all_populations()['acceptance_rate']
#acceptance_rates.to_csv('acceptance_rates5.csv', index=False)


