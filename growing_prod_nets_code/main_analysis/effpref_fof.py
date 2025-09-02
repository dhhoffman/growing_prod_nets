import numpy as np
#print("np imported")
from  matplotlib import pyplot as plt
#print("plt imported")
import networkx as nx
import powerlaw as pw
#print("powerlaw imported")
import time
#print("time imported")
#import random
#print("random imported")
import os
#print("os imported")
from scipy.odr import odr
#print("odr imported")
from collections import Counter
from pandas import DataFrame
from scipy.optimize import curve_fit
from scipy.stats import linregress

#print("All imported!")

class Effpref:

    def __init__(self, num_nodes, ps, pb, tmax, stats, file_tail="", mode="yule", rho=0., start_num = 1, mean_degree = 40, a_in=1.,
                 a_out=1., pn_s=1., pn_b=1., choices=[], suppliers=[], customers=[], star_step=0, seed=0, network_mode=1):
        self.N         = num_nodes
        self.ps        = ps
        self.pb        = pb
        self.tmax      = tmax
        self.tail      = file_tail
        self.mode      = mode
        self.choices   = choices
        self.suppliers = suppliers
        self.customers = customers
        self.star_step = star_step # Make sure this is the index to start on - if prior had 200000 staps, this should be 200000
        self.seed      = seed
        self.firms     = np.arange(self.N)
        self.in_degrees   = np.ones(self.N, dtype=int)
        self.out_degrees  = np.ones(self.N, dtype=int)
        self.in_strength  = np.zeros(self.N, dtype=int)
        self.out_strength = np.zeros(self.N, dtype=int)
        self.acct_error   = np.zeros(self.N, dtype=int) # out-strength - in-strength
        self.removed      = np.zeros(self.N, dtype=int)
        self.times_chosen = np.zeros(self.N, dtype=int)
        self.start_num    = start_num
        self.mean_degree  = mean_degree
        self.a_in         = a_in
        self.a_out        = a_out
        self.pn_s         = pn_s
        self.pn_b         = pn_b
        self.memory       = 10000
        self.steady       = False
        self.should_sell  = True
        self.should_buy   = True
        self.total_links  = 0
        self.reciprocal_links = 0
        self.network_mode = network_mode
        #self.edges = []
        #self.choices = []
        np.random.seed(self.seed)
        if len(self.choices) == 0:
            if self.mode == "unif" or self.mode == "pref":
                self.choices    = np.empty(shape=self.start_num + self.tmax, dtype=int)
                self.not_chosen = np.ones(shape=self.N, dtype=float)
                self.rho        = rho
            elif self.mode == "path":
                self.choices   = np.concatenate((self.firms, np.empty(shape=self.tmax, dtype=int)))
                self.choices_c = np.concatenate((self.firms, np.empty(shape=self.tmax, dtype=int)))
                self.not_chosen = np.ones(shape=self.N, dtype=int)
                self.rho        = rho
            elif self.mode == "mult":
                self.choices   = np.concatenate((self.firms, np.empty(shape=4*self.tmax, dtype=int)))
                self.not_chosen = np.zeros(shape=self.N, dtype=int)
            elif self.mode == "yule":
                self.choices    = np.empty(shape=self.start_num + self.tmax, dtype=int)
                self.not_chosen = np.ones(shape=self.N, dtype=float)
                self.rho        = rho
            elif self.mode == "memory":
                self.choices    = np.empty(shape=self.start_num + self.tmax, dtype=int)
                self.not_chosen = np.ones(shape=self.N, dtype=float)
                self.rho        = rho
            else:
                print("Unexpected mode")
        # if len(self.suppliers) == 0:
        #     self.suppliers = np.empty(shape=2*self.tmax, dtype=int)
        # if len(self.customers) == 0:
        #     self.customers = np.empty(shape=2*self.tmax, dtype=int)
        self.new_links_at_t = np.zeros(shape=self.tmax, dtype=int)
        
        self.j = self.star_step * 2
        self.k = self.N + self.star_step * 4
        self.start_time = time.time()
        self.times      = []
        self.stat_dict = []
        self.stats = stats
        self.G = None
        

    def proceed(self):

        self.t = 0
        self.customer_dicts = {i: {} for i in range(self.N)} # supplier -> customers # list versions
        self.supplier_dicts = {i: {} for i in range(self.N)} # customer -> suppliers # list versions

        for t in range(self.tmax):

            # Choose s0 and c0
            s0, c0 = self.choose_s0_c0(t)
            
            self.should_sell, self.should_buy = self.which_to_transact(s0, c0, 1., 1.)

            if self.should_sell or self.should_buy:
                self.cur_custs, self.cust_records = list(self.customer_dicts[s0].keys()), np.array([attr['weight'] for attr in self.customer_dicts[s0].values()])
                self.cur_supps, self.supp_records = list(self.supplier_dicts[c0].keys()), np.array([attr['weight'] for attr in self.supplier_dicts[c0].values()])

            # Customer
            if self.should_sell:

                # Choose customer
                customer, new_cust = self.choose_customer(s0, n_tries=200)

                # Record sale
                self.record_sale(s0, customer, new_cust, t)


            # Supplier
            if self.should_buy:
                
                # Choose supplier
                supplier, new_supp = self.choose_supplier(c0, n_tries=200)

                # Record purchase
                self.record_purchase(c0, supplier, new_supp, t)

            # Record choice
            self.record_choices(s0, c0, t)
            self.t += 1
    
            # Report time elapsed
            if t>0 and (t+1) % 10000 == 0:
                self.nowtime = time.time()
                 #self.stat_dict.append(self.calc_summary_stats())
                self.checkpoint(t)

            if t+1 in [int((self.N - self.start_num)/(2*self.rho)), int((self.N - self.start_num)/(self.rho)), 
                     self.tmax/4, self.tmax/2, 3*self.tmax/4, self.tmax]:
                edge_weights = np.array([attr['weight'] for node in self.customer_dicts for attr in self.customer_dicts[node].values()])
                edge_weight_name = f"Simulation data/{self.tail}/weights_{t}.npy"
                np.save(edge_weight_name, edge_weights)
                print(f"Saved weights, t={t}")

        
        # Calculate summary stats
        self.nowtime  = time.time()
        self.stat_dict.append(self.calc_summary_stats(t))

        # Export outputs
        self.export()
        self.print_summary_stats(-1)

    

    def choose_s0_c0(self, t):
        '''
        Chooses a firm (or two firms) to grow at each timestep, according to model type.

        Arguments:
            t (int) - timestep

        Returns:
            s0 (int) - numeric index of selling firm
            c0 (int) - numeric index of purchasing firm
        '''


        if self.mode == "unif": # uniform growth

            if t == 0:
                self.in_degrees  = np.zeros(self.N)
                self.out_degrees = np.zeros(self.N)

                self.introducing = 0
                s0 = 0
                self.not_chosen[np.arange(self.start_num)]   = 0
                self.in_degrees[np.arange(self.start_num)]   = self.a_in
                self.out_degrees[np.arange(self.start_num)]  = self.a_out
                self.times_chosen[np.arange(self.start_num)] = 1
                self.choices[np.arange(self.start_num)] = np.arange(self.start_num)
                self.introducing += self.start_num

            elif self.introducing < self.N and np.random.rand() < self.rho:
                s0 = self.introducing
                self.not_chosen[s0] = 0
                self.in_degrees[s0]  += self.a_in
                self.out_degrees[s0] += self.a_out
                self.times_chosen[s0] = 1
                self.introducing += 1

            else:
                s0 = np.random.choice(self.introducing)
            c0 = s0

        elif self.mode == "pref":
            s0 = np.random.choice(self.choices[:self.N+t]) # traditional preferential growth
            c0 = s0
        elif self.mode == "path": # path growth, gradually introducing new firms
            #if t == 0:
                #   s0 = np.random.choice(self.choices[:self.N]) # random initialize
                #  c0 = s0
            #else:
                
            if t == 0:
                self.in_degrees  = np.zeros(self.N)
                self.out_degrees = np.zeros(self.N)

                self.introducing = 0
                s0 = 0
                c0 = s0
                self.not_chosen[np.arange(self.start_num)]  = 0
                self.in_degrees[np.arange(self.start_num)]  = self.a_in
                self.out_degrees[np.arange(self.start_num)] = self.a_out
                self.choices[np.arange(self.start_num)] = np.arange(self.start_num)
                self.introducing += self.start_num

            elif self.introducing < self.N and np.random.rand() < self.rho:
                s0 = self.introducing
                c0 = s0
                self.not_chosen[s0] = 0
                self.in_degrees[s0]  += self.a_in
                self.out_degrees[s0] += self.a_out
                self.introducing += 1
            else:
                #s0 = np.random.choice(self.choices[:self.start_num + t])
                s0 = self.customers[self.j-2] # path growth
                c0 = self.suppliers[self.j-1]
            #c0 = s0

        elif self.mode == "mult":
            s0 = np.random.choice(self.choices[:self.k]) # inclusive preferential growth
            c0 = s0

        elif self.mode == "yule": # preferentially choosing firms, gradually adding more at rate rho

            if t == 0:
                self.in_degrees  = np.zeros(self.N)
                self.out_degrees = np.zeros(self.N)

                self.introducing = 0
                s0 = 0
                self.not_chosen[np.arange(self.start_num)]   = 0
                self.in_degrees[np.arange(self.start_num)]   = self.a_in
                self.out_degrees[np.arange(self.start_num)]  = self.a_out
                self.times_chosen[np.arange(self.start_num)] = 1
                self.choices[np.arange(self.start_num)] = np.arange(self.start_num)
                self.introducing += self.start_num

            elif self.introducing < self.N and np.random.rand() < self.rho:
                s0 = self.introducing
                self.not_chosen[s0] = 0
                self.in_degrees[s0]  += self.a_in
                self.out_degrees[s0] += self.a_out
                self.times_chosen[s0] = 1
                self.introducing += 1


            else:
                s0 = np.random.choice(self.choices[:self.start_num + t])
            c0 = s0

        elif self.mode == "memory": # preferentially choosing firms, forgetting every so often

            if t == 0:
                self.in_degrees  = np.zeros(self.N)
                self.out_degrees = np.zeros(self.N)

                self.introducing = 0
                s0 = 0
                self.not_chosen[np.arange(self.start_num)]   = 0
                self.in_degrees[np.arange(self.start_num)]   = self.a_in
                self.out_degrees[np.arange(self.start_num)]  = self.a_out
                self.times_chosen[np.arange(self.start_num)] = 1
                self.choices[np.arange(self.start_num)] = np.arange(self.start_num)
                self.introducing += self.start_num

            elif self.introducing < self.N and np.random.rand() < self.rho:
                s0 = self.introducing
                self.not_chosen[s0] = 0
                self.in_degrees[s0]  += self.a_in
                self.out_degrees[s0] += self.a_out
                self.times_chosen[s0] = 1
                self.introducing += 1


            else:
                memory_start = np.maximum(0, self.start_num + t - self.memory)
                s0 = np.random.choice(self.choices[memory_start:self.start_num + t])
            c0 = s0
        else:
            pass

        return int(s0), int(c0)

    def choose_customer(self, s0, n_tries=10):
        '''
        Chooses a customer for s0 to sell to.

        Arguments:
            s0 (int)        - numeric index of selling firm

        Returns: 
            customer (int)  - numeric index of chosen customer
            new_cust (bool) - whether this customer is new for s0
        '''

        # If we're in the steady state, always do a friendly sale
        if self.steady:
            customer, new_cust = self.friendly_sale(s0, n_tries)

        # If s0 has no customers, preferentially choose from everyone
        elif not self.cur_custs:
            if np.random.rand() < self.pn_s:
                if self.network_mode == 1:
                    customer, new_cust = self.network_sale(s0, n_tries)
                elif self.network_mode == 2:
                    customer, new_cust = self.network_sale2(s0, n_tries)
                else:
                    print("Unexpected network mode")
            else:
                customer, new_cust = self.uniform_sale(s0, self.cur_custs+[s0], n_tries)

        # If s0 has all customers, randomly choose from existing customers
        elif len(self.cur_custs) == self.introducing - 1:
            customer, new_cust = self.friendly_sale(s0, n_tries)
            
        # With probability ps, preferentially choose from new potential customers
        elif np.random.rand() < self.ps:
            if np.random.rand() < self.pn_s:
                if self.network_mode == 1:
                    customer, new_cust = self.network_sale(s0, n_tries)
                elif self.network_mode == 2:
                    customer, new_cust = self.network_sale2(s0, n_tries)
                else:
                    print("Unexpected network mode")
            else:
                customer, new_cust = self.uniform_sale(s0, self.cur_custs+[s0], n_tries)

        # Otherwise, randomly choose from existing customers
        else:
            customer, new_cust = self.friendly_sale(s0, n_tries)

        #if customer == s0:
            #print('ahhh')
        return int(customer), new_cust
    


    def record_sale(self, s0, customer, new_cust, t):
        '''
        Records sale in appropriate dictionaries:
            - Adds customer to unique customers of s0
            - Adds s0 to unique suppliers of customer
            - Updates out-degrees and out-strengths of s0
            - Updates in-degrees and in-strengths of customer
            - Record number of new links at time t

        Arguments:
            s0 (int)        - numeric index of selling firm
            customer (int)  - numeric index of chosen customer
            new_cust (bool) - whether this customer is new for s0
            t (int)         - current timestep

        Returns:
            None
        '''

        # Update dictionaries
        if new_cust == True:     
            
            self.customer_dicts[s0][customer] = {'weight': 0}
            self.supplier_dicts[customer][s0] = {'weight': 0}

            self.out_degrees[s0] += 1
            self.in_degrees[customer] += 1
            self.new_links_at_t[t] += 1
            self.total_links += 1

            # Add two reciprocal links if this completes a reciprocal pair
            if customer in self.supplier_dicts[s0]:
                self.reciprocal_links += 2

        # Update edge weights and strengths
        self.customer_dicts[s0][customer]['weight'] += 1
        self.supplier_dicts[customer][s0]['weight'] += 1
        
        # Update strengths
        self.out_strength[s0] += 1
        self.in_strength[customer] += 1

        # Update accounting imbalance
        self.acct_error[s0] += 1
        self.acct_error[customer] -= 1
        #if self.acct_error[customer] < -10:
        #    print('cust: ', customer, t, self.acct_error[customer])

        # Record s0 and customer
        #self.suppliers[self.j] = s0
        #self.customers[self.j] = customer
        self.j += 1


    def choose_supplier(self, c0, n_tries=10):
        '''
        Chooses a supplier for c0 to purchase from.
        Arguments:
            c0 (int)        - numeric index of purchasing firm

        Returns: 
            supplier (int)  - numeric index of chosen supplier
            new_supp (bool) - whether this supplier is new for s0
        '''

        # If we're in the steady state, just friendly purchases
        if self.steady:
            supplier, new_supp = self.friendly_purchase(c0, n_tries)
        
        # If c0 has no suppliers, preferentially choose from everyone
        elif not self.cur_supps:
            if np.random.rand() < self.pn_b:
                if self.network_mode == 1:
                    supplier, new_supp = self.network_purchase(c0, n_tries)
                elif self.network_mode == 2:
                    supplier, new_supp = self.network_purchase2(c0, n_tries)
                else:
                    print("Unexpected network mode")
                # if supplier == c0:
                #     print('yike1')
            else:
                supplier, new_supp = self.uniform_purchase(c0, self.cur_supps+[c0], n_tries)
                # if supplier == c0:
                #     print('yike2')

        # If c0 has all suppliers, randomly choose from existing suppliers
        elif len(self.cur_supps) == self.introducing - 1:
            supplier, new_supp = self.friendly_purchase(c0, n_tries)
            # if supplier == c0:
            #         print('yike3')

        # With probability pb, preferentially choose from all non suppliers
        elif np.random.rand() < self.pb:
            if np.random.rand() < self.pn_b:
                if self.network_mode == 1:
                    supplier, new_supp = self.network_purchase(c0, n_tries)
                elif self.network_mode == 2:
                    supplier, new_supp = self.network_purchase2(c0, n_tries)
                else:
                    print("Unexpected network mode")
                # if supplier == c0:
                #     print('yike4')
            else:
                supplier, new_supp = self.uniform_purchase(c0, self.cur_supps+[c0], n_tries)
                # if supplier == c0:
                #     print('yike5')

        # Otherwise, randomly choose from existing suppliers
        else:
            supplier, new_supp = self.friendly_purchase(c0, n_tries)


        return int(supplier), new_supp
    

    
    def record_purchase(self, c0, supplier, new_supp, t):
        '''
        Records purchase in appropriate dictionaries:
            - Adds supplier to unique suppliers of c0
            - Adds c0 to unique customers of supplier
            - Updates in-degrees and in-strengths of c0
            - Updates out-degrees and out-strengths of supplier
            - Record number of new links at time t

        Arguments:
            c0 (int)        - numeric index of purchasing firm
            supplier (int)  - numeric index of chosen supplier
            new_supp (bool) - whether this supplier is new for c0
            t (int)         - current timestep

        Returns:
            None
        '''
        # Update dictionaries
        if new_supp == True:
            #self.supplier_lists[c0].append(supplier)
            #self.customer_lists[supplier].append(c0)

            self.supplier_dicts[c0][supplier] = {'weight': 0} #0
            self.customer_dicts[supplier][c0] = {'weight': 0} #0

            self.in_degrees[c0] += 1
            self.out_degrees[supplier] += 1
            self.new_links_at_t[t] += 1
            self.total_links += 1

            # Add two reciprocal links if this completes a reciprocal pair
            if supplier in self.customer_dicts[c0]:
                self.reciprocal_links += 2

        # Update edge weights and strengths
        self.supplier_dicts[c0][supplier]['weight'] += 1
        self.customer_dicts[supplier][c0]['weight'] += 1

        # Update strengths
        self.in_strength[c0] += 1
        self.out_strength[supplier] += 1

        # Update accounting imbalance
        self.acct_error[c0] -= 1
        self.acct_error[supplier] += 1
        #if self.acct_error[supplier] > 10:
        #    print('supp: ', supplier, t, self.acct_error[supplier], len(self.cur_supps))

        # Record s0 and supplier
        #self.suppliers[self.j] = supplier
        #self.customers[self.j] = c0
        self.j += 1

    def record_choices(self, s0, c0, t):
        '''
        Records s0 and c0 in appropriate array.

        Arguments:
            s0 (int) - numeric index of focal supplier
            c0 (int) - numeric index of focal customer

        Returns:
            None
        '''
        # Record choices
        if self.mode == "unif" or self.mode == "pref": # Record s0
            self.choices[self.start_num + t] = s0
            self.times_chosen[s0] += 1

        elif self.mode == "path":
            self.choices[self.N + t] = s0
            self.choices_c[self.N + t] = c0
        elif self.mode == "mult": # Now, recording all who grew as more likely to be picked
            self.choices[self.k] = s0
            self.choices[self.k + 1] = s0
            self.choices[self.k + 2] = self.customer
            self.choices[self.k + 3] = self.supplier
            self.k += 4
        elif self.mode == "yule":
            self.choices[self.start_num + t] = s0
            self.times_chosen[s0] += 1
        elif self.mode == "memory":
            self.choices[self.start_num + t] = s0
            self.times_chosen[s0] += 1

        # Go into steady state mode if dense enough
        if (self.ps + self.pb) * (1.*t) / self.N >= self.mean_degree:
            if not self.steady:
                #self.ps = 0
                #self.pb = 0
                #print(f"Going steady! ps: {self.ps}, pb: {self.pb}")
                self.steady = False # True
            


    def friendly_sale(self, s0, n_tries):
        '''
        Makes a sale to an existing customer with probability proportional to edge weight.

        Arguments:
            s0 (int)        - Numeric index of selling firm
            n_tries (int)   - Number of potential customers to pull up

        Returns:
            customer (int)  - numeric index of customer
            new_cust (bool) - whether there is a sale to a new customer
        '''

        # Preferentially select from current customers
        num_potential_custs = len(self.cust_records)
        count_weights = self.cust_records
        index_array = np.arange(num_potential_custs)
        
        have_cust = False
        while not have_cust and num_potential_custs > 0:

            # Weight by strength of connections
            weights = count_weights / count_weights.sum()

            # Number of customers to sample
            num_in_queue = np.minimum(num_potential_custs, n_tries)

            # Select a group of options
            sampled_indices = np.random.choice(index_array, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(self.acct_error[np.array(self.cur_custs)[sampled_indices]])

            # Acceptances
            accts = np.random.binomial(1, probs)

            # Take first acceptance if there is one.
            index_of_cust = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_cust != None:
                have_cust = True
            
            # Otherwise, zero out weights for sampled firms
            else:
                count_weights[sampled_indices] = 0
                num_potential_custs -= num_in_queue
        
        # If nobody accepted, do a uniform sale instead
        if not have_cust:
            customer, new_cust = self.uniform_sale(s0, self.cur_custs + [s0], n_tries=n_tries)

        # If someone accepted, take them
        else:
            customer = int(self.cur_custs[sampled_indices[index_of_cust]])
            new_cust = False

        return customer, new_cust
    
    def friendly_purchase(self, c0, n_tries):
        '''
        Makes a purchase from a new supplier with probability proportional to edge weight.

        Arguments:
            c0 (int)        - Numeric index of purchasing firm
            n_tries (int)   - Number of potential suppliers to pull up

        Returns:
            supplier (int)  - numeric index of supplier
            new_supp (bool) - whether the supplier is new
        '''

        # Preferentially select from current suppliers
        num_potential_supps = len(self.supp_records)
        count_weights = self.supp_records
        index_array = np.arange(num_potential_supps)
        
        have_supp = False
        while not have_supp and num_potential_supps > 0:

            # Weight by strength of connections
            weights = count_weights / count_weights.sum()

            # Number of suppliers to sample
            num_in_queue = np.minimum(num_potential_supps, n_tries)

            # Select a group of options
            sampled_indices = np.random.choice(index_array, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(-1*self.acct_error[np.array(self.cur_supps)[sampled_indices]])
            
            # Acceptances
            accts = np.random.binomial(1, probs)

            # Take first acceptance if there is one.
            index_of_supp = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_supp != None:
                have_supp = True
            
            # Otherwise, zero out weights for sampled firms
            else:
                count_weights[sampled_indices] = 0
                num_potential_supps -= num_in_queue
        
        # If nobody accepted, do uniform purchase
        if not have_supp:
            supplier, new_supp = self.uniform_purchase(c0, self.cur_supps + [c0], n_tries=n_tries)

        # If they did, take them
        else:
            supplier = int(self.cur_supps[sampled_indices[index_of_supp]])
            new_supp = False

        return supplier, new_supp

    
    
    def uniform_sale(self, s0, subset_to_remove, n_tries):
        '''
        Makes a sale to a new customer with uniform probability.

        Arguments:
            s0 (int)                    - Numeric index of selling firm
            subset_to_remove (int list) - Customers to remove - likely just current customers of s0 and s0 itself
            n_tries (int)               - Number of potential customers to pull up

        Returns:
            customer (int)  - numeric index of customer
            new_cust (bool) - whether a new connection was forged
        '''

        # Remove customers and self from possible new customers
        #subset_to_remove = custs_to_remove + [s0]
        uniform_weights = np.ones(self.introducing, dtype=int)
        uniform_weights[subset_to_remove] = 0
        num_potential_custs = self.introducing - len(subset_to_remove)

        have_cust = False
        while not have_cust and num_potential_custs > 0:

            # Set in-degrees of customers and self to 0
            weights = uniform_weights / num_potential_custs
            # if np.abs(weights.sum() - 1) > 0.0001:
            #     print(weights.sum(), len(self.cur_custs), len(subset_to_remove), self.introducing, num_potential_custs, np.sum(weights>0))
            #     print(subset_to_remove)

            # Uniformly select from remaining firms
            num_in_queue = np.minimum(num_potential_custs, n_tries)

            # Select a group of options
            sampled_customers = np.random.choice(self.introducing, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(self.acct_error[sampled_customers])
            
            # Acceptances from potential
            accts = np.random.binomial(1, probs)

            # Index of first acceptance, if any. If not, returns None
            index_of_cust = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_cust != None:
                have_cust = True

            else:
                uniform_weights[sampled_customers] = 0
                num_potential_custs -= num_in_queue
        

        if not have_cust:
            customer, new_cust = self.friendly_sale(s0, n_tries)

        else:
            customer = int(sampled_customers[index_of_cust])
            new_cust = True

        return customer, new_cust
    

    def uniform_purchase(self, c0, subset_to_remove, n_tries):
        '''
        Makes a purchase from a new supplier with uniform probability.

        Arguments:
            s0 (int)                    - Numeric index of selling firm
            subset_to_remove (int list) - Firms to remove - likely just current suppliers of c0 and c0 itself
            n_tries (int)               - Number of potential customers to pull up

        Returns:
            supplier (int)  - numeric index of supplier
            new_supp (bool) - whether a new connection was forged
        '''

        # Remove customers and self from possible new customers
        #subset_to_remove = custs_to_remove + [s0]
        uniform_weights = np.ones(self.introducing, dtype=int)
        uniform_weights[subset_to_remove] = 0
        num_potential_supps = self.introducing - len(subset_to_remove)

        have_supp = False
        while not have_supp and num_potential_supps > 0:

            # Set in-degrees of customers and self to 0
            weights = uniform_weights / num_potential_supps

            # Uniformly select from remaining firms
            num_in_queue = np.minimum(num_potential_supps, n_tries)

            # Select a group of options
            sampled_suppliers = np.random.choice(self.introducing, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(-1*self.acct_error[sampled_suppliers])

            # Acceptances from potential
            accts = np.random.binomial(1, probs)

            # Index of first acceptance, if any. If not, returns None
            index_of_supp = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_supp != None:
                have_supp = True

            else:
                uniform_weights[sampled_suppliers] = 0
                num_potential_supps -= num_in_queue
        

        if not have_supp:
            supplier, new_supp = self.friendly_purchase(c0, n_tries)

        else:
            supplier = int(sampled_suppliers[index_of_supp])
            new_supp = True

        return supplier, new_supp

    
    def network_sale(self, s0, n_tries):
        '''
        Makes a sale to a new customer of an existing supplier with uniform probability.

        Arguments:
            s0 (int)        - Numeric index of selling firm
            n_tries (int)   - Number of potential customers to pull up

        Returns:
            customer (int)  - numeric index of customer
            new_cust (bool) - whether the sale was to a new customer


        '''
        # Union of sets of customers of suppliers
        custs_of_supps = set().union(*(self.customer_dicts[supp].keys() for supp in self.cur_supps[::-1]))

        # Subtract existing customers and convert to array
        potential_cust_set  = custs_of_supps - self.customer_dicts[s0].keys() - {s0}
        #potential_customers = np.array(list(potential_cust_set))
        #remaining_customers = potential_customers.copy()
        remaining_customers = np.array(list(potential_cust_set))

        have_cust = False
        while not have_cust and len(remaining_customers)>0:

            # Samples a set number of firms
            num_in_queue = np.minimum(len(remaining_customers), n_tries)
            sampled_customers = np.random.choice(remaining_customers, size=num_in_queue, replace=False)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(self.acct_error[sampled_customers])

            # Acceptances of firms in queue
            accts = np.random.binomial(1, probs)

            # Index of first acceptance, if any. If not, returns None
            index_of_cust = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_cust != None:
                have_cust = True

            else:
                remaining_customers = np.setdiff1d(remaining_customers, sampled_customers, assume_unique=True)

        if len(remaining_customers) == 0:
            no_no_list = list(potential_cust_set | self.customer_dicts[s0].keys() | {s0})
            customer, new_cust = self.uniform_sale(s0, no_no_list, n_tries)

        else:
            customer = int(sampled_customers[index_of_cust])
            new_cust = True

        return customer, new_cust
    

    def network_purchase(self, c0, n_tries):
        '''
        Makes a purchase from a new supplier of an existing customer with uniform probability.

        Arguments:
            c0 (int)        - Numeric index of purchasing firm
            n_tries (int)   - Number of potential suppliers to pull up

        Returns:
            supplier (int)  - numeric index of supplier
            new_supp (bool) - whether the sale was to a new supplier

        '''
        # Union of sets of customers of suppliers
        supps_of_custs = set().union(*(self.supplier_dicts[cust].keys() for cust in self.cur_custs[::-1]))

        # Subtract existing customers and convert to array
        potential_supp_set  = supps_of_custs - self.supplier_dicts[c0].keys() - {c0}
        #potential_suppliers = np.array(list(potential_supp_set))
        #remaining_suppliers = potential_suppliers.copy()
        remaining_suppliers = np.array(list(potential_supp_set))

        have_supp = False
        while not have_supp and len(remaining_suppliers)>0:

            # Samples a set number of firms
            num_in_queue = np.minimum(len(remaining_suppliers), n_tries)
            sampled_suppliers = np.random.choice(remaining_suppliers, size=num_in_queue, replace=False)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(-1*self.acct_error[sampled_suppliers])

            # Acceptances of firms in queue
            accts = np.random.binomial(1, probs)

            # Index of first acceptance, if any. If not, returns None
            index_of_supp = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_supp != None:
                have_supp = True

            else:
                remaining_suppliers = np.setdiff1d(remaining_suppliers, sampled_suppliers, assume_unique=True)

        if not have_supp:
            no_no_list = list(potential_supp_set | self.supplier_dicts[c0].keys() | {c0})
            supplier, new_supp = self.uniform_purchase(c0, no_no_list, n_tries)

        else:
            supplier = int(sampled_suppliers[index_of_supp])
            new_supp = True

        return supplier, new_supp

    def network_sale2(self, s0, n_tries):
        '''
        Makes a sale to a new customer of an existing supplier with uniform probability.

        Arguments:
            s0 (int)        - Numeric index of selling firm
            n_tries (int)   - Number of potential customers to pull up

        Returns:
            customer (int)  - numeric index of customer
            new_cust (bool) - whether the sale was to a new customer


        '''
        # Union of sets of customers of suppliers
        #custs_of_supps = set().union(*(self.customer_dicts[supp].keys() for supp in self.cur_supps[::-1]))

        # Subtract existing customers and convert to array
        #potential_cust_set  = custs_of_supps - self.customer_dicts[s0].keys() - {s0}
        excluded = set(self.customer_dicts[s0].keys()).union({s0})
        potential_cust_list = Counter(
            cust 
            for supp in self.cur_supps
            for cust in self.customer_dicts[supp].keys()
            if cust not in excluded
        )
        #potential_customers = np.array(list(potential_cust_set))
        #remaining_customers = potential_customers.copy()
        #remaining_customers = np.array(list(potential_cust_set))
        remaining_customers = np.array(list(potential_cust_list.keys()))
        count_weights       = np.array(list(potential_cust_list.values()))

        num_potential_custs = len(remaining_customers)
        #count_weights = self.cust_records
        index_array = np.arange(num_potential_custs)
        
        have_cust = False
        while not have_cust and num_potential_custs > 0:

            # Weight by strength of connections
            weights = count_weights / count_weights.sum()

            # Number of customers to sample
            num_in_queue = np.minimum(num_potential_custs, n_tries)

            # Select a group of options
            sampled_indices = np.random.choice(index_array, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(self.acct_error[remaining_customers[sampled_indices]])

            # Acceptances
            accts = np.random.binomial(1, probs)

            # Take first acceptance if there is one.
            index_of_cust = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_cust != None:
                have_cust = True
            
            # Otherwise, zero out weights for sampled firms
            else:
                count_weights[sampled_indices] = 0
                num_potential_custs -= num_in_queue
        
        # If nobody accepted, do a uniform sale instead
        if not have_cust:
            customer, new_cust = self.uniform_sale(s0, self.cur_custs + [s0], n_tries=n_tries)

        # If someone accepted, take them
        else:
            customer = int(remaining_customers[index_of_cust])
            new_cust = True

        return customer, new_cust
    

    def network_purchase2(self, c0, n_tries):
        '''
        Makes a purchase from a new supplier who shares a customer with c0.

        Arguments:
            c0 (int)        - Numeric index of purchasing firm
            n_tries (int)   - Number of potential suppliers to pull up

        Returns:
            supplier (int)  - numeric index of supplier
            new_supp (bool) - whether the supplier is new
        '''

        excluded = set(self.supplier_dicts[c0].keys()).union({c0})
        potential_supp_list = Counter(
            supp 
            for cust in self.cur_custs
            for supp in self.supplier_dicts[cust].keys()
            if supp not in excluded
        )

        remaining_suppliers = np.array(list(potential_supp_list.keys()))
        count_weights       = np.array(list(potential_supp_list.values()))

        num_potential_supps = len(remaining_suppliers)

        # Preferentially select from current suppliers
        index_array = np.arange(num_potential_supps)
        
        have_supp = False
        while not have_supp and num_potential_supps > 0:

            # Weight by strength of connections
            weights = count_weights / count_weights.sum()

            # Number of suppliers to sample
            num_in_queue = np.minimum(num_potential_supps, n_tries)

            # Select a group of options
            sampled_indices = np.random.choice(index_array, size=num_in_queue, replace=False, p=weights)

            # Logistic transformation of trade imbalance to probabilities
            probs = self.calc_prob(-1*self.acct_error[remaining_suppliers[sampled_indices]])
            
            # Acceptances
            accts = np.random.binomial(1, probs)

            # Take first acceptance if there is one.
            index_of_supp = np.argmax(accts) if accts.any() else None

            # Exits loop if there is an acceptance
            if index_of_supp != None:
                have_supp = True
            
            # Otherwise, zero out weights for sampled firms
            else:
                count_weights[sampled_indices] = 0
                num_potential_supps -= num_in_queue
        
        # If nobody accepted, do uniform purchase
        if not have_supp:
            supplier, new_supp = self.uniform_purchase(c0, self.cur_supps + [c0], n_tries=n_tries)

        # If they did, take them
        else:
            supplier = int(remaining_suppliers[index_of_supp])
            new_supp = True

        return supplier, new_supp

    def which_to_transact(self, s0, c0, prob_sell, prob_buy):
        '''
        Whether initiating firms should sell or buy in this timestep.

        Arguments:
            s0 (int)           - numeric index of selling firm
            c0 (int)           - numeric index of purchasing firm
            prob_sell (float)  - probability of selling
            prob_buy  (float)  - probability of buying

        Returns:
            should_sell (bool) - whether s0 should sell
            should_buy  (bool) - whether c0 should buy
        '''
        should_sell = np.where(np.random.rand()<prob_sell, True, False)
        should_buy  = np.where(np.random.rand()<prob_buy, True, False)
        
        return should_sell, should_buy 

    def calc_prob(self, x, temp=1, bias=1):
        return 1 - 1/(1 + np.exp(temp * (x + bias)))

    def checkpoint(self, t):
        self.nowtime = time.time()
        self.times.append(self.nowtime - self.start_time)
        print(f"{t+1} timestaps elapsed. Time elapsed: {self.nowtime - self.start_time:.2f}")

    def export(self):

        self.nowtime = time.time()
        self.times.append(self.nowtime - self.start_time)

        supp_file_name    = f"Simulation data/{self.tail}/suppliers_{self.seed}.npy"
        cust_file_name    = f"Simulation data/{self.tail}/customers_{self.seed}.npy"
        choi_file_name    = f"Simulation data/{self.tail}/choices_{self.seed}.npy"
        cust_dict_name    = f"Simulation data/{self.tail}/customer_dict_{self.seed}.npy"
        supp_dict_name    = f"Simulation data/{self.tail}/supplier_dict_{self.seed}.npy"
        times_chosen_name = f"Simulation data/{self.tail}/times_chosen_{self.seed}.npy"
        time_file_name    = f"Simulation data/{self.tail}/times_{self.seed}.npy"
        edge_file_name    = f"Simulation data/{self.tail}/edges_added_{self.seed}.npy"
        in_deg_file_name  = f"Simulation data/{self.tail}/in_degrees_{self.seed}.npy"
        out_deg_file_name = f"Simulation data/{self.tail}/out_degrees_{self.seed}.npy"
        in_str_file_name  = f"Simulation data/{self.tail}/in_strength_{self.seed}.npy"
        out_str_file_name = f"Simulation data/{self.tail}/out_strength_{self.seed}.npy"
        ccdf_file_name    = f"Simulation data/{self.tail}/ccdf_figure_{self.seed}.png"
        str_plot_name     = f"Simulation data/{self.tail}/strength_figure_{self.seed}.png"
        time_plot_name    = f'Simulation data/{self.tail}/time_figure_{self.seed}.png'
        weight_plot_name  = f'Simulation data/{self.tail}/weight_figure_{self.seed}.png'
        in_out_plot_name  = f'Simulation data/{self.tail}/correlation_figure_{self.seed}.png'
        chosen_plot_name  = f'Simulation data/{self.tail}/times_chosen_figure_{self.seed}.png'

        #np.save(supp_file_name, np.array(self.suppliers))
        #np.save(cust_file_name, np.array(self.customers))
        #np.save(choi_file_name, np.array(self.choices))
        np.save(cust_dict_name, self.customer_dicts)
        np.save(supp_dict_name, self.supplier_dicts)
        np.save(times_chosen_name, self.times_chosen)
        np.save(time_file_name, np.array(self.times))
        np.save(edge_file_name, np.array(self.new_links_at_t))
        np.save(in_deg_file_name, self.in_degrees - self.a_in)
        np.save(out_deg_file_name, self.out_degrees - self.a_out)
        np.save(in_str_file_name, self.in_strength)
        np.save(out_str_file_name, self.out_strength)

        # fig1 = self.ccdf_plot()
        # fig2 = self.strength_plots()
        # fig3 = self.time_plots()
        # fig4 = self.weight_plots()
        # fig5 = self.in_out_plots()
        # fig6 = self.times_chosen_plot()

        # fig1.savefig(ccdf_file_name)
        # fig2.savefig(str_plot_name)
        # fig3.savefig(time_plot_name)
        # fig4.savefig(weight_plot_name)
        # fig5.savefig(in_out_plot_name)
        # fig6.savefig(chosen_plot_name)

        self.nowtime = time.time()
        # print(f"\nSuppliers saved to {supp_file_name} \
        #       \nCustomers saved to {cust_file_name} \
        #       \nChoices saved to {choi_file_name} \
        #       \nTimes saved to {time_file_name} \
        #       \nEdge counts saved to {edge_file_name} \
        #       \nIn-degrees saved to {in_deg_file_name} \
        #       \nOut-degrees saved to {out_deg_file_name} \
        #       \nIn-strength saved to {in_str_file_name} \
        #       \nOut-strength saved to {out_str_file_name} \
        #       \nTotal time elapsed: {self.nowtime - self.start_time:.2f}")
        
    
    def calc_summary_stats(self, t):

        stat_dict = {'N': self.N,
                     'T': self.tmax,
                     'n': self.introducing,
                     't': t,
                     'seed': self.seed,
                     'ps': self.ps,
                     'pb': self.pb,
                     'pn_s': self.pn_s,
                     'pn_b': self.pn_b,
                     'a_in': self.a_in,
                     'a_out': self.a_out}
        
        #stat_dict = {}
        
        for stat in self.stats:
            stat_dict[stat] = self.calc_stat(stat)

        return stat_dict

    def calc_stat(self, stat):
        # ABC Training stats
        if stat == 'in_alpha':
            return pw.Fit(self.in_degrees[:self.introducing]-self.a_in, discrete=True, verbose=False).alpha - 1
            # return pw.Fit(self.in_degrees[:self.introducing]-self.a_in, 
            #     discrete=True, 
            #     xmin=np.quantile(self.in_degrees[:self.introducing]-self.a_in,0.999),
            #     estimate_discrete=True,
            #     verbose=False).alpha - 1
        elif stat == 'out_alpha':
            return pw.Fit(self.out_degrees[:self.introducing]-self.a_out, discrete=True, verbose=False).alpha - 1
            # return pw.Fit(self.out_degrees[:self.introducing]-self.a_out, 
            # discrete=True, 
            # xmin=np.quantile(self.out_degrees[:self.introducing]-self.a_out,0.999),
            # estimate_discrete=True,
            # verbose=False).alpha - 1
        elif stat == 'weight_alpha':
            edge_weights = np.array([attr['weight'] for node in self.customer_dicts for attr in self.customer_dicts[node].values()])
            return pw.Fit(edge_weights, discrete=True, verbose=False).alpha - 1
            # return pw.Fit(edge_weights, 
            # discrete=True, 
            # xmin=np.quantile(edge_weights,0.999),
            # estimate_discrete=True,
            # verbose=False).alpha - 1
        elif stat == 'reciprocity':
            return self.reciprocal_links / self.total_links

        # Other main stats
        elif stat == 'max_in_deg':
            return np.max(self.in_degrees[:self.introducing]) - self.a_in
        elif stat == 'min_in_deg':
            return np.min(self.in_degrees[:self.introducing]) - self.a_in
        elif stat == 'max_out_deg':
            return np.max(self.out_degrees[:self.introducing]) - self.a_out
        elif stat == 'min_out_deg':
            return np.min(self.out_degrees[:self.introducing]) - self.a_out
        elif stat == 'mean_deg':
            return np.mean(self.out_degrees[:self.introducing]-self.a_out)
        elif stat == 'in_strength_alpha':
            return pw.Fit(self.in_strength[:self.introducing], discrete=True, verbose=False).alpha - 1
        elif stat == 'out_strength_alpha':
            return pw.Fit(self.out_strength[:self.introducing], discrete=True, verbose=False).alpha - 1
        elif stat == 'in-out_TLS':
            return self.TLS(np.log(self.out_degrees[:self.introducing]- self.a_out), np.log(self.in_degrees[:self.introducing] - self.a_in))[0]
        elif stat == 'in-out_intercept':
            return self.TLS(np.log(self.out_degrees[:self.introducing]- self.a_out), np.log(self.in_degrees[:self.introducing] - self.a_in))[1]
        elif stat == 'in-out_strength_TLS':
            return self.TLS(np.log(self.out_strength[:self.introducing]), np.log(self.in_strength[:self.introducing]))[0]
        elif stat == 'in-out_strength_intercept':
            return self.TLS(np.log(self.out_strength[:self.introducing]), np.log(self.in_strength[:self.introducing]))[1]
        elif stat == 'times_chosen_alpha':
            return pw.Fit(self.times_chosen[:self.introducing], discrete=True, verbose=False).alpha - 1
        elif stat == 'time_elapsed':
            return self.nowtime - self.start_time
        
        # Mixed moments
        elif stat == 'deg_str_in_OLS':
            deg_str_in_fit  = linregress(
                np.log10(self.in_degrees[:self.introducing] - self.a_in), 
                np.log10(self.in_strength[:self.introducing])
                )
            return deg_str_in_fit[0]
        elif stat == 'deg_str_in_R2':
            deg_str_in_fit  = linregress(
                np.log10(self.in_degrees[:self.introducing] - self.a_in), 
                np.log10(self.in_strength[:self.introducing])
                )
            return deg_str_in_fit[2]
        elif stat == 'str_deg_in_OLS':
            str_deg_in_fit  = linregress(
                np.log10(self.in_strength[:self.introducing]),
                np.log10(self.in_degrees[:self.introducing] - self.a_in)
                )
            return str_deg_in_fit[0]
        elif stat == 'str_deg_in_R2':
            str_deg_in_fit  = linregress(
                np.log10(self.in_strength[:self.introducing]),
                np.log10(self.in_degrees[:self.introducing] - self.a_in)
                )
            return str_deg_in_fit[2]
        elif stat == 'deg_str_out_OLS':
            deg_str_out_fit  = linregress(
                np.log10(self.out_degrees[:self.introducing] - self.a_out), 
                np.log10(self.out_strength[:self.introducing])
                )
            return deg_str_out_fit[0]
        elif stat == 'deg_str_out_R2':
            deg_str_out_fit  = linregress(
                np.log10(self.out_degrees[:self.introducing] - self.a_out), 
                np.log10(self.out_strength[:self.introducing])
                )
            return deg_str_out_fit[2]
        elif stat == 'str_deg_out_OLS':
            str_deg_out_fit  = linregress(
                np.log10(self.out_strength[:self.introducing]), 
                np.log10(self.out_degrees[:self.introducing] - self.a_out)
                )
            return str_deg_out_fit[0]
        elif stat == 'str_deg_out_R2':
            str_deg_out_fit  = linregress(
                np.log10(self.out_strength[:self.introducing]), 
                np.log10(self.out_degrees[:self.introducing] - self.a_out)
                )
            return str_deg_out_fit[2]
            
        # Networkx stats
        elif stat == 'clustering':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            clustering = nx.average_clustering(self.G_un)
            return clustering
        elif stat == 'transitivity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            transitivity = nx.transitivity(self.G_un)
            return transitivity
        elif stat == 'assortativity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            assortativity = nx.degree_assortativity_coefficient(self.G_un)
            return assortativity
        elif stat == 'in_in_assortativity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            assortativity = nx.degree_assortativity_coefficient(self.G, 'in', 'in')
            return assortativity
        elif stat == 'in_out_assortativity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            assortativity = nx.degree_assortativity_coefficient(self.G, 'in', 'out')
            return assortativity
        elif stat == 'out_in_assortativity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            assortativity = nx.degree_assortativity_coefficient(self.G, 'out', 'in')
            return assortativity
        elif stat == 'out_out_assortativity':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            assortativity = nx.degree_assortativity_coefficient(self.G, 'out', 'out')
            return assortativity
        elif stat == 'average_path_length':
            if not self.G:
                self.G = nx.DiGraph(self.customer_dicts)
                self.G_un = self.G.to_undirected()
            num_trials = 30000
            path_lengths = []
            for _ in range(num_trials):
                uv = np.random.choice(self.introducing, size=2)
                path_length = nx.shortest_path_length(self.G_un, int(uv[0]), int(uv[1]))
                path_lengths.append(path_length)
            return np.mean(path_lengths)
        else:
            return
        
    def print_summary_stats(self, j):
        tex = f"In-degree alpha: {self.stat_dict[j]['in_alpha']:.2f} \
            \nOut-degree alpha: {self.stat_dict[j]['out_alpha']:.2f} \
            \nMax in-degree: {self.stat_dict[j]['max_in_deg']:.2f} \
            \nMax out-degree: {self.stat_dict[j]['max_out_deg']:.2f} \
            \nMin in-degree: {self.stat_dict[j]['min_in_deg']:.2f} \
            \nMin out-degree: {self.stat_dict[j]['min_out_deg']:.2f} \
            \nMean degree: {self.stat_dict[j]['mean_deg']:.2f} \
            \nWeights alpha: {self.stat_dict[j]['weight_alpha']:.2f} \
            \nIn-strength alpha: {self.stat_dict[j]['in_strength_alpha']:.2f} \
            \nOut-strength alpha: {self.stat_dict[j]['out_strength_alpha']:.2f} \
            \nIn-out degree TLS beta: {self.stat_dict[j]['in-out_TLS']:.2f} \
            \nIn-out strength TLS beta: {self.stat_dict[j]['in-out_strength_TLS']:.2f} \
            \nTimes chosen alpha: {self.stat_dict[j]['times_chosen_alpha']:.2f} \
            \nReciprocity: {100*self.stat_dict[j]['reciprocity']:.2f} \
            \nClustering: {100*self.stat_dict[j]['clustering']:.2f} \
            \nTransitivity: {100*self.stat_dict[j]['transitivity']:.2f} \
            \nAssortativity: {100*self.stat_dict[j]['assortativity']:.2f} \
            \nAverage path length: {self.stat_dict[j]['average_path_length']:.2f}" 
        
        print(tex)

    # def fit_and_extrapolate(self):
    #     self.result_dict = {}
    #     self.df = DataFrame(self.stat_dict)
    #     for i, stat in enumerate(self.stats):
    #         self.result_dict[stat] = self.extrapolate(self.df['t'], self.df[stat], TT=self.TT)

    #     return self.result_dict

    # def extrapolate(self, t_series, series, TT):
    #     res = curve_fit(self.power_func, t_series, series)
    #     return self.power_func(TT, res[0][0], res[0][1])

    def TLS(self, x, y, B0=[1., 0.]):
        res = odr(self.linear, B0, y, x)
        return res[0][0], res[0][1]
        
    def linear(self, B, x):
        return B[0]*x + B[1]

    def power_func(self, x, a, b):
        return a*np.power(x,b)

    def ccdf_plot(self):

        in_degs, in_ccdf = pw.ccdf(self.in_degrees-self.a_in)
        out_degs, out_ccdf = pw.ccdf(self.out_degrees-self.a_out)

        in_fit  = pw.Fit(self.in_degrees-self.a_in, discrete=True, verbose=False)
        out_fit = pw.Fit(self.out_degrees-self.a_out, discrete=True, verbose=False)

        # in_fit = pw.Fit(self.in_degrees[:self.introducing]-self.a_in, 
        #         discrete=True, 
        #         xmin=np.quantile(self.in_degrees[:self.introducing]-self.a_in,0.999),
        #         estimate_discrete=True,
        #         verbose=False)

        # out_fit = pw.Fit(self.out_degrees[:self.introducing]-self.a_out, 
        #         discrete=True, 
        #         xmin=np.quantile(self.out_degrees[:self.introducing]-self.a_out,0.999),
        #         estimate_discrete=True,
        #         verbose=False)

        tex = f"In-degree alpha: {in_fit.alpha-1:.2f}, \
        \nOut-degree alpha: {out_fit.alpha-1:.2f}, \
        \nIn-degree xmin: {in_fit.xmin:.2f}, \
        \nOut-degree xmin: {out_fit.xmin:.2f}, \
        \nMean degree: {np.mean(self.in_degrees-self.a_in):.2f}, \
        \nMax out degree: {np.max(self.out_degrees-self.a_out):.2f}, \
        \nMax in degree: {np.max(self.in_degrees-self.a_in):.2f}"

        fig1, ax1 = plt.subplots()
        ax1.grid(c='gray', alpha=0.6)
        ax1.scatter(out_degs, out_ccdf, label="Out-degrees")
        ax1.scatter(in_degs, in_ccdf, label="In-degrees")
        ax1.text(4, 5e-3, tex)
        ax1.legend()

        ax1.set_xscale('log')
        ax1.set_yscale('log')

        ax1.set_xlabel("Degree")
        ax1.set_ylabel(r"$P(k>x)$")
        ax1.set_title(f"Degree distributions {self.tail}")

        fig1.tight_layout()

        return fig1
    
    def strength_plots(self):

        #accounting_error = self.out_strength - self.in_strength
        #times_chosen = np.bincount(self.choices, minlength=self.N)

        fig2, ax2 = plt.subplots(1,2)

        ax2[0].hist(self.acct_error)
        ax2[0].set_title("Frequency of accounting errors")

        ax2[1].hist2d(self.times_chosen, np.abs(self.acct_error)+0.5, bins=40)
        #ax2[1].set_xscale('log')
        #ax2[1].set_yscale('log')

        ax2[1].set_xlabel(r"$c_{it}$")
        ax2[1].set_ylabel(r"$|s^{out} - s^{in}|$")
        ax2[1].set_title("Accounting discrepancy by firm size")

        fig2.tight_layout()

        return fig2
    
    def time_plots(self):

        fig3, ax3 = plt.subplots(1, 2)
        ax3[0].scatter((np.arange(len(self.times))+1)*10000, self.times)
        ax3[0].set_xlabel('Iterations')
        ax3[0].set_ylabel('Time elapsed (s)')

        ax3[1].scatter((np.arange(len(self.times))+1)*10000, self.times)
        ax3[1].set_xlabel('Iterations')
        ax3[1].set_ylabel('Time elapsed (s)')
        ax3[1].set_xscale('log')
        ax3[1].set_yscale('log')
        fig3.tight_layout()

        return fig3
    
    def weight_plots(self):

        fig4, ax4 = plt.subplots()

        edge_weights = np.array([attr['weight'] for node in self.customer_dicts for attr in self.customer_dicts[node].values()])
        weight_fit = pw.Fit(edge_weights, discrete=True, verbose=False)
        tex = f"Weights alpha: {weight_fit.alpha-1:.2f} \
            \nWeights xmin: {weight_fit.xmin:.2f} \
            \nMean weight: {np.mean(edge_weights):.2f} \
            \nMin weight: {np.min(edge_weights):.2f} \
            \nMax weight: {np.max(edge_weights):.2f}"
        #ax4.hist(np.log10(edge_weights))
        pw.plot_ccdf(edge_weights, ax=ax4)
        ax4.text(4, 1e-3, tex)
        #ax4.set_yscale('log')
        ax4.set_xlabel('Edge Weights')
        #ax4.set_ylabel('Counts')
        ax4.set_ylabel(r'P(w>x)')
        ax4.set_title('Distribution of edge weights')

        fig4.tight_layout()
        return fig4
    
    def in_out_plots(self):

        fig5, ax5 = plt.subplots(ncols=2)

        low_log_x, high_log_x = np.min(np.log(self.out_degrees-self.a_out)), np.max(np.log(self.out_degrees-self.a_out))
        x = np.linspace(low_log_x, high_log_x, 200)

        ax5[0].grid(c="gray", alpha=0.6)
        ax5[0].hist2d(np.log(self.out_degrees-self.a_out), np.log(self.in_degrees-self.a_in), bins=50)
        ax5[0].plot(x, self.stat_dict[-1]['in-out_TLS']*x + self.stat_dict[-1]['in-out_intercept'],
                    label=f"TLS={self.stat_dict[-1]['in-out_TLS']:.2f}", c='black')
        ax5[0].set_xlabel('Log out-degree')
        ax5[0].set_ylabel('Log in-degree')
        ax5[0].set_title('Degree correlation')
        ax5[0].legend()


        low_log_x, high_log_x = np.min(np.log(self.out_strength)), np.max(np.log(self.out_strength))
        x = np.linspace(low_log_x, high_log_x, 200)

        ax5[1].grid(c="gray", alpha=0.6)
        ax5[1].hist2d(np.log(self.out_strength), np.log(self.in_strength), bins=50)
        ax5[1].plot(x, self.stat_dict[-1]['in-out_strength_TLS']*x + self.stat_dict[-1]['in-out_strength_intercept'], 
                    label=f"TLS={self.stat_dict[-1]['in-out_strength_TLS']:.2f}", c='black')
        ax5[1].set_xlabel('Log out-strength')
        ax5[1].set_ylabel('Log in-strength')
        ax5[1].set_title('Strength correlation')
        ax5[1].legend()

        fig5.tight_layout()

        return fig5
    
    def times_chosen_plot(self):
        fig6, ax6 = plt.subplots()

        times_chosen_alpha = pw.Fit(self.times_chosen, discrete=True, verbose=False).alpha-1
        tex = f"Times chosen alpha: {times_chosen_alpha:.2f} \
            \nrho: {self.rho:.2f} \
            \nPredicted times chosen alpha: {1/(1-self.rho+0.001):.2f}"
        pw.plot_ccdf(self.times_chosen, ax=ax6)
        ax6.text(4, 1e-3, tex)
        ax6.set_xlabel('Times chosen')
        ax6.set_ylabel(r'P(c>x)')
        ax6.set_title('Distribution of times chosen')

        fig6.tight_layout()
        return fig6


        



