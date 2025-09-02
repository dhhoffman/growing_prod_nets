#####################################
#
# Plots for model scaling analysis
# Sept 2 2025
#
#####################################

# 0. Import packages ===========================================================

library(tidyverse)
library(here)

# 1. Define functions ==========================================================
fit_fn <- function(dat){
  '''
  Function to nonlinear power-law regressions to a dataset and extract estimates
  Parameters:
    - dat: dataframe
    
  Returns:
    - : dataframe with regression coefficients and p-values
  '''
  tryCatch(
    nls(value ~ a*(N**b),
        data = dat,
        start = list(a=1,b=0.5),
        trace = FALSE,
        control=nls.control(maxiter=500,
                            minFactor=(0.0001))) %>% 
      broom::tidy() %>% 
      select(term,estimate, p.value) %>%
      pivot_wider(names_from = term,
                  values_from = c(estimate, p.value),
                  names_glue = "{term}_{.value}") %>% 
      rename(a  = 'a_estimate',
             b  = 'b_estimate',
             ap = 'a_p.value',
             bp = 'b_p.value'),
    error = function(e) tibble(a  = Inf,
                               b  = Inf,
                               ap = Inf,
                               bp = Inf))
  
}

# 2. Load data =================================================================
full_dat <- read_csv(paste0(here(),"/Simulation data/Scaling experiment/scaling_experiment4.csv"))

# 3. Save small scaling figure =================================================

mini_dat <- full_dat %>% 
  filter(ps==0.7, pb==0.3, pn_s==0.3, pn_b==0.3, rho==0.3) %>% 
  pivot_longer(cols=c('in_alpha', 'out_alpha', 'weight_alpha', 'reciprocity')) %>% 
  mutate(Trial = factor(rep),
         name = factor(name)) %>% 
  group_nest(name, Trial) %>% 
  mutate(mod = map(data, .f = ~fit_fn(.x))) %>% 
  unnest(cols=c(data, mod)) %>% 
  mutate(est = a*(N**b)) %>% 
  rename(Value = value)

mini_dat$var <- mini_dat$name

levels(mini_dat$name) <- c(
  'in_alpha' = expression("In-degree exponent " ~ (alpha^{plain("in")})),
  'out_alpha' = expression("Out-degree exponent " ~ (alpha^{plain("out")})),
  'reciprocity' = expression("Reciprocity" ~ (r)),
  'weight_alpha' = expression("Weight exponent " ~ (alpha^{plain("w")}))
)

est_params <- mini_dat %>% 
  group_by(name, Trial) %>% 
  summarise(a = mean(a),
            b = mean(b))

ts <- seq(3000, 15000, by=1000)

ests <- expand_grid(name = unique(est_params$name),
                    Trial = unique(est_params$Trial),
                    N = ts) %>% 
  left_join(est_params) %>% 
  mutate(Value = a*(N**b))


fig_for_incl <- ggplot(,aes(x=N, y=Value, group=Trial, color=Trial)) +
  geom_point(data = mini_dat) +
  geom_line(data=ests) +
  #geom_line(data=mini_dat, aes(y=est))+
  facet_wrap(~name, scales='free_y', labeller=label_parsed) +
  theme_bw() +
  theme(axis.text = element_text(size=12),
        legend.text = element_text(size=12),
        text = element_text(size=12),
        strip.text = element_text(size=14))

ggsave(paste0(here(),"/Figures/mini_scaling.png", fig_for_incl)

# 4. Save full scaling figures =================================================

dfig <- full_dat %>% 
  unite(params, ps:rho) %>% 
  pivot_longer(cols=c('in_alpha':last_col())) %>% 
  mutate(Trial = factor(rep),
         name = factor(name)) %>% 
  group_nest(params, name, Trial) %>% 
  mutate(mod = map(data, .f = ~fit_fn(.x))) %>% 
  unnest(cols=c(data, mod)) %>% 
  mutate(est = a*(N**b)) %>% 
  rename(Value = value)

dfigs <- dfig %>% 
  #unite(params, ps:rho) %>% 
  group_by(name) %>% 
  group_split() %>% 
  map(.x=.,
      .f=~ggplot(data=.x) +
        geom_point(aes(x=N, y=Value, color=Trial)) +
        geom_line(aes(x=N, y=est, color=Trial, group=Trial)) +
        #geom_line(aes(x=N, y=est_all), color='black') +
        facet_wrap(~params, scale='free_y', ncol=4)) 


levels(dfig$name)

in_fig <- dfigs[[1]] + ggtitle(expression(paste("In-degree exponent ", (alpha^"in"))))
out_fig <- dfigs[[12]] + ggtitle(expression(paste("Out-degree exponent ", (alpha^"out"))))
w_fig <- dfigs[[16]] + ggtitle(expression(paste("Weight exponent ", (alpha^"w"))))
r_fig <- dfigs[[14]] + ggtitle(expression(paste("Reciprocity ", (r))))
max_out_fig <- dfigs[[8]] + ggtitle(expression(paste("Maximum out-degree")))
in_out_fig <- dfigs[[6]] + ggtitle(expression(paste("TLS ",log, " ", k^'in', "~", log, " ", k^'out')))

fig_list <- list(in_fig, out_fig, w_fig, r_fig, max_out_fig, in_out_fig)
fig_titles <- list("in_deg_scaling.png", "out_deg_scaling.png", "w_scaling.png",
                   "r_scaling.png", "max_out_scaling.png", "in_out_scaling.png")

map2(fig_list,
     fig_titles,
     .f = ~ggsave(paste0(here(),"/Figures/",.y), .x, width=8, height=10))