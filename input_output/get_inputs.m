function inputs = get_inputs()
    % Read sampling configuration for 4D inputs (Qin, cin, Tload, pH)
    sampling_configs = csvread('sampling_configs.csv');
    
    no_inputs = sampling_configs(1, 1);
    % Upper and lower bounds of Qin, cin, Tload, pH (now 4 variables)
    min = sampling_configs(2, :);
    max = sampling_configs(3, :);
    
    % Generate 4D Sobol inputs 
    inputs = get_sobol_inputs(no_inputs, 4, min, max);
end