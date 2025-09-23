function inputs = get_sobol_inputs(no_points, dim, min, max)
% no_points = 10;
% dim = 4;
% min = [1, 2, 5, 6];
% max = [2, 10, 20, 8];
    p = sobolset(dim);
    inputs_unscaled = net(p, no_points);
    inputs = inputs_unscaled.*(max - min) + min;
end
