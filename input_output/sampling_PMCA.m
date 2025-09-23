% Choosing Qin, cin, Tload, pH as MVs  ← (4D now)
% Get inputs  (MV_in columns: [Qin, cin, Tload, pH])
MV_in = get_inputs();
number_points = size(MV_in, 1);

% ------------------------------ Resin Properties ------------------------------ %

% POROS MabCapture A
resin = 'PMCA';
Kd      = 5.0e-4;  % [mol m-3] equilibrium desorption constant
qmax    = 2.13;    % [mol m-3] maximum binding capacity of affinity resin
epsc    = 0.22;    % [-] void fraction of column
epsp    = 0.86;    % [-] void fraction of resin particle
Kfit    = 0.13;    % [-] fitting parameter taking resin particle pore diameter, antidboy molecule diameter and pore tortuosity into account
dp      = 45e-6;   % [m] diameter of resin particle
pH_ref  = 7.2;
n_pH    = 16.6;

% ---- Build X_in in EXACT gPROMS GET order (12 items) ----
% GET order:
% [1 Qin, 2 cin, 3 Tload, 4 Kd, 5 qmax, 6 epsc, 7 epsp, 8 Kfit, 9 dp, 10 pH, 11 pH_ref, 12 n_pH]
X_in = zeros(number_points, 12);

% If your MV_in Tload is in MINUTES, convert to seconds here:
% MV_in(:,3) = 60 * MV_in(:,3);

X_in(:, 1)  = MV_in(:, 1);      % Qin
X_in(:, 2)  = MV_in(:, 2);      % cin
X_in(:, 3)  = MV_in(:, 3);      % Tload (ensure seconds)
X_in(:, 4)  = Kd;               % Kd
X_in(:, 5)  = qmax;             % qmax
X_in(:, 6)  = epsc;             % epsc
X_in(:, 7)  = epsp;             % epsp
X_in(:, 8)  = Kfit;             % Kfit
X_in(:, 9)  = dp;               % dp
X_in(:,10)  = MV_in(:, 4);      % pH
X_in(:,11)  = pH_ref;           % pH_ref
X_in(:,12)  = n_pH;             % n_pH

% ---- Run OG-style loop exactly like before ----
outputs = {};
tic; % time the execution
for i = 1:number_points
    fprintf('Running simulation %d of %d...\n', i, number_points);
    x_in = X_in(i, :);
    % Alternative - store input and output separately
    [x_in_rec, x_out] = MG2018(x_in);
    outputs{i} = struct('inputs', x_in, 'results', x_out);
end
finish_t = toc;
prefix = 'data';
save(strcat([prefix, '_', resin, '_', int2str(number_points)]), 'outputs', 'finish_t')
