function [x_in, x_T] = MG2018(x_in)
% Grom et al (2018) wrapper via gOMATLAB.

% Outputs: x_in (the inputs we actually sent) and x_T (10×t_steps):
%   rows: [t, c(0), c(1), Fteor, mAbcoll, mAbmax, resin_util, Productivity, Yield, ErrorFlag]

    % --- Unpack incoming vector (matches X_in) ---
    Qin    = x_in(1);
    cin    = x_in(2);
    Tload  = x_in(3);
    pH     = x_in(4);
    Kd     = x_in(5);
    qmax   = x_in(6);
    epsc   = x_in(7);
    epsp   = x_in(8);
    Kfit   = x_in(9);
    dp     = x_in(10);
    pH_ref = x_in(11);
    n_pH   = x_in(12);

    % --- gPROMS I/O sizes (SEND stays 9 KPIs) ---
    max_retries = 100;
    error_size  = 100;
    retry       = 0;
    n_out       = 9;
    n_t         = round(Tload/60);

    % --- Forward to gPROMS in the SAME order you'll GET there (12 items) ---
    x_in_to_gproms = [Qin, cin, Tload, Kd, qmax, epsc, epsp, Kfit, dp, pH, pH_ref, n_pH];

    % return exactly what we sent (for dataset concatenation)
    x_in = x_in_to_gproms;

    while error_size ~= 0
        if retry >= max_retries
            break
        end

        x_T = zeros([n_out + 1, n_t + 1]);           % 10 rows (9 KPIs + status)
        x_T(:, 1) = [0 0 0 0 0 0 0 0 100 1];          % init column (status row=10)

        gOMATLAB('start', 'C:\Users\sk3221\Desktop\Dissertation\GPR_Sahma\input_output\GPR_4D_EA.gENCRYPT', '123456', 'gOMATLAB_pH')
        x_T(:, 2) = gOMATLAB('evaluate', x_in_to_gproms, n_out);
        for i = 3:n_t+1
            x_T(:, i) = gOMATLAB('evaluate', [], n_out);
        end
        gOMATLAB('stop')

        % tidy t=0 column for nicer plots
        x_T(2, 1) = x_T(2, 2); % c(0)
        x_T(6, 1) = x_T(6, 2); % mAbmax
        x_T(8, 1) = x_T(8, 2); % Productivity

        % status row is row 10
        error_size = size(x_T(x_T(10, :) ~= 1), 2);
        retry = retry + 1;
    end
end
