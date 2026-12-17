%% ========================================================================
%  Deliverable 2 (`rf-twin-6g` / `rftwin6g`):
%  52-Tap Widely-Linear Decomposed Vector Rotation (DVR-52, Zhu TMTT 2015)
%  288-DSP Real-Time Digital Predistorter (`DVR52_IQ_DPD_288DSP_DUT`)
%  Programmatic MATLAB R2025a Simulink Model + HDL Coder Verilog Generation
%  ========================================================================
%  Hardware Datapath Architecture (`DVR52_IQ_DPD_288DSP_DUT`):
%    - Precision      : Q2.13 signed 16-bit fixed-point (`fixdt(1,16,0)`, 1.0 = 8192)
%    - Pipeline Depth : 10 synchronous register stages (`PREG`-pipelined), II = 1
%                       (predistorts 1 complex baseband sample EVERY clock cycle!)
%    - Algorithmic Multipliers : 288 signed 16x16 multipliers (`80.0%` of XCZU3EG's 360 DSP48E2s):
%        *   2 DSPs : Exact isotropic squared envelope `(|I|^2 + |Q|^2) >> 13` (zero LUTs)
%        *   6 DSPs : 3 nonlinear conjugate DVR taps `max(env[n] - th_k, 0) * x*[n]`
%        *  60 DSPs : 30 multi-scale aligned DVR taps `max(env[n-m] - th_k, 0) * x[n-m]`
%        *  12 DSPs : 6 symmetric lead/lag cross DVR taps `max(env[n-me] - th_k, 0) * x[n-mx]`
%        * 208 DSPs : 52-tap parallel complex inner product (`52 x 4 = 208` DSPs) with
%                     balanced 3-stage registered radix-4 adder tree (`52 -> 13 -> 4 -> 1`)
%    - Verification   : Simulates all 4,096 complex Q2.13 samples (`8,192` int16 outputs)
%                       from Stage 1 (`APA_200MHz` 3.5 GHz GaN PA calibration) and asserts
%                       `0 / 8,192` bit mismatches (`CRC-32 = 0x9B480FAA`).
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
stage1Dir = fullfile(projRoot, '01_apa_sionna_mission', 'export');
workDir   = fullfile(projRoot, '02_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if ~exist(hdlDir, 'dir'),    mkdir(hdlDir);    end
cd(workDir);

fprintf('[Simulink-DVR52] Loading Stage 1 Q2.13 128-bit AXI-DMA stimulus & golden predistorted outputs...\n');
axisTx = int16(readmatrix(fullfile(stage1Dir, 'axis_dma_dvr52_tx_1037x8_s16.csv')));
goldRx = int16(readmatrix(fullfile(stage1Dir, 'golden_dvr52_rx_1024x8_s16.csv')));

N_SAMPLES = 4096;
assert(size(axisTx, 1) == 1037 && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == 1024 && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

% Unpack 52 complex DVR-52 weights from header beats 1..13 (4 complex taps/beat)
wr_vec = int16(zeros(1, 52));
wi_vec = int16(zeros(1, 52));
for b = 0:12
    bRow = axisTx(b + 1, :);
    for c = 0:3
        k = b*4 + c + 1;
        wr_vec(k) = bRow(2*c + 1);
        wi_vec(k) = bRow(2*c + 2);
    end
end

% Unpack 4,096 complex input samples from payload beats 14..1037 (4 complex samples/beat)
xr_in = int16(zeros(N_SAMPLES, 1));
xi_in = int16(zeros(N_SAMPLES, 1));
for b = 0:1023
    bRow = axisTx(13 + b + 1, :);
    for c = 0:3
        s = b*4 + c + 1;
        xr_in(s) = bRow(2*c + 1);
        xi_in(s) = bRow(2*c + 2);
    end
end

gold_re = int16(zeros(N_SAMPLES, 1));
gold_im = int16(zeros(N_SAMPLES, 1));
for b = 0:1023
    bRow = goldRx(b + 1, :);
    for c = 0:3
        s = b*4 + c + 1;
        gold_re(s) = bRow(2*c + 1);
        gold_im(s) = bRow(2*c + 2);
    end
end

nFlush = 32;
nTotal = N_SAMPLES + nFlush;
tVec   = (0:nTotal-1)';

valIn = false(nTotal, 1);
xri   = int16(zeros(nTotal, 1));
xii   = int16(zeros(nTotal, 1));
valIn(1:N_SAMPLES) = true;
xri(1:N_SAMPLES)   = xr_in;
xii(1:N_SAMPLES)   = xi_in;

wri = repmat(wr_vec, nTotal, 1);
wii = repmat(wi_vec, nTotal, 1);

ts_valid = timeseries(valIn, tVec);
ts_xr    = timeseries(fi(xri, 1, 16, 0), tVec);
ts_xi    = timeseries(fi(xii, 1, 16, 0), tVec);
ts_wr    = timeseries(fi(wri, 1, 16, 0), tVec);
ts_wi    = timeseries(fi(wii, 1, 16, 0), tVec);

%% 2. Programmatically Build Hierarchical 288-DSP Simulink Model (`dvr52_iq_dpd_288dsp.slx`)
mdl = 'dvr52_iq_dpd_288dsp';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_valid', 'ts_valid', 'valid_in';
    'stim_xr',    'ts_xr',    'x_in_re_s16';
    'stim_xi',    'ts_xi',    'x_in_im_s16';
    'stim_wr',    'ts_wr',    'w_dvr_re_s16';
    'stim_wi',    'ts_wi',    'w_dvr_im_s16';
};

dut = [mdl '/DVR52_IQ_DPD_288DSP_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [260, 40, 650, 420]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 40 + 65*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', 'Position', [40, yTop, 175, yTop+26]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], 'Position', [25, yTop, 60, yTop+18]);
end

% ---- Stage A (Cycles 0->5): 80-DSP Isotropic R^2 Envelope + 39-Hinge DVR-52 Basis Generator ----
build_dvr52_basis_80dsp_subsystem([dut '/DVR52_Basis_Gen_80DSP'], [150, 95, 385, 235]);
add_line(dut, 'x_in_re_s16/1', 'DVR52_Basis_Gen_80DSP/1', 'autorouting', 'on');
add_line(dut, 'x_in_im_s16/1', 'DVR52_Basis_Gen_80DSP/2', 'autorouting', 'on');

% ---- Stage B (Cycles 5->10): 208-DSP 52-Tap Complex FIR Inner-Product (Radix-4 Pipelined Tree) ----
build_fir52_mac_208dsp_subsystem([dut '/DVR52_FIR_MAC_208DSP'], [445, 95, 695, 355]);
add_line(dut, 'DVR52_Basis_Gen_80DSP/1', 'DVR52_FIR_MAC_208DSP/1', 'autorouting', 'on');
add_line(dut, 'DVR52_Basis_Gen_80DSP/2', 'DVR52_FIR_MAC_208DSP/2', 'autorouting', 'on');
add_line(dut, 'w_dvr_re_s16/1',          'DVR52_FIR_MAC_208DSP/3', 'autorouting', 'on');
add_line(dut, 'w_dvr_im_s16/1',          'DVR52_FIR_MAC_208DSP/4', 'autorouting', 'on');

% ---- Valid Pipeline Delay (Exact L_PIPE = 10 cycles!) ----
add_block('simulink/Discrete/Delay', [dut '/Dly_Valid_10'], ...
    'DelayLength', '10', 'InitialCondition', 'false', 'Position', [520, 35, 595, 63]);
add_line(dut, 'valid_in/1', 'Dly_Valid_10/1', 'autorouting', 'on');

add_block('simulink/Sinks/Out1', [dut '/valid_out'],      'Position', [755,  40, 790,  58]);
add_block('simulink/Sinks/Out1', [dut '/u_dpd_re_s16'],   'Position', [755, 165, 790, 183]);
add_block('simulink/Sinks/Out1', [dut '/u_dpd_im_s16'],   'Position', [755, 285, 790, 303]);
add_line(dut, 'Dly_Valid_10/1',          'valid_out/1',    'autorouting', 'on');
add_line(dut, 'DVR52_FIR_MAC_208DSP/1',  'u_dpd_re_s16/1', 'autorouting', 'on');
add_line(dut, 'DVR52_FIR_MAC_208DSP/2',  'u_dpd_im_s16/1', 'autorouting', 'on');

for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('DVR52_IQ_DPD_288DSP_DUT/%d', k), 'autorouting', 'on');
end

outSinks = {'out_valid', 'out_dpd_re', 'out_dpd_im'};
for k = 1:3
    add_block('simulink/Sinks/To Workspace', [mdl '/' outSinks{k}], ...
        'VariableName', outSinks{k}, 'SaveFormat', 'Array', ...
        'Position', [740, 100 + 115*(k-1), 855, 128 + 115*(k-1)]);
    add_line(mdl, sprintf('DVR52_IQ_DPD_288DSP_DUT/%d', k), [outSinks{k} '/1'], 'autorouting', 'on');
end

save_system(mdl, slxPath);
fprintf('[Simulink-DVR52] Saved model: %s\n', slxPath);

try
    print(['-s' mdl], '-dpng', '-r200', fullfile(exportDir, 'simulink_dvr52_top.png'));
    print(['-s' dut], '-dpng', '-r200', fullfile(exportDir, 'simulink_dvr52_dut.png'));
catch
end

fprintf('[Simulink-DVR52] Simulating 4,096 APA_200MHz 3.5 GHz GaN PA Q2.13 samples...\n');
simOut = sim(mdl);

vOut  = logical(simOut.get('out_valid'));
urOut = int16(simOut.get('out_dpd_re'));
uiOut = int16(simOut.get('out_dpd_im'));

validIdx = find(vOut);
assert(numel(validIdx) == N_SAMPLES, sprintf('Valid output count mismatch: got %d', numel(validIdx)));

sim_re = urOut(validIdx);
sim_im = uiOut(validIdx);
diff_re = abs(int32(sim_re) - int32(gold_re));
diff_im = abs(int32(sim_im) - int32(gold_im));
maxDiff = int32(max([diff_re(:); diff_im(:)]));
nMismatches = int32(sum(diff_re(:) > 0) + sum(diff_im(:) > 0));

% Compute IEEE 802.3 CRC-32 over interleaved little-endian int16 output words
interleaved = reshape([sim_re.'; sim_im.'], 1, []);
bytesLE = typecast(int16(interleaved), 'uint8');
crcHex = compute_crc32_hex(bytesLE);

fprintf('[Simulink-DVR52] Bit-Exact Check vs Python Q2.13: Mismatches = %d / %d (MaxDiff = %d, CRC-32 = %s)\n', ...
    nMismatches, N_SAMPLES * 2, maxDiff, crcHex);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink DVR-52 bit-exact verification FAILED!');
assert(strcmpi(crcHex, '0x9B480FAA'), sprintf('Unexpected CRC-32: %s', crcHex));

fprintf('[Simulink-DVR52] Generating synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)...\n');
makehdl(dut, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', ...
    'GenerateHDLTestBench', 'off');

rtlMain = fullfile(hdlDir, mdl, 'DVR52_IQ_DPD_288DSP_DUT.v');
assert(exist(rtlMain, 'file') == 2, 'Generated Verilog top module missing!');
vFiles = dir(fullfile(hdlDir, mdl, '*.v'));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'DVR52_IQ_DPD_288DSP_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(validIdx(1) - 1), ...
    'initiation_interval_clocks', int32(1), ...
    'dvr_complex_taps', int32(52), ...
    'algorithmic_16x16_multipliers', int32(288), ...
    'total_samples_verified', int32(N_SAMPLES), ...
    'total_int16_words_verified', int32(N_SAMPLES * 2), ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff), ...
    'simulink_output_crc32_hex', crcHex);

fid = fopen(fullfile(exportDir, 'simulink_dvr52_verification.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-DVR52] Stage 2 COMPLETE (0 mismatches, CRC %s, %d Verilog files generated)!\n', ...
    crcHex, numel(vFiles));


%% ========================================================================
%  LOCAL SUBSYSTEM BUILDERS
%  ========================================================================

function hexStr = compute_crc32_hex(u8vec)
    crc = uint32(hex2dec('FFFFFFFF'));
    poly = uint32(hex2dec('EDB88320'));
    for idx = 1:numel(u8vec)
        crc = bitxor(crc, uint32(u8vec(idx)));
        for b = 1:8
            if bitand(crc, uint32(1)) ~= 0
                crc = bitxor(bitshift(crc, -1), poly);
            else
                crc = bitshift(crc, -1);
            end
        end
    end
    crc = bitxor(crc, uint32(hex2dec('FFFFFFFF')));
    hexStr = sprintf('0x%08X', crc);
end

function add_neg_sat16(sys, tag, srcPort, x0, y0)
    % Combinational saturating negate: clip(-int32(x), -32768, 32767) -> int16
    cB = [tag '_s32'];
    gB = [tag '_neg'];
    sB = [tag '_sat'];
    oB = [tag '_s16'];
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' cB], ...
        'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
        'Position', [x0, y0, x0+32, y0+20]);
    add_line(sys, srcPort, [cB '/1'], 'autorouting', 'on');
    add_block('simulink/Math Operations/Gain', [sys '/' gB], ...
        'Gain', '-1', 'ParamDataTypeStr', 'fixdt(1,16,0)', 'OutDataTypeStr', 'fixdt(1,32,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [x0+42, y0, x0+68, y0+20]);
    add_line(sys, [cB '/1'], [gB '/1'], 'autorouting', 'on');
    add_block('simulink/Discontinuities/Saturation', [sys '/' sB], ...
        'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [x0+78, y0, x0+104, y0+20]);
    add_line(sys, [gB '/1'], [sB '/1'], 'autorouting', 'on');
    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' oB], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [x0+114, y0, x0+146, y0+20]);
    add_line(sys, [sB '/1'], [oB '/1'], 'autorouting', 'on');
end

function build_dvr52_basis_80dsp_subsystem(subPath, pos)
    % Generates [52]-element complex Q2.13 basis vectors Phi_re_52, Phi_im_52 at t+5
    %   t=0 -> t=2 : env_q213 = sat16((xr^2 + xi^2) >> 13)  [2 DSPs], plus xr_t2, xi_t2
    %   t=2 -> t=3 : delay chains 0..24 + 39 ReLU hinges max(env[n-me] - th_k, 0) -> reg @ t+3
    %   t=3 -> t=5 : vectorized 39x2 = 78-DSP hinge*signal Q2.13 multiply + linear delay align -> t+5
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    add_block('simulink/Sources/In1', [subPath '/xr'], 'Position', [20,  40, 50,  58]);
    add_block('simulink/Sources/In1', [subPath '/xi'], 'Position', [20, 100, 50, 118]);

    % ---- Cycle 0 -> 2: Isotropic Squared Envelope (2 DSPs) ----
    add_block('simulink/Math Operations/Product', [subPath '/xr2'], 'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [85, 30, 120, 58]);
    add_block('simulink/Math Operations/Product', [subPath '/xi2'], 'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', [85, 90, 120, 118]);
    add_line(subPath, 'xr/1', 'xr2/1', 'autorouting', 'on'); add_line(subPath, 'xr/1', 'xr2/2', 'autorouting', 'on');
    add_line(subPath, 'xi/1', 'xi2/1', 'autorouting', 'on'); add_line(subPath, 'xi/1', 'xi2/2', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/xr2_p'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [135, 32, 160, 56]);
    add_block('simulink/Discrete/Delay', [subPath '/xi2_p'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [135, 92, 160, 116]);
    add_line(subPath, 'xr2/1', 'xr2_p/1', 'autorouting', 'on');
    add_line(subPath, 'xi2/1', 'xi2_p/1', 'autorouting', 'on');

    add_block('simulink/Math Operations/Sum', [subPath '/env_sum'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,34,0)', 'OutDataTypeStr', 'fixdt(1,34,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [180, 52, 210, 88]);
    add_line(subPath, 'xr2_p/1', 'env_sum/1', 'autorouting', 'on');
    add_line(subPath, 'xi2_p/1', 'env_sum/2', 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/env_shr'], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [225, 56, 260, 84]);
    add_line(subPath, 'env_sum/1', 'env_shr/1', 'autorouting', 'on');
    add_block('simulink/Discontinuities/Saturation', [subPath '/env_sat'], 'UpperLimit', '32767', 'LowerLimit', '0', 'Position', [270, 56, 300, 84]);
    add_line(subPath, 'env_shr/1', 'env_sat/1', 'autorouting', 'on');
    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/env_s16'], 'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', 'Position', [310, 56, 348, 84]);
    add_line(subPath, 'env_sat/1', 'env_s16/1', 'autorouting', 'on');
    add_block('simulink/Discrete/Delay', [subPath '/env_t2'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [358, 56, 382, 84]);
    add_line(subPath, 'env_s16/1', 'env_t2/1', 'autorouting', 'on');

    % Align xr, xi to t+2
    add_block('simulink/Discrete/Delay', [subPath '/xr_t2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [358, 140, 382, 164]);
    add_block('simulink/Discrete/Delay', [subPath '/xi_t2'], 'DelayLength', '2', 'InitialCondition', '0', 'Position', [358, 180, 382, 204]);
    add_line(subPath, 'xr/1', 'xr_t2/1', 'autorouting', 'on');
    add_line(subPath, 'xi/1', 'xi_t2/1', 'autorouting', 'on');

    % Create needed sample delays on xr_t2, xi_t2 (0,1,2,3,4,6,7,9,12,15,16,20,24) and env_t2 (0,1,3,4,7,15)
    sigLags = [0, 1, 2, 3, 4, 6, 7, 9, 12, 15, 16, 20, 24];
    envLags = [0, 1, 3, 4, 7, 15];
    for idx = 1:numel(sigLags)
        m = sigLags(idx);
        if m > 0
            add_block('simulink/Discrete/Delay', sprintf('%s/xr_d%d', subPath, m), 'DelayLength', num2str(m), 'InitialCondition', '0', 'Position', [430, 30 + 22*idx, 462, 46 + 22*idx]);
            add_block('simulink/Discrete/Delay', sprintf('%s/xi_d%d', subPath, m), 'DelayLength', num2str(m), 'InitialCondition', '0', 'Position', [475, 30 + 22*idx, 507, 46 + 22*idx]);
            add_line(subPath, 'xr_t2/1', sprintf('xr_d%d/1', m), 'autorouting', 'on');
            add_line(subPath, 'xi_t2/1', sprintf('xi_d%d/1', m), 'autorouting', 'on');
        end
    end
    for idx = 1:numel(envLags)
        m = envLags(idx);
        if m > 0
            add_block('simulink/Discrete/Delay', sprintf('%s/env_d%d', subPath, m), 'DelayLength', num2str(m), 'InitialCondition', '0', 'Position', [520, 30 + 22*idx, 552, 46 + 22*idx]);
            add_line(subPath, 'env_t2/1', sprintf('env_d%d/1', m), 'autorouting', 'on');
        end
    end

    % Negated imaginary branches for conjugate taps (-xi[n], -xi[n-1]) at t+2
    add_neg_sat16(subPath, 'neg_xi0', 'xi_t2/1', 430, 360);
    add_neg_sat16(subPath, 'neg_xi1', 'xi_d1/1', 430, 395);

    % ---- Taps 1..13 (Linear FIR 11 taps + Linear Conjugate 2 taps) -> Delay 3 cycles (t+2 -> t+5) ----
    linLags = [0, 1, 2, 3, 4, 6, 9, 12, 16, 20, 24];
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_LinRe13'], 'Inputs', '13', 'Position', [650,  30, 660, 290]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_LinIm13'], 'Inputs', '13', 'Position', [650, 320, 660, 580]);
    for k = 1:numel(linLags)
        m = linLags(k);
        srcR = 'xr_t2/1'; srcI = 'xi_t2/1';
        if m > 0
            srcR = sprintf('xr_d%d/1', m);
            srcI = sprintf('xi_d%d/1', m);
        end
        add_line(subPath, srcR, sprintf('Mux_LinRe13/%d', k), 'autorouting', 'on');
        add_line(subPath, srcI, sprintf('Mux_LinIm13/%d', k), 'autorouting', 'on');
    end
    % Tap 12: x*[n]
    add_line(subPath, 'xr_t2/1',         'Mux_LinRe13/12', 'autorouting', 'on');
    add_line(subPath, 'neg_xi0_s16/1',   'Mux_LinIm13/12', 'autorouting', 'on');
    % Tap 13: x*[n-1]
    add_line(subPath, 'xr_d1/1',         'Mux_LinRe13/13', 'autorouting', 'on');
    add_line(subPath, 'neg_xi1_s16/1',   'Mux_LinIm13/13', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/LinRe13_t5'], 'DelayLength', '3', 'InitialCondition', '0', 'Position', [700, 145, 740, 175]);
    add_block('simulink/Discrete/Delay', [subPath '/LinIm13_t5'], 'DelayLength', '3', 'InitialCondition', '0', 'Position', [700, 435, 740, 465]);
    add_line(subPath, 'Mux_LinRe13/1', 'LinRe13_t5/1', 'autorouting', 'on');
    add_line(subPath, 'Mux_LinIm13/1', 'LinIm13_t5/1', 'autorouting', 'on');

    % ---- Taps 14..52 (39 Piecewise DVR Hinges, Vectorized 39-wide Pipeline t+2 -> t+5, 78 DSPs) ----
    r2Thresh = [256, 768, 1536, 2560, 3840, 5376];
    % Build ordered specs of 39 nonlinear taps: {envSrc, sigReSrc, sigImSrc, threshVal}
    nlSpecs = cell(39, 4);
    idxNL = 0;

    % 1) 3 Nonlinear conjugate DVR taps: k_idx in (0, 2, 4) -> 1-based (1, 3, 5)
    conjIdx = [1, 3, 5];
    for c = 1:3
        idxNL = idxNL + 1;
        nlSpecs(idxNL, :) = {'env_t2/1', 'xr_t2/1', 'neg_xi0_s16/1', r2Thresh(conjIdx(c))};
    end

    % 2) 30 Multi-scale aligned DVR taps: m in (0, 1, 3, 7, 15), k = 1..6
    alignedLags = [0, 1, 3, 7, 15];
    for a = 1:numel(alignedLags)
        m = alignedLags(a);
        eS = 'env_t2/1'; rS = 'xr_t2/1'; iS = 'xi_t2/1';
        if m > 0
            eS = sprintf('env_d%d/1', m);
            rS = sprintf('xr_d%d/1', m);
            iS = sprintf('xi_d%d/1', m);
        end
        for k = 1:6
            idxNL = idxNL + 1;
            nlSpecs(idxNL, :) = {eS, rS, iS, r2Thresh(k)};
        end
    end

    % 3) 6 Symmetric cross-lagged DVR taps: (mx, me, k_zero_based)
    crossSpecs = [
        0, 1, 0;
        0, 1, 2;
        1, 0, 0;
        1, 0, 2;
        1, 4, 1;
        4, 1, 1;
    ];
    for c = 1:size(crossSpecs, 1)
        mx = crossSpecs(c, 1);
        me = crossSpecs(c, 2);
        k1 = crossSpecs(c, 3) + 1;
        eS = 'env_t2/1'; if me > 0, eS = sprintf('env_d%d/1', me); end
        rS = 'xr_t2/1';  if mx > 0, rS = sprintf('xr_d%d/1', mx);  end
        iS = 'xi_t2/1';  if mx > 0, iS = sprintf('xi_d%d/1', mx);  end
        idxNL = idxNL + 1;
        nlSpecs(idxNL, :) = {eS, rS, iS, r2Thresh(k1)};
    end
    assert(idxNL == 39, 'Expected 39 nonlinear DVR taps');

    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_Env39'],   'Inputs', '39', 'Position', [650,  620, 660, 1180]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_SigRe39'], 'Inputs', '39', 'Position', [650, 1210, 660, 1770]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_SigIm39'], 'Inputs', '39', 'Position', [650, 1800, 660, 2360]);

    thVec = zeros(1, 39);
    for h = 1:39
        add_line(subPath, nlSpecs{h, 1}, sprintf('Mux_Env39/%d', h),   'autorouting', 'on');
        add_line(subPath, nlSpecs{h, 2}, sprintf('Mux_SigRe39/%d', h), 'autorouting', 'on');
        add_line(subPath, nlSpecs{h, 3}, sprintf('Mux_SigIm39/%d', h), 'autorouting', 'on');
        thVec(h) = nlSpecs{h, 4};
    end

    % Cycle t+2 -> t+3: Vectorized 39-element Hinge ReLU max(int32(env) - thVec, 0) -> reg @ t+3
    add_block('simulink/Sources/Constant', [subPath '/Const_Th39'], ...
        'Value', mat2str(int16(thVec)), 'OutDataTypeStr', 'fixdt(1,16,0)', ...
        'Position', [700, 930, 760, 958]);
    add_block('simulink/Math Operations/Sum', [subPath '/Hinge_Sub39'], ...
        'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,20,0)', 'OutDataTypeStr', 'fixdt(1,20,0)', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [790, 885, 825, 935]);
    add_line(subPath, 'Mux_Env39/1',   'Hinge_Sub39/1', 'autorouting', 'on');
    add_line(subPath, 'Const_Th39/1',  'Hinge_Sub39/2', 'autorouting', 'on');

    add_block('simulink/Discontinuities/Saturation', [subPath '/Hinge_ReLU39'], ...
        'UpperLimit', '32767', 'LowerLimit', '0', 'Position', [845, 895, 875, 925]);
    add_line(subPath, 'Hinge_Sub39/1', 'Hinge_ReLU39/1', 'autorouting', 'on');

    add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/Hinge_s16'], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [895, 895, 935, 925]);
    add_line(subPath, 'Hinge_ReLU39/1', 'Hinge_s16/1', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/Hinge_t3'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [955, 895, 985, 925]);
    add_line(subPath, 'Hinge_s16/1', 'Hinge_t3/1', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/SigRe39_t3'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [955, 1475, 985, 1505]);
    add_block('simulink/Discrete/Delay', [subPath '/SigIm39_t3'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [955, 2065, 985, 2095]);
    add_line(subPath, 'Mux_SigRe39/1', 'SigRe39_t3/1', 'autorouting', 'on');
    add_line(subPath, 'Mux_SigIm39/1', 'SigIm39_t3/1', 'autorouting', 'on');

    % Cycle t+3 -> t+5: Vectorized 78-DSP Q2.13 products (Hinge_t3 * SigRe39_t3, Hinge_t3 * SigIm39_t3)
    add_q13_mul_reg_local(subPath, 'NL39_Re', 'Hinge_t3/1', 'SigRe39_t3/1', 1030, 1200);
    add_q13_mul_reg_local(subPath, 'NL39_Im', 'Hinge_t3/1', 'SigIm39_t3/1', 1030, 1800);

    % Concatenate [Lin13_t5 ; NL39_OReg] -> 52-element complex basis at t+5
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_PhiRe52'], 'Inputs', '2', 'Position', [1330, 420, 1345, 520]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux_PhiIm52'], 'Inputs', '2', 'Position', [1330, 920, 1345, 1020]);
    add_line(subPath, 'LinRe13_t5/1',     'Mux_PhiRe52/1', 'autorouting', 'on');
    add_line(subPath, 'NL39_Re_OReg/1',   'Mux_PhiRe52/2', 'autorouting', 'on');
    add_line(subPath, 'LinIm13_t5/1',     'Mux_PhiIm52/1', 'autorouting', 'on');
    add_line(subPath, 'NL39_Im_OReg/1',   'Mux_PhiIm52/2', 'autorouting', 'on');

    add_block('simulink/Sinks/Out1', [subPath '/Phi_re_52'], 'Position', [1390, 460, 1425, 478]);
    add_block('simulink/Sinks/Out1', [subPath '/Phi_im_52'], 'Position', [1390, 960, 1425, 978]);
    add_line(subPath, 'Mux_PhiRe52/1', 'Phi_re_52/1', 'autorouting', 'on');
    add_line(subPath, 'Mux_PhiIm52/1', 'Phi_im_52/1', 'autorouting', 'on');
end

function add_q13_mul_reg_local(sys, tag, portA, portB, x0, y0)
    % 2-cycle registered Q2.13 product: sat16((A * B) >> 13)
    mB = [tag '_Mul'];
    pB = [tag '_PREG'];
    sB = [tag '_Shr13'];
    cB = [tag '_Clamp'];
    dB = [tag '_s16'];
    oB = [tag '_OReg'];

    add_block('simulink/Math Operations/Product', [sys '/' mB], ...
        'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', ...
        'SaturateOnIntegerOverflow', 'off', 'Position', [x0, y0, x0+35, y0+28]);
    add_line(sys, portA, [mB '/1'], 'autorouting', 'on');
    add_line(sys, portB, [mB '/2'], 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [sys '/' pB], 'DelayLength', '1', 'InitialCondition', '0', ...
        'Position', [x0+45, y0+2, x0+68, y0+26]);
    add_line(sys, [mB '/1'], [pB '/1'], 'autorouting', 'on');

    add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [sys '/' sB], ...
        'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', ...
        'Position', [x0+78, y0+2, x0+112, y0+26]);
    add_line(sys, [pB '/1'], [sB '/1'], 'autorouting', 'on');

    add_block('simulink/Discontinuities/Saturation', [sys '/' cB], ...
        'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [x0+122, y0+2, x0+150, y0+26]);
    add_line(sys, [sB '/1'], [cB '/1'], 'autorouting', 'on');

    add_block('simulink/Signal Attributes/Data Type Conversion', [sys '/' dB], ...
        'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', ...
        'Position', [x0+160, y0+2, x0+198, y0+26]);
    add_line(sys, [cB '/1'], [dB '/1'], 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [sys '/' oB], 'DelayLength', '1', 'InitialCondition', '0', ...
        'Position', [x0+208, y0+2, x0+232, y0+26]);
    add_line(sys, [dB '/1'], [oB '/1'], 'autorouting', 'on');
end

function build_fir52_mac_208dsp_subsystem(subPath, pos)
    % 208-DSP 52-Tap Complex Inner-Product + Balanced 3-Stage Radix-4 Reduction (Latency = 5 cycles: t+5 -> t+10)
    %   t+5 -> t+6 : 208-DSP parallel 16x16 products -> PREG
    %   t+6 -> t+7 : Complex tap Re/Im combine -> CRe_Reg, CIm_Reg (breaks PCOUT->PCIN cascades!)
    %   t+7 -> t+8 : Radix-4 Reduction Stage 1 (52 -> 13 groups of 4 taps) -> Reg13
    %   t+8 -> t+9 : Radix-4 Reduction Stage 2 (13 -> 4 groups: 1:4, 5:8, 9:12, 13) -> Reg4
    %   t+9 -> t+10: Final 4-input sum -> >> 13 -> sat16 -> OutReg
    add_block('simulink/Ports & Subsystems/Subsystem', subPath, 'Position', pos);
    Simulink.SubSystem.deleteContents(subPath);

    inNames = {'Pr_52', 'Pi_52', 'wr_52', 'wi_52'};
    for k = 1:4
        add_block('simulink/Sources/In1', [subPath '/' inNames{k}], 'Position', [20, 35 + 60*(k-1), 55, 53 + 60*(k-1)]);
    end

    mulSpecs = {
        'M52_rr', 'Pr_52/1', 'wr_52/1', [110,  25, 150,  58];
        'M52_ii', 'Pi_52/1', 'wi_52/1', [110,  85, 150, 118];
        'M52_ri', 'Pr_52/1', 'wi_52/1', [110, 150, 150, 183];
        'M52_ir', 'Pi_52/1', 'wr_52/1', [110, 210, 150, 243];
    };
    for k = 1:4
        mN = mulSpecs{k, 1};
        pN = [mN '_PREG'];
        cN = [mN '_s40'];
        add_block('simulink/Math Operations/Product', [subPath '/' mN], ...
            'Inputs', '**', 'OutDataTypeStr', 'fixdt(1,32,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', 'Position', mulSpecs{k, 4});
        add_line(subPath, mulSpecs{k, 2}, [mN '/1'], 'autorouting', 'on');
        add_line(subPath, mulSpecs{k, 3}, [mN '/2'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/' pN], 'DelayLength', '1', 'InitialCondition', '0', ...
            'Position', [165, mulSpecs{k,4}(2)+4, 190, mulSpecs{k,4}(4)-4]);
        add_line(subPath, [mN '/1'], [pN '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/' cN], ...
            'OutDataTypeStr', 'fixdt(1,40,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'off', ...
            'Position', [205, mulSpecs{k,4}(2)+4, 245, mulSpecs{k,4}(4)-4]);
        add_line(subPath, [pN '/1'], [cN '/1'], 'autorouting', 'on');
    end

    % Cycle t+6 -> t+7: Complex tap terms CRe_52, CIm_52 WITH CLB Register
    add_block('simulink/Math Operations/Sum', [subPath '/CRe_52'], 'Inputs', '+-', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [265, 45, 292, 85]);
    add_block('simulink/Math Operations/Sum', [subPath '/CIm_52'], 'Inputs', '++', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [265, 170, 292, 210]);
    add_line(subPath, 'M52_rr_s40/1', 'CRe_52/1', 'autorouting', 'on');
    add_line(subPath, 'M52_ii_s40/1', 'CRe_52/2', 'autorouting', 'on');
    add_line(subPath, 'M52_ri_s40/1', 'CIm_52/1', 'autorouting', 'on');
    add_line(subPath, 'M52_ir_s40/1', 'CIm_52/2', 'autorouting', 'on');

    add_block('simulink/Discrete/Delay', [subPath '/CRe_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [304, 52, 326, 78]);
    add_block('simulink/Discrete/Delay', [subPath '/CIm_Reg'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [304, 177, 326, 203]);
    add_line(subPath, 'CRe_52/1', 'CRe_Reg/1', 'autorouting', 'on');
    add_line(subPath, 'CIm_52/1', 'CIm_Reg/1', 'autorouting', 'on');

    % Stage-1 Reduction (13 groups of 4 taps -> reg @ t+8)
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux13_Re'], 'Inputs', '13', 'Position', [490,  20, 500, 295]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux13_Im'], 'Inputs', '13', 'Position', [490, 340, 500, 615]);

    for g = 1:13
        idxStr = sprintf('%d:%d', (g-1)*4 + 1, g*4);
        sR = sprintf('Sel4R_%d', g); smR = sprintf('Sum4R_%d', g); rgR = sprintf('Reg13R_%d', g);
        sI = sprintf('Sel4I_%d', g); smI = sprintf('Sum4I_%d', g); rgI = sprintf('Reg13I_%d', g);

        add_block('simulink/Signal Routing/Selector', [subPath '/' sR], 'InputPortWidth', '52', 'IndexOptions', 'Index vector (dialog)', 'Indices', idxStr, 'Position', [345, 5 + 20*g, 380, 21 + 20*g]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' smR], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [395, 5 + 20*g, 422, 21 + 20*g]);
        add_block('simulink/Discrete/Delay', [subPath '/' rgR], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [438, 5 + 20*g, 462, 21 + 20*g]);
        add_line(subPath, 'CRe_Reg/1', [sR '/1'], 'autorouting', 'on');
        add_line(subPath, [sR '/1'], [smR '/1'], 'autorouting', 'on');
        add_line(subPath, [smR '/1'], [rgR '/1'], 'autorouting', 'on');
        add_line(subPath, [rgR '/1'], sprintf('Mux13_Re/%d', g), 'autorouting', 'on');

        add_block('simulink/Signal Routing/Selector', [subPath '/' sI], 'InputPortWidth', '52', 'IndexOptions', 'Index vector (dialog)', 'Indices', idxStr, 'Position', [345, 325 + 20*g, 380, 341 + 20*g]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' smI], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [395, 325 + 20*g, 422, 341 + 20*g]);
        add_block('simulink/Discrete/Delay', [subPath '/' rgI], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [438, 325 + 20*g, 462, 341 + 20*g]);
        add_line(subPath, 'CIm_Reg/1', [sI '/1'], 'autorouting', 'on');
        add_line(subPath, [sI '/1'], [smI '/1'], 'autorouting', 'on');
        add_line(subPath, [smI '/1'], [rgI '/1'], 'autorouting', 'on');
        add_line(subPath, [rgI '/1'], sprintf('Mux13_Im/%d', g), 'autorouting', 'on');
    end

    % Stage-2 Reduction (4 groups from 13: 1:4, 5:8, 9:12, 13 -> reg @ t+9)
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux4_Re'], 'Inputs', '4', 'Position', [655,  60, 665, 160]);
    add_block('simulink/Signal Routing/Mux', [subPath '/Mux4_Im'], 'Inputs', '4', 'Position', [655, 380, 665, 480]);
    l2Ranges = {'1:4', '5:8', '9:12'};
    for q = 1:3
        s2R = sprintf('SelL2R_%d', q); m2R = sprintf('SumL2R_%d', q); r2R = sprintf('Reg4R_%d', q);
        s2I = sprintf('SelL2I_%d', q); m2I = sprintf('SumL2I_%d', q); r2I = sprintf('Reg4I_%d', q);

        add_block('simulink/Signal Routing/Selector', [subPath '/' s2R], 'InputPortWidth', '13', 'IndexOptions', 'Index vector (dialog)', 'Indices', l2Ranges{q}, 'Position', [520, 40 + 25*q, 555, 58 + 25*q]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' m2R], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [570, 40 + 25*q, 598, 58 + 25*q]);
        add_block('simulink/Discrete/Delay', [subPath '/' r2R], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 40 + 25*q, 636, 58 + 25*q]);
        add_line(subPath, 'Mux13_Re/1', [s2R '/1'], 'autorouting', 'on');
        add_line(subPath, [s2R '/1'], [m2R '/1'], 'autorouting', 'on');
        add_line(subPath, [m2R '/1'], [r2R '/1'], 'autorouting', 'on');
        add_line(subPath, [r2R '/1'], sprintf('Mux4_Re/%d', q), 'autorouting', 'on');

        add_block('simulink/Signal Routing/Selector', [subPath '/' s2I], 'InputPortWidth', '13', 'IndexOptions', 'Index vector (dialog)', 'Indices', l2Ranges{q}, 'Position', [520, 360 + 25*q, 555, 378 + 25*q]);
        add_block('simulink/Math Operations/Sum of Elements', [subPath '/' m2I], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [570, 360 + 25*q, 598, 378 + 25*q]);
        add_block('simulink/Discrete/Delay', [subPath '/' r2I], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 360 + 25*q, 636, 378 + 25*q]);
        add_line(subPath, 'Mux13_Im/1', [s2I '/1'], 'autorouting', 'on');
        add_line(subPath, [s2I '/1'], [m2I '/1'], 'autorouting', 'on');
        add_line(subPath, [m2I '/1'], [r2I '/1'], 'autorouting', 'on');
        add_line(subPath, [r2I '/1'], sprintf('Mux4_Im/%d', q), 'autorouting', 'on');
    end
    % Group 4: element 13 registered directly
    add_block('simulink/Signal Routing/Selector', [subPath '/SelL2R_4'], 'InputPortWidth', '13', 'IndexOptions', 'Index vector (dialog)', 'Indices', '13', 'Position', [520, 140, 555, 158]);
    add_block('simulink/Discrete/Delay', [subPath '/Reg4R_4'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 140, 636, 158]);
    add_line(subPath, 'Mux13_Re/1', 'SelL2R_4/1', 'autorouting', 'on');
    add_line(subPath, 'SelL2R_4/1', 'Reg4R_4/1',  'autorouting', 'on');
    add_line(subPath, 'Reg4R_4/1',  'Mux4_Re/4',  'autorouting', 'on');

    add_block('simulink/Signal Routing/Selector', [subPath '/SelL2I_4'], 'InputPortWidth', '13', 'IndexOptions', 'Index vector (dialog)', 'Indices', '13', 'Position', [520, 460, 555, 478]);
    add_block('simulink/Discrete/Delay', [subPath '/Reg4I_4'], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [612, 460, 636, 478]);
    add_line(subPath, 'Mux13_Im/1', 'SelL2I_4/1', 'autorouting', 'on');
    add_line(subPath, 'SelL2I_4/1', 'Reg4I_4/1',  'autorouting', 'on');
    add_line(subPath, 'Reg4I_4/1',  'Mux4_Im/4',  'autorouting', 'on');

    % Stage-3 Final 4-Input Sum -> >> 13 -> sat16 -> OutReg @ t+10
    for ch = 1:2
        isRe = (ch == 1);
        sfx  = 'Re'; if ~isRe, sfx = 'Im'; end
        yOff = 95;   if ~isRe, yOff = 415; end
        muxS = ['Mux4_' sfx '/1'];

        add_block('simulink/Math Operations/Sum of Elements', [subPath '/Tot4_' sfx], 'Inputs', '+', 'AccumDataTypeStr', 'fixdt(1,40,0)', 'OutDataTypeStr', 'fixdt(1,40,0)', 'SaturateOnIntegerOverflow', 'off', 'Position', [685, yOff, 718, yOff+28]);
        add_line(subPath, muxS, ['Tot4_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Logic and Bit Operations/Shift Arithmetic', [subPath '/Shr13_' sfx], 'BitShiftNumberSource', 'Dialog', 'BitShiftNumber', '13', 'BitShiftDirection', 'Right', 'Position', [735, yOff, 768, yOff+28]);
        add_line(subPath, ['Tot4_' sfx '/1'], ['Shr13_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Discontinuities/Saturation', [subPath '/SatOut_' sfx], 'UpperLimit', '32767', 'LowerLimit', '-32768', 'Position', [785, yOff, 815, yOff+28]);
        add_line(subPath, ['Shr13_' sfx '/1'], ['SatOut_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Signal Attributes/Data Type Conversion', [subPath '/Out16_' sfx], 'OutDataTypeStr', 'fixdt(1,16,0)', 'RndMeth', 'Floor', 'SaturateOnIntegerOverflow', 'on', 'Position', [830, yOff, 870, yOff+28]);
        add_line(subPath, ['SatOut_' sfx '/1'], ['Out16_' sfx '/1'], 'autorouting', 'on');

        add_block('simulink/Discrete/Delay', [subPath '/OutReg_' sfx], 'DelayLength', '1', 'InitialCondition', '0', 'Position', [885, yOff, 912, yOff+28]);
        add_line(subPath, ['Out16_' sfx '/1'], ['OutReg_' sfx '/1'], 'autorouting', 'on');
    end

    add_block('simulink/Sinks/Out1', [subPath '/dpd_re'], 'Position', [945, 100, 980, 118]);
    add_block('simulink/Sinks/Out1', [subPath '/dpd_im'], 'Position', [945, 420, 980, 438]);
    add_line(subPath, 'OutReg_Re/1', 'dpd_re/1', 'autorouting', 'on');
    add_line(subPath, 'OutReg_Im/1', 'dpd_im/1', 'autorouting', 'on');
end
