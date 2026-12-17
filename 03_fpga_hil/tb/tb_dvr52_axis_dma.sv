`timescale 1ns / 1ps
// =============================================================================
// SystemVerilog RTL Testbench: tb_dvr52_axis_dma
// Verifies 1,037-beat 128-bit AXI-Stream DMA transaction -> DVR-52 288-DSP DUT
// -> 1,024-beat 128-bit output (`8,192` int16 words, `0` mismatches,
// `CRC-32 = 0x9B480FAA`) in Vivado 2026.1 `xsim`.
// =============================================================================

module tb_dvr52_axis_dma;

    reg          aclk = 1'b0;
    always #3.333 aclk = ~aclk; // ~150 MHz

    reg          aresetn = 1'b0;
    reg  [127:0] s_axis_tdata  = 128'd0;
    reg          s_axis_tvalid = 1'b0;
    wire         s_axis_tready;
    reg          s_axis_tlast  = 1'b0;

    wire [127:0] m_axis_tdata;
    wire [15:0]  m_axis_tkeep;
    wire         m_axis_tvalid;
    reg          m_axis_tready = 1'b1;
    wire         m_axis_tlast;

    reg  [7:0]   S_AXI_ARADDR  = 8'd0;
    reg          S_AXI_ARVALID = 1'b0;
    wire         S_AXI_ARREADY;
    wire [31:0]  S_AXI_RDATA;
    wire [1:0]   S_AXI_RRESP;
    wire         S_AXI_RVALID;
    reg          S_AXI_RREADY  = 1'b1;
    wire [3:0]   pl_led;

    dvr52_axis_dma_top u_dut (
        .aclk          (aclk),
        .aresetn       (aresetn),
        .s_axis_tdata  (s_axis_tdata),
        .s_axis_tkeep  (16'hFFFF),
        .s_axis_tvalid (s_axis_tvalid),
        .s_axis_tready (s_axis_tready),
        .s_axis_tlast  (s_axis_tlast),
        .m_axis_tdata  (m_axis_tdata),
        .m_axis_tkeep  (m_axis_tkeep),
        .m_axis_tvalid (m_axis_tvalid),
        .m_axis_tready (m_axis_tready),
        .m_axis_tlast  (m_axis_tlast),
        .S_AXI_AWADDR  (8'd0),
        .S_AXI_AWVALID (1'b0),
        .S_AXI_AWREADY (),
        .S_AXI_WDATA   (32'd0),
        .S_AXI_WSTRB   (4'hF),
        .S_AXI_WVALID  (1'b0),
        .S_AXI_WREADY  (),
        .S_AXI_BRESP   (),
        .S_AXI_BVALID  (),
        .S_AXI_BREADY  (1'b1),
        .S_AXI_ARADDR  (S_AXI_ARADDR),
        .S_AXI_ARVALID (S_AXI_ARVALID),
        .S_AXI_ARREADY (S_AXI_ARREADY),
        .S_AXI_RDATA   (S_AXI_RDATA),
        .S_AXI_RRESP   (S_AXI_RRESP),
        .S_AXI_RVALID  (S_AXI_RVALID),
        .S_AXI_RREADY  (S_AXI_RREADY),
        .pl_led        (pl_led)
    );

    integer tx_mem [0:1036][0:7];
    integer rx_exp [0:1023][0:7];
    integer fd_tx, fd_rx, r, b, c;
    integer out_beat = 0;
    integer mismatches = 0;
    reg signed [15:0] got_w, exp_w;

    task axi_read(input [7:0] addr, output [31:0] val);
        begin
            @(posedge aclk);
            S_AXI_ARADDR  <= addr;
            S_AXI_ARVALID <= 1'b1;
            wait (S_AXI_ARREADY);
            @(posedge aclk);
            S_AXI_ARVALID <= 1'b0;
            wait (S_AXI_RVALID);
            val = S_AXI_RDATA;
            @(posedge aclk);
        end
    endtask

    reg [31:0] rd_crc, rd_cyc, rd_sig;

    initial begin
        fd_tx = $fopen("C:/Users/fidel/.gemini/antigravity/scratch/rf-twin-6g/01_apa_sionna_mission/export/axis_dma_dvr52_tx_1037x8_s16.csv", "r");
        fd_rx = $fopen("C:/Users/fidel/.gemini/antigravity/scratch/rf-twin-6g/01_apa_sionna_mission/export/golden_dvr52_rx_1024x8_s16.csv", "r");
        if (fd_tx == 0 || fd_rx == 0) begin
            $display("FATAL: Could not open stimulus/golden CSV files.");
            $finish(1);
        end
        for (b = 0; b < 1037; b = b + 1) begin
            r = $fscanf(fd_tx, "%d,%d,%d,%d,%d,%d,%d,%d\n",
                tx_mem[b][0], tx_mem[b][1], tx_mem[b][2], tx_mem[b][3],
                tx_mem[b][4], tx_mem[b][5], tx_mem[b][6], tx_mem[b][7]);
        end
        for (b = 0; b < 1024; b = b + 1) begin
            r = $fscanf(fd_rx, "%d,%d,%d,%d,%d,%d,%d,%d\n",
                rx_exp[b][0], rx_exp[b][1], rx_exp[b][2], rx_exp[b][3],
                rx_exp[b][4], rx_exp[b][5], rx_exp[b][6], rx_exp[b][7]);
        end
        $fclose(fd_tx);
        $fclose(fd_rx);

        repeat (10) @(posedge aclk);
        aresetn <= 1'b1;
        repeat (5) @(posedge aclk);

        for (b = 0; b < 1037; b = b + 1) begin
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= (b == 1036);
            s_axis_tdata  <= {
                tx_mem[b][7][15:0], tx_mem[b][6][15:0],
                tx_mem[b][5][15:0], tx_mem[b][4][15:0],
                tx_mem[b][3][15:0], tx_mem[b][2][15:0],
                tx_mem[b][1][15:0], tx_mem[b][0][15:0]
            };
            @(posedge aclk);
            while (!s_axis_tready) @(posedge aclk);
        end
        s_axis_tvalid <= 1'b0;
        s_axis_tlast  <= 1'b0;

        wait (out_beat == 1024);
        repeat (8) @(posedge aclk);

        axi_read(8'h10, rd_sig);
        axi_read(8'h0C, rd_cyc);
        axi_read(8'h1C, rd_crc);

        $display("[XSIM-DVR52] SIG=0x%08X | ACTIVE_CYCLES=%0d | STREAM_CRC32=0x%08X | MISMATCHES=%0d / 8192",
                 rd_sig, rd_cyc, rd_crc, mismatches);
        if (mismatches != 0 || rd_crc !== 32'h9B480FAA) begin
            $display("FATAL: XSIM verification failed!");
            $finish(1);
        end
        $display("[XSIM-DVR52] PASS: 0 / 8192 bit mismatches & exact CRC-32 0x9B480FAA!");
        $finish(0);
    end

    always @(posedge aclk) begin
        if (aresetn && m_axis_tvalid && m_axis_tready) begin
            for (c = 0; c < 8; c = c + 1) begin
                got_w = $signed(m_axis_tdata[c*16 +: 16]);
                exp_w = rx_exp[out_beat][c][15:0];
                if (got_w !== exp_w) begin
                    if (mismatches < 16)
                        $display("MISMATCH beat=%0d lane=%0d got=%0d exp=%0d", out_beat, c, got_w, exp_w);
                    mismatches = mismatches + 1;
                end
            end
            out_beat = out_beat + 1;
        end
    end

endmodule
