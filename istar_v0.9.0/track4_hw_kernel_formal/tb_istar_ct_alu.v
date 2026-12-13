// =============================================================================
// I* Sub-OS v0.9 - Track 4: Exhaustive & Randomized Verification Testbench
//
// Test 1: Exhaustive 16,384 (128x128) single-lane vector parity + 1-cycle check
// Test 2: 1,000 randomized 8-lane (I*)^8 holonomy accumulation sequences
//         (8 steps each = 8,000 64-bit ops = 64,000 lane checks) with sticky
//         trap injection (120..127)
// Test 3: AXI4-Lite register wrapper end-to-end verification
// =============================================================================
`timescale 1ns/1ps

module tb_istar_ct_alu;
    reg clk = 1'b0;
    always #5 clk = ~clk; // 100 MHz

    reg        rst_n;
    reg        en;
    reg        mode_8lane;
    reg        acc_en;
    reg        acc_clear;
    reg  [6:0] a_single;
    reg  [6:0] b_single;
    wire [6:0] y_single;
    wire       trap_single;

    reg  [63:0] a_vec;
    reg  [63:0] b_vec;
    wire [63:0] y_vec;
    wire [7:0]  trap_mask;
    wire        any_trap;
    wire [63:0] acc_reg;
    wire        valid;

    // Golden Cayley table
    reg [6:0] golden [0:16383];

    istar_ct_alu #(
        .INIT_FILE("istar_cayley_128x128.hex")
    ) dut (
        .clk         (clk),
        .rst_n       (rst_n),
        .en          (en),
        .mode_8lane  (mode_8lane),
        .acc_en      (acc_en),
        .acc_clear   (acc_clear),
        .a_single    (a_single),
        .b_single    (b_single),
        .y_single    (y_single),
        .trap_single (trap_single),
        .a_vec       (a_vec),
        .b_vec       (b_vec),
        .y_vec       (y_vec),
        .trap_mask   (trap_mask),
        .any_trap    (any_trap),
        .acc_reg     (acc_reg),
        .valid       (valid)
    );

    // AXI4-Lite wrapper instance
    reg         axi_awvalid;
    reg  [5:0]  axi_awaddr;
    wire        axi_awready;
    reg  [31:0] axi_wdata;
    reg  [3:0]  axi_wstrb;
    reg         axi_wvalid;
    wire        axi_wready;
    wire [1:0]  axi_bresp;
    wire        axi_bvalid;
    reg         axi_bready;
    reg  [5:0]  axi_araddr;
    reg         axi_arvalid;
    wire        axi_arready;
    wire [31:0] axi_rdata;
    wire [1:0]  axi_rresp;
    wire        axi_rvalid;
    reg         axi_rready;

    istar_axi_wrapper #(
        .INIT_FILE("istar_cayley_128x128.hex")
    ) u_axi (
        .S_AXI_ACLK    (clk),
        .S_AXI_ARESETN (rst_n),
        .S_AXI_AWADDR  (axi_awaddr),
        .S_AXI_AWVALID (axi_awvalid),
        .S_AXI_AWREADY (axi_awready),
        .S_AXI_WDATA   (axi_wdata),
        .S_AXI_WSTRB   (axi_wstrb),
        .S_AXI_WVALID  (axi_wvalid),
        .S_AXI_WREADY  (axi_wready),
        .S_AXI_BRESP   (axi_bresp),
        .S_AXI_BVALID  (axi_bvalid),
        .S_AXI_BREADY  (axi_bready),
        .S_AXI_ARADDR  (axi_araddr),
        .S_AXI_ARVALID (axi_arvalid),
        .S_AXI_ARREADY (axi_arready),
        .S_AXI_RDATA   (axi_rdata),
        .S_AXI_RRESP   (axi_rresp),
        .S_AXI_RVALID  (axi_rvalid),
        .S_AXI_RREADY  (axi_rready)
    );

    // Counters
    integer single_vectors = 0;
    integer single_mismatches = 0;
    integer seq_count = 0;
    integer lane_ops = 0;
    integer lane_mismatches = 0;
    integer traps_injected = 0;
    integer sticky_checks = 0;
    integer axi_checks = 0;
    integer axi_mismatches = 0;

    integer ia, ib, seq, step, ln;
    integer seed = 32'h157A_0904;
    reg [63:0] exp_acc;
    reg [63:0] step_cap;
    reg [7:0]  exp_trap_mask;
    reg [6:0]  exp_y;
    reg [7:0]  cap_byte;
    reg [7:0]  cur_byte;
    reg [31:0] rval;

    // AXI4-Lite helper tasks (NBA-safe handshake)
    task axi_write(input [5:0] addr, input [31:0] data);
        begin
            @(negedge clk);
            axi_awaddr  = addr;
            axi_awvalid = 1'b1;
            axi_wdata   = data;
            axi_wstrb   = 4'hF;
            axi_wvalid  = 1'b1;
            axi_bready  = 1'b0;
            @(posedge clk); #1;
            while (!axi_awready) begin
                @(posedge clk); #1;
            end
            @(negedge clk);
            axi_awvalid = 1'b0;
            axi_wvalid  = 1'b0;
            axi_bready  = 1'b1;
            while (!axi_bvalid) begin
                @(posedge clk); #1;
            end
            @(posedge clk); #1;
            axi_bready  = 1'b0;
        end
    endtask

    task axi_read(input [5:0] addr, output [31:0] data);
        begin
            @(negedge clk);
            axi_araddr  = addr;
            axi_arvalid = 1'b1;
            axi_rready  = 1'b0;
            @(posedge clk); #1;
            while (!axi_arready) begin
                @(posedge clk); #1;
            end
            @(negedge clk);
            axi_arvalid = 1'b0;
            axi_rready  = 1'b1;
            while (!axi_rvalid) begin
                @(posedge clk); #1;
            end
            data = axi_rdata;
            @(posedge clk); #1;
            axi_rready  = 1'b0;
        end
    endtask

    initial begin
        $readmemh("istar_cayley_128x128.hex", golden);

        rst_n       = 1'b0;
        en          = 1'b0;
        mode_8lane  = 1'b0;
        acc_en      = 1'b0;
        acc_clear   = 1'b0;
        a_single    = 7'd0;
        b_single    = 7'd0;
        a_vec       = 64'h0;
        b_vec       = 64'h0;
        axi_awvalid = 1'b0;
        axi_awaddr  = 6'h0;
        axi_wdata   = 32'h0;
        axi_wstrb   = 4'h0;
        axi_wvalid  = 1'b0;
        axi_bready  = 1'b0;
        axi_araddr  = 6'h0;
        axi_arvalid = 1'b0;
        axi_rready  = 1'b0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // ---------------------------------------------------------------------
        // TEST 1: Exhaustive 128x128 = 16,384 single-lane parity verification
        // ---------------------------------------------------------------------
        mode_8lane = 1'b0;
        acc_en     = 1'b0;
        for (ia = 0; ia < 128; ia = ia + 1) begin
            for (ib = 0; ib < 128; ib = ib + 1) begin
                @(negedge clk);
                en       = 1'b1;
                a_single = ia[6:0];
                b_single = ib[6:0];
                @(posedge clk);
                #1; // Sample 1-cycle synchronous output
                exp_y = golden[{ia[6:0], ib[6:0]}];
                single_vectors = single_vectors + 1;
                if (!valid || y_single !== exp_y || trap_single !== (exp_y >= 7'd120)) begin
                    single_mismatches = single_mismatches + 1;
                    if (single_mismatches <= 5) begin
                        $display("FAIL SINGLE (%0d,%0d): got y=%0d trap=%b valid=%b, exp y=%0d",
                                 ia, ib, y_single, trap_single, valid, exp_y);
                    end
                end
            end
        end
        @(negedge clk);
        en = 1'b0;
        @(posedge clk);

        // ---------------------------------------------------------------------
        // TEST 2: 1,000 randomized 8-lane (I*)^8 accumulation sequences
        //         with sticky trap injection (120..127)
        // ---------------------------------------------------------------------
        mode_8lane = 1'b1;
        for (seq = 0; seq < 1000; seq = seq + 1) begin
            seq_count = seq_count + 1;
            // Clear accumulator to 8x identity (0)
            @(negedge clk);
            en        = 1'b0;
            acc_en    = 1'b0;
            acc_clear = 1'b1;
            @(posedge clk);
            @(negedge clk);
            acc_clear = 1'b0;
            exp_acc   = 64'h0;

            // 8 back-to-back 1-cycle holonomy steps per sequence
            for (step = 0; step < 8; step = step + 1) begin
                step_cap      = 64'h0;
                exp_trap_mask = 8'h0;

                for (ln = 0; ln < 8; ln = ln + 1) begin
                    // Inject trap (120..127) with ~12.5% probability per lane
                    if (($random(seed) & 32'h7) == 0) begin
                        cap_byte = 8'd120 + ($random(seed) & 32'h7);
                        traps_injected = traps_injected + 1;
                    end else begin
                        cap_byte = ({1'b0, $random(seed)} % 120);
                    end
                    step_cap[ln*8 +: 8] = cap_byte;

                    cur_byte = exp_acc[ln*8 +: 8];
                    exp_y    = golden[{cap_byte[6:0], cur_byte[6:0]}];
                    if (cur_byte >= 8'd120) begin
                        sticky_checks = sticky_checks + 1;
                    end
                    exp_acc[ln*8 +: 8] = {1'b0, exp_y};
                    exp_trap_mask[ln]  = (exp_y >= 7'd120);
                end

                @(negedge clk);
                en     = 1'b1;
                acc_en = 1'b1;
                a_vec  = step_cap;
                @(posedge clk);
                #1;

                lane_ops = lane_ops + 8;
                if (!valid || y_vec !== exp_acc || acc_reg !== exp_acc ||
                    trap_mask !== exp_trap_mask || any_trap !== (|exp_trap_mask)) begin
                    lane_mismatches = lane_mismatches + 1;
                    if (lane_mismatches <= 5) begin
                        $display("FAIL 8LANE seq=%0d step=%0d: got y=%016h acc=%016h tmask=%02h, exp=%016h tmask=%02h",
                                 seq, step, y_vec, acc_reg, trap_mask, exp_acc, exp_trap_mask);
                    end
                end
            end

            @(negedge clk);
            en     = 1'b0;
            acc_en = 1'b0;
            @(posedge clk);
        end

        // ---------------------------------------------------------------------
        // TEST 3: AXI4-Lite Wrapper Verification
        // ---------------------------------------------------------------------
        // 3a: Clear accumulator
        axi_write(6'h00, 32'h0000_0008); // acc_clear=1
        // 3b: Single-lane multiply via AXI: 5 * 17
        axi_write(6'h08, 32'd5);
        axi_write(6'h10, 32'd17);
        axi_write(6'h00, 32'h0000_0001); // start=1, mode_8lane=0, acc_en=0
        repeat (2) @(posedge clk);
        axi_read(6'h18, rval);
        axi_checks = axi_checks + 1;
        if (rval[6:0] !== golden[{7'd5, 7'd17}]) begin
            axi_mismatches = axi_mismatches + 1;
            $display("FAIL AXI single: got %0d exp %0d", rval[6:0], golden[{7'd5, 7'd17}]);
        end

        // 3c: 8-lane holonomy accumulate with trap 123 in lane 2
        axi_write(6'h08, 32'h03_7B_02_01); // lanes 0..3: 1, 2, 123(trap), 3
        axi_write(6'h0C, 32'h07_06_05_04); // lanes 4..7: 4, 5, 6, 7
        axi_write(6'h00, 32'h0000_0007);   // start=1, mode_8lane=1, acc_en=1
        repeat (2) @(posedge clk);
        axi_read(6'h04, rval);             // STATUS
        axi_checks = axi_checks + 1;
        if (rval[31:16] !== 16'h0904 || rval[15:8] !== 8'b0000_0100 || rval[1:0] !== 2'b11) begin
            axi_mismatches = axi_mismatches + 1;
            $display("FAIL AXI status: got %08h", rval);
        end
        // Second accumulation step: lane 2 must remain sticky at 123 even with valid cap=5
        axi_write(6'h08, 32'h05_05_05_05);
        axi_write(6'h0C, 32'h05_05_05_05);
        axi_write(6'h00, 32'h0000_0007);
        repeat (2) @(posedge clk);
        axi_read(6'h20, rval);             // ACC_LO
        axi_checks = axi_checks + 1;
        if (rval[23:16] !== 8'd123) begin
            axi_mismatches = axi_mismatches + 1;
            $display("FAIL AXI sticky trap: lane 2 got %0d, exp 123", rval[23:16]);
        end

        $display("=================================================================");
        $display("I* Sub-OS v0.9 Track 4 RTL Simulation Summary");
        $display("  Exhaustive 128x128 single-lane vectors : %0d / 16384 (mismatches: %0d)",
                 single_vectors, single_mismatches);
        $display("  Randomized 8-lane sequences            : %0d (lane ops: %0d, mismatches: %0d)",
                 seq_count, lane_ops, lane_mismatches);
        $display("  Traps injected / sticky checks         : %0d / %0d",
                 traps_injected, sticky_checks);
        $display("  AXI4-Lite wrapper checks               : %0d (mismatches: %0d)",
                 axi_checks, axi_mismatches);
        $display("=================================================================");

        if (single_mismatches != 0 || lane_mismatches != 0 || axi_mismatches != 0) begin
            $fatal(1, "SIMULATION FAILED");
        end
        $finish;
    end
endmodule
