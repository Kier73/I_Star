// =============================================================================
// I* Sub-OS v0.9 - Track 4: 1-Cycle Constant-Time I* Hardware ALU
//
// Group:  I* < SU(2) over (1/4)Z[sqrt(5)]^4 (120 elements, Z(I*)={0,1})
// Traps:  120..127 (8 absorbing sticky trap codes; bit-7 set clamps to 127)
// Modes:  Single-lane (7b x 7b -> 7b) and 8-lane (I*)^8 (64b x 64b -> 64b)
//         with 1-cycle holonomy accumulation (H_next = cap * H_cur).
// Timing: Strictly 1-cycle synchronous BRAM lookup; zero data-dependent branches.
// =============================================================================
`timescale 1ns/1ps

module istar_ct_rom_dp #(
    parameter INIT_FILE = "istar_cayley_128x128.hex"
) (
    input  wire        clk,
    input  wire [13:0] addr_a,
    output reg  [6:0]  dout_a,
    input  wire [13:0] addr_b,
    output reg  [6:0]  dout_b
);
    (* rom_style = "block" *)
    reg [6:0] rom [0:16383];

    initial begin
        $readmemh(INIT_FILE, rom);
    end

    always @(posedge clk) begin
        dout_a <= rom[addr_a];
        dout_b <= rom[addr_b];
    end
endmodule

module istar_ct_lane #(
    parameter INIT_FILE = "istar_cayley_128x128.hex"
) (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       en,
    input  wire [6:0] a,
    input  wire [6:0] b,
    output wire [6:0] y,
    output wire       trap,
    output reg        valid
);
    (* rom_style = "block" *)
    reg [6:0] rom [0:16383];
    reg [6:0] y_reg;

    initial begin
        $readmemh(INIT_FILE, rom);
    end

    always @(posedge clk) begin
        if (en) begin
            y_reg <= rom[{a, b}];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid <= 1'b0;
        end else begin
            valid <= en;
        end
    end

    assign y    = y_reg;
    assign trap = (y_reg >= 7'd120);
endmodule

module istar_ct_alu #(
    parameter INIT_FILE = "istar_cayley_128x128.hex"
) (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        en,          // Execute 1-cycle constant-time multiply
    input  wire        mode_8lane,  // 0: single-lane (7b), 1: 8-lane (64b)
    input  wire        acc_en,      // 1: b operand sourced from holonomy accumulator
    input  wire        acc_clear,   // 1: reset holonomy accumulator to identity (0)

    // Single-lane 7-bit interface
    input  wire [6:0]  a_single,
    input  wire [6:0]  b_single,
    output wire [6:0]  y_single,
    output wire        trap_single,

    // 8-lane (I*)^8 packed 64-bit interface (8 x 8-bit lanes)
    input  wire [63:0] a_vec,
    input  wire [63:0] b_vec,
    output wire [63:0] y_vec,
    output wire [7:0]  trap_mask,
    output wire        any_trap,

    // Live 64-bit holonomy accumulator state and valid strobe
    output wire [63:0] acc_reg,
    output reg         valid
);
    wire [6:0] a_lane [0:7];
    wire [6:0] b_lane [0:7];
    wire [6:0] y_lane [0:7];

    reg  [63:0] acc_q;
    reg         acc_commit_pending;
    reg         mode_8lane_q;

    // 1-cycle forwarding path enables bubble-free back-to-back holonomy accumulation
    wire [63:0] acc_fwd = mode_8lane_q ? y_vec : {acc_q[63:8], 1'b0, y_lane[0]};
    wire [63:0] acc_live = acc_clear ? 64'h0 : (acc_commit_pending ? acc_fwd : acc_q);
    assign acc_reg = acc_live;

    wire [63:0] b_effective = acc_en ? acc_live : b_vec;

    // Constant-time lane sanitization: bit 7 set -> clamp to absorbing trap 127
    wire [6:0] a0_vec_s = a_vec[7]       ? 7'd127 : a_vec[6:0];
    wire [6:0] b0_vec_s = b_effective[7] ? 7'd127 : b_effective[6:0];

    assign a_lane[0] = mode_8lane ? a0_vec_s : a_single;
    assign b_lane[0] = mode_8lane ? b0_vec_s : (acc_en ? acc_live[6:0] : b_single);

    genvar g;
    generate
        for (g = 1; g < 8; g = g + 1) begin : gen_sanitize
            assign a_lane[g] = a_vec[g*8 + 7]       ? 7'd127 : a_vec[g*8 +: 7];
            assign b_lane[g] = b_effective[g*8 + 7] ? 7'd127 : b_effective[g*8 +: 7];
        end
    endgenerate

    // 4 true dual-port synchronous BRAMs provide all 8 lanes in 1 clock cycle
    generate
        for (g = 0; g < 4; g = g + 1) begin : gen_rom_dp
            istar_ct_rom_dp #(
                .INIT_FILE(INIT_FILE)
            ) u_rom_dp (
                .clk    (clk),
                .addr_a ({a_lane[2*g],     b_lane[2*g]}),
                .dout_a (y_lane[2*g]),
                .addr_b ({a_lane[2*g + 1], b_lane[2*g + 1]}),
                .dout_b (y_lane[2*g + 1])
            );
        end
    endgenerate

    // Pack 8x 7-bit results into 64-bit output (bit 7 = 0) and sticky trap flags
    generate
        for (g = 0; g < 8; g = g + 1) begin : gen_pack
            assign y_vec[g*8 +: 8] = {1'b0, y_lane[g]};
            assign trap_mask[g]    = (y_lane[g] >= 7'd120);
        end
    endgenerate

    assign y_single    = y_lane[0];
    assign trap_single = trap_mask[0];
    assign any_trap    = |trap_mask;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid              <= 1'b0;
            acc_commit_pending <= 1'b0;
            mode_8lane_q       <= 1'b0;
            acc_q              <= 64'h0;
        end else begin
            valid              <= en;
            acc_commit_pending <= en && acc_en && !acc_clear;
            mode_8lane_q       <= mode_8lane;

            if (acc_clear) begin
                acc_q <= 64'h0;
            end else if (acc_commit_pending) begin
                acc_q <= acc_fwd;
            end
        end
    end
endmodule
