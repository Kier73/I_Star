// =============================================================================
// I* Sub-OS v0.9 - Track 4: AXI4-Lite Register Wrapper for istar_ct_alu
//
// Register Map (32-bit word-aligned):
//   0x00 CTRL     (W/R): [0]=start (self-clearing), [1]=mode_8lane,
//                        [2]=acc_en, [3]=acc_clear (self-clearing)
//   0x04 STATUS   (R)  : [0]=valid_latched, [1]=any_trap, [15:8]=trap_mask,
//                        [31:16]=16'h0904 (v0.9 Track 4)
//   0x08 OP_A_LO  (R/W): a_vec[31:0]  (also a_single = [6:0])
//   0x0C OP_A_HI  (R/W): a_vec[63:32]
//   0x10 OP_B_LO  (R/W): b_vec[31:0]  (also b_single = [6:0])
//   0x14 OP_B_HI  (R/W): b_vec[63:32]
//   0x18 RES_Y_LO (R)  : y_vec[31:0]  (also y_single = [6:0])
//   0x1C RES_Y_HI (R)  : y_vec[63:32]
//   0x20 ACC_LO   (R)  : acc_reg[31:0]
//   0x24 ACC_HI   (R)  : acc_reg[63:32]
// =============================================================================
`timescale 1ns/1ps

module istar_axi_wrapper #(
    parameter INIT_FILE  = "istar_cayley_128x128.hex",
    parameter ADDR_WIDTH = 6
) (
    input  wire                  S_AXI_ACLK,
    input  wire                  S_AXI_ARESETN,

    // Write Address Channel
    input  wire [ADDR_WIDTH-1:0] S_AXI_AWADDR,
    input  wire                  S_AXI_AWVALID,
    output reg                   S_AXI_AWREADY,

    // Write Data Channel
    input  wire [31:0]           S_AXI_WDATA,
    input  wire [3:0]            S_AXI_WSTRB,
    input  wire                  S_AXI_WVALID,
    output reg                   S_AXI_WREADY,

    // Write Response Channel
    output wire [1:0]            S_AXI_BRESP,
    output reg                   S_AXI_BVALID,
    input  wire                  S_AXI_BREADY,

    // Read Address Channel
    input  wire [ADDR_WIDTH-1:0] S_AXI_ARADDR,
    input  wire                  S_AXI_ARVALID,
    output reg                   S_AXI_ARREADY,

    // Read Data Channel
    output reg  [31:0]           S_AXI_RDATA,
    output wire [1:0]            S_AXI_RRESP,
    output reg                   S_AXI_RVALID,
    input  wire                  S_AXI_RREADY
);
    assign S_AXI_BRESP = 2'b00; // OKAY
    assign S_AXI_RRESP = 2'b00; // OKAY

    // Internal control and operand registers
    reg        reg_mode_8lane;
    reg        reg_acc_en;
    reg        alu_en_pulse;
    reg        alu_acc_clear_pulse;

    reg [63:0] reg_op_a;
    reg [63:0] reg_op_b;
    reg [63:0] reg_res_y;
    reg [7:0]  reg_trap_mask;
    reg        reg_any_trap;
    reg        reg_valid_latched;

    wire [6:0]  alu_y_single;
    wire        alu_trap_single;
    wire [63:0] alu_y_vec;
    wire [7:0]  alu_trap_mask;
    wire        alu_any_trap;
    wire [63:0] alu_acc_reg;
    wire        alu_valid;

    istar_ct_alu #(
        .INIT_FILE(INIT_FILE)
    ) u_alu (
        .clk         (S_AXI_ACLK),
        .rst_n       (S_AXI_ARESETN),
        .en          (alu_en_pulse),
        .mode_8lane  (reg_mode_8lane),
        .acc_en      (reg_acc_en),
        .acc_clear   (alu_acc_clear_pulse),
        .a_single    (reg_op_a[6:0]),
        .b_single    (reg_op_b[6:0]),
        .y_single    (alu_y_single),
        .trap_single (alu_trap_single),
        .a_vec       (reg_op_a),
        .b_vec       (reg_op_b),
        .y_vec       (alu_y_vec),
        .trap_mask   (alu_trap_mask),
        .any_trap    (alu_any_trap),
        .acc_reg     (alu_acc_reg),
        .valid       (alu_valid)
    );

    // Latch ALU outputs whenever valid asserts (1 cycle after start pulse)
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            reg_res_y         <= 64'h0;
            reg_trap_mask     <= 8'h0;
            reg_any_trap      <= 1'b0;
            reg_valid_latched <= 1'b0;
        end else begin
            if (alu_acc_clear_pulse) begin
                reg_trap_mask <= 8'h0;
                reg_any_trap  <= 1'b0;
            end
            if (alu_valid) begin
                reg_res_y         <= reg_mode_8lane ? alu_y_vec : {57'h0, alu_y_single};
                reg_trap_mask     <= reg_mode_8lane ? alu_trap_mask : {7'b0, alu_trap_single};
                reg_any_trap      <= reg_mode_8lane ? alu_any_trap  : alu_trap_single;
                reg_valid_latched <= 1'b1;
            end else if (alu_en_pulse) begin
                reg_valid_latched <= 1'b0;
            end
        end
    end

    // AXI4-Lite Write FSM (accepts AW & W simultaneously when B channel is free)
    wire wr_fire = S_AXI_AWVALID && S_AXI_WVALID && !S_AXI_BVALID;

    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_AWREADY       <= 1'b0;
            S_AXI_WREADY        <= 1'b0;
            S_AXI_BVALID        <= 1'b0;
            reg_mode_8lane      <= 1'b0;
            reg_acc_en          <= 1'b0;
            alu_en_pulse        <= 1'b0;
            alu_acc_clear_pulse <= 1'b0;
            reg_op_a            <= 64'h0;
            reg_op_b            <= 64'h0;
        end else begin
            // Default self-clearing pulses
            alu_en_pulse        <= 1'b0;
            alu_acc_clear_pulse <= 1'b0;
            S_AXI_AWREADY       <= 1'b0;
            S_AXI_WREADY        <= 1'b0;

            if (wr_fire && !S_AXI_AWREADY) begin
                S_AXI_AWREADY <= 1'b1;
                S_AXI_WREADY  <= 1'b1;
                S_AXI_BVALID  <= 1'b1;

                case (S_AXI_AWADDR[5:2])
                    4'h0: begin // 0x00 CTRL
                        if (S_AXI_WSTRB[0]) begin
                            alu_en_pulse        <= S_AXI_WDATA[0];
                            reg_mode_8lane      <= S_AXI_WDATA[1];
                            reg_acc_en          <= S_AXI_WDATA[2];
                            alu_acc_clear_pulse <= S_AXI_WDATA[3];
                        end
                    end
                    4'h2: begin // 0x08 OP_A_LO
                        if (S_AXI_WSTRB[0]) reg_op_a[7:0]   <= S_AXI_WDATA[7:0];
                        if (S_AXI_WSTRB[1]) reg_op_a[15:8]  <= S_AXI_WDATA[15:8];
                        if (S_AXI_WSTRB[2]) reg_op_a[23:16] <= S_AXI_WDATA[23:16];
                        if (S_AXI_WSTRB[3]) reg_op_a[31:24] <= S_AXI_WDATA[31:24];
                    end
                    4'h3: begin // 0x0C OP_A_HI
                        if (S_AXI_WSTRB[0]) reg_op_a[39:32] <= S_AXI_WDATA[7:0];
                        if (S_AXI_WSTRB[1]) reg_op_a[47:40] <= S_AXI_WDATA[15:8];
                        if (S_AXI_WSTRB[2]) reg_op_a[55:48] <= S_AXI_WDATA[23:16];
                        if (S_AXI_WSTRB[3]) reg_op_a[63:56] <= S_AXI_WDATA[31:24];
                    end
                    4'h4: begin // 0x10 OP_B_LO
                        if (S_AXI_WSTRB[0]) reg_op_b[7:0]   <= S_AXI_WDATA[7:0];
                        if (S_AXI_WSTRB[1]) reg_op_b[15:8]  <= S_AXI_WDATA[15:8];
                        if (S_AXI_WSTRB[2]) reg_op_b[23:16] <= S_AXI_WDATA[23:16];
                        if (S_AXI_WSTRB[3]) reg_op_b[31:24] <= S_AXI_WDATA[31:24];
                    end
                    4'h5: begin // 0x14 OP_B_HI
                        if (S_AXI_WSTRB[0]) reg_op_b[39:32] <= S_AXI_WDATA[7:0];
                        if (S_AXI_WSTRB[1]) reg_op_b[47:40] <= S_AXI_WDATA[15:8];
                        if (S_AXI_WSTRB[2]) reg_op_b[55:48] <= S_AXI_WDATA[23:16];
                        if (S_AXI_WSTRB[3]) reg_op_b[63:56] <= S_AXI_WDATA[31:24];
                    end
                    default: ;
                endcase
            end else if (S_AXI_BVALID && S_AXI_BREADY) begin
                S_AXI_BVALID <= 1'b0;
            end
        end
    end

    // AXI4-Lite Read FSM
    always @(posedge S_AXI_ACLK or negedge S_AXI_ARESETN) begin
        if (!S_AXI_ARESETN) begin
            S_AXI_ARREADY <= 1'b0;
            S_AXI_RVALID  <= 1'b0;
            S_AXI_RDATA   <= 32'h0;
        end else begin
            S_AXI_ARREADY <= 1'b0;
            if (S_AXI_ARVALID && !S_AXI_RVALID && !S_AXI_ARREADY) begin
                S_AXI_ARREADY <= 1'b1;
                S_AXI_RVALID  <= 1'b1;
                case (S_AXI_ARADDR[5:2])
                    4'h0: S_AXI_RDATA <= {29'h0, reg_acc_en, reg_mode_8lane, 1'b0};
                    4'h1: S_AXI_RDATA <= {16'h0904, reg_trap_mask, 6'h0, reg_any_trap, reg_valid_latched};
                    4'h2: S_AXI_RDATA <= reg_op_a[31:0];
                    4'h3: S_AXI_RDATA <= reg_op_a[63:32];
                    4'h4: S_AXI_RDATA <= reg_op_b[31:0];
                    4'h5: S_AXI_RDATA <= reg_op_b[63:32];
                    4'h6: S_AXI_RDATA <= reg_res_y[31:0];
                    4'h7: S_AXI_RDATA <= reg_res_y[63:32];
                    4'h8: S_AXI_RDATA <= alu_acc_reg[31:0];
                    4'h9: S_AXI_RDATA <= alu_acc_reg[63:32];
                    default: S_AXI_RDATA <= 32'hDEAD_BEEF;
                endcase
            end else if (S_AXI_RVALID && S_AXI_RREADY) begin
                S_AXI_RVALID <= 1'b0;
            end
        end
    end
endmodule
