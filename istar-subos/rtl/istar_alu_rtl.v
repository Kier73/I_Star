// ============================================================================
// istar_alu_rtl.v — Synthesizable 7-bit I* Non-Abelian Sub-OS Logic Core
// Canonical Table SHA-256: 90e3d2062e8bed34f9b32c707e441c18a86d996e246a71238041dc9095a8183f
// ============================================================================
`timescale 1ns/1ps

module istar_alu_core (
    input  wire       clk,
    input  wire       rst_n,
    input  wire       valid_in,
    input  wire [2:0] opcode,
    input  wire [6:0] op_a,
    input  wire [6:0] op_b,
    output reg        valid_out,
    output reg  [6:0] result,
    output reg  [6:0] holonomy_reg,
    output reg        trap_sticky,
    output reg  [7:0] undo_depth
);
    localparam [2:0] OP_MUL         = 3'd0;
    localparam [2:0] OP_INV         = 3'd1;
    localparam [2:0] OP_Z2_XOR      = 3'd2;
    localparam [2:0] OP_HOL_STEP    = 3'd3;
    localparam [2:0] OP_HOL_UNDO    = 3'd4;
    localparam [2:0] OP_HOL_COMMIT  = 3'd5;
    localparam [2:0] OP_HOL_RESET   = 3'd6;
    localparam [2:0] OP_BARR_STEP   = 3'd7;

    localparam [6:0] TRAP_MIN       = 7'd120;
    localparam [6:0] TRAP_INVALID   = 7'd121;
    localparam [6:0] TRAP_HOLONOMY  = 7'd122;
    localparam [6:0] TRAP_TX_ABORT  = 7'd125;

    reg [6:0] mul_rom [0:16383];
    reg [6:0] inv_rom [0:127];
    reg [6:0] undo_stack [0:255];

    initial begin
        $readmemh("istar_mul_rom.mem", mul_rom);
        $readmemh("istar_inv_rom.mem", inv_rom);
    end

    wire [6:0] undo_top_g   = (undo_depth > 8'd0) ? undo_stack[undo_depth - 8'd1] : 7'd0;
    wire [6:0] undo_top_inv = inv_rom[undo_top_g];

    reg [6:0] rom_a;
    reg [6:0] rom_b;
    always @(*) begin
        case (opcode)
            OP_MUL:       begin rom_a = op_a;         rom_b = op_b;         end
            OP_HOL_STEP:  begin rom_a = op_a;         rom_b = holonomy_reg; end
            OP_HOL_UNDO:  begin rom_a = undo_top_inv; rom_b = holonomy_reg; end
            OP_BARR_STEP: begin rom_a = holonomy_reg; rom_b = op_b[0] ? op_a : 7'd0; end
            default:      begin rom_a = op_a;         rom_b = op_b;         end
        endcase
    end

    wire [13:0] mul_addr = {rom_a, rom_b};
    wire [6:0]  mul_val  = mul_rom[mul_addr];
    wire [6:0]  inv_val  = inv_rom[op_a];

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_out    <= 1'b0;
            result       <= 7'd0;
            holonomy_reg <= 7'd0;
            trap_sticky  <= 1'b0;
            undo_depth   <= 8'd0;
        end else begin
            valid_out <= valid_in;
            if (valid_in) begin
                case (opcode)
                    OP_MUL: begin
                        result <= mul_val;
                        if (mul_val >= TRAP_MIN) trap_sticky <= 1'b1;
                    end
                    OP_INV: begin
                        result <= inv_val;
                        if (inv_val >= TRAP_MIN) trap_sticky <= 1'b1;
                    end
                    OP_Z2_XOR: begin
                        if ((op_a <= 7'd1) && (op_b <= 7'd1)) begin
                            result <= {6'd0, op_a[0] ^ op_b[0]};
                        end else begin
                            result      <= TRAP_INVALID;
                            trap_sticky <= 1'b1;
                        end
                    end
                    OP_HOL_STEP: begin
                        if (trap_sticky || (op_a >= TRAP_MIN) || (holonomy_reg >= TRAP_MIN)) begin
                            result      <= (op_a >= TRAP_MIN) ? op_a : holonomy_reg;
                            trap_sticky <= 1'b1;
                        end else if (undo_depth == 8'd255) begin
                            result      <= TRAP_TX_ABORT;
                            trap_sticky <= 1'b1;
                        end else begin
                            holonomy_reg           <= mul_val;
                            result                 <= mul_val;
                            undo_stack[undo_depth] <= op_a;
                            undo_depth             <= undo_depth + 8'd1;
                        end
                    end
                    OP_HOL_UNDO: begin
                        if (undo_depth > 8'd0) begin
                            holonomy_reg <= mul_val;
                            result       <= mul_val;
                            undo_depth   <= undo_depth - 8'd1;
                        end else begin
                            result <= holonomy_reg;
                        end
                    end
                    OP_HOL_COMMIT: begin
                        if (!trap_sticky && (holonomy_reg == op_a) && (op_a < TRAP_MIN)) begin
                            result     <= 7'd0;
                            undo_depth <= 8'd0;
                        end else begin
                            result      <= TRAP_HOLONOMY;
                            trap_sticky <= 1'b1;
                        end
                    end
                    OP_HOL_RESET: begin
                        holonomy_reg <= 7'd0;
                        trap_sticky  <= 1'b0;
                        undo_depth   <= 8'd0;
                        result       <= 7'd0;
                    end
                    OP_BARR_STEP: begin
                        holonomy_reg <= mul_val;
                        result       <= mul_val;
                        if (mul_val >= TRAP_MIN) trap_sticky <= 1'b1;
                    end
                endcase
            end
        end
    end
endmodule
