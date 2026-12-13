`timescale 1ns/1ps
module tb_istar_alu;
    reg        clk = 0;
    reg        rst_n = 0;
    reg        valid_in = 0;
    reg  [2:0] opcode = 0;
    reg  [6:0] op_a = 0;
    reg  [6:0] op_b = 0;
    wire       valid_out;
    wire [6:0] result;
    wire [6:0] holonomy_reg;
    wire       trap_sticky;
    wire [7:0] undo_depth;

    always #5 clk = ~clk;

    istar_alu_core dut (
        .clk(clk), .rst_n(rst_n), .valid_in(valid_in),
        .opcode(opcode), .op_a(op_a), .op_b(op_b),
        .valid_out(valid_out), .result(result),
        .holonomy_reg(holonomy_reg), .trap_sticky(trap_sticky),
        .undo_depth(undo_depth)
    );

    task exec_op(input [2:0] opc, input [6:0] a, input [6:0] b);
        begin
            @(negedge clk);
            opcode = opc; op_a = a; op_b = b; valid_in = 1'b1;
            @(posedge clk);
            #1;
            valid_in = 1'b0;
        end
    endtask

    integer errors = 0;
    initial begin
        #12 rst_n = 1'b1;
        exec_op(3'd0, 7'd89, 7'd91);
        if (result !== 7'd97) begin $display("FAIL mul(89,91)"); errors = errors + 1; end
        exec_op(3'd1, 7'd89, 7'd0);
        if (result !== 7'd98) begin $display("FAIL inv(89)"); errors = errors + 1; end
        exec_op(3'd0, 7'd89, 7'd98);
        if (result !== 7'd0) begin $display("FAIL 89*inv(89)"); errors = errors + 1; end
        exec_op(3'd2, 7'd1, 7'd1);
        if (result !== 7'd0 || trap_sticky !== 1'b0) begin $display("FAIL Z2_XOR"); errors = errors + 1; end
        exec_op(3'd3, 7'd89, 7'd0);
        exec_op(3'd3, 7'd91, 7'd0);
        if (holonomy_reg !== 7'd92 || undo_depth !== 8'd2) begin $display("FAIL HOL_STEP"); errors = errors + 1; end
        exec_op(3'd4, 7'd0, 7'd0);
        exec_op(3'd4, 7'd0, 7'd0);
        if (holonomy_reg !== 7'd0 || undo_depth !== 8'd0) begin $display("FAIL HOL_UNDO"); errors = errors + 1; end
        exec_op(3'd0, 7'd89, 7'd127);
        if (result !== 7'd127 || trap_sticky !== 1'b1) begin $display("FAIL TRAP_ABSORB"); errors = errors + 1; end
        if (errors == 0) $display("VERILOG_TB_PASS: ALL 5 HARDWARE CHECKS PASSED");
        else             $display("VERILOG_TB_FAIL: %0d errors", errors);
        $finish;
    end
endmodule
