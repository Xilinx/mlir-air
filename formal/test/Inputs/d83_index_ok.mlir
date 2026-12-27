// Decision D83 (from programming_examples/flash_attention/kernel_fusion_based): each row of a
// 2x2 herd takes its own broadcast channel, sent along the row. A get's index names a destination
// within broadcast_shape [1, 2]: row 1's get on @B1 at [0, tx] names its destination tx.
"builtin.module"() ({
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "B0"}> {broadcast_shape = [1 : index, 2 : index]} : () -> ()
  "air.channel"() <{channel_type = "npu_dma_stream", size = [1, 1], sym_name = "B1"}> {broadcast_shape = [1 : index, 2 : index]} : () -> ()
  "func.func"() <{function_type = (memref<4xi32>, memref<4xi32>) -> (), sym_name = "zero_index"}> ({
  ^bb0(%a: memref<4xi32>, %b: memref<4xi32>):
    %c1 = "arith.constant"() <{value = 1 : index}> : () -> index
    "air.launch"(%c1, %a, %b) <{operandSegmentSizes = array<i32: 0, 1, 2>}> ({
    ^bb0(%l0: index, %l1: index, %la: memref<4xi32>, %lb: memref<4xi32>):
      "air.segment"(%la, %lb) <{operandSegmentSizes = array<i32: 0, 0, 2>, sym_name = "seg"}> ({
      ^bb0(%sa: memref<4xi32>, %sb: memref<4xi32>):
        %z = "arith.constant"() <{value = 0 : index}> : () -> index
        %two = "arith.constant"() <{value = 2 : index}> : () -> index
        "air.channel.put"(%z, %z, %sa) <{chan_name = @B0, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32>) -> ()
        "air.channel.put"(%z, %z, %sb) <{chan_name = @B1, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0, 0>, static_src_offsets = array<i64>, static_src_sizes = array<i64>, static_src_strides = array<i64>}> : (index, index, memref<4xi32>) -> ()
        "air.herd"(%two, %two) <{operandSegmentSizes = array<i32: 0, 2, 0>, sym_name = "h"}> ({
        ^bb0(%tx: index, %ty: index, %sx: index, %sy: index):
          %hz = "arith.constant"() <{value = 0 : index}> : () -> index
          %buf = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<4xi32, 2>
          %row0 = "arith.cmpi"(%ty, %hz) <{predicate = 0 : i64}> : (index, index) -> i1
          "scf.if"(%row0) ({
            "air.channel.get"(%ty, %tx, %buf) <{chan_name = @B0, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
            "scf.yield"() : () -> ()
          }, {
            "air.channel.get"(%hz, %tx, %buf) <{chan_name = @B1, operandSegmentSizes = array<i32: 0, 2, 1, 0, 0, 0>, static_dst_offsets = array<i64>, static_dst_sizes = array<i64>, static_dst_strides = array<i64>}> : (index, index, memref<4xi32, 2>) -> ()
            "scf.yield"() : () -> ()
          }) : (i1) -> ()
          "memref.dealloc"(%buf) : (memref<4xi32, 2>) -> ()
          "air.herd_terminator"() : () -> ()
        }) : (index, index) -> ()
        "air.segment_terminator"() : () -> ()
      }) : (memref<4xi32>, memref<4xi32>) -> ()
      "air.launch_terminator"() : () -> ()
    }) : (index, memref<4xi32>, memref<4xi32>) -> ()
    "func.return"() : () -> ()
  }) : () -> ()
}) : () -> ()
