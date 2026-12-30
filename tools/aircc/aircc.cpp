//===- aircc.cpp ------------------------------------------------*- C++ -*-===//
//
// Copyright (C) 2022, Xilinx Inc.
// Copyright (C) 2022-2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
//===----------------------------------------------------------------------===//
//
// This is the main entry point for the AIR compiler driver (aircc).
// It orchestrates the compilation flow for AIR MLIR programs targeting
// AIE/NPU devices.
//
// This is the native C++ aircc compiler driver with the following
// architecture:
//
// 1. Command-line argument parsing using LLVM CommandLine library
// 2. MLIR module loading and parsing
// 3. AIR transformation pipeline execution (in-process via PassManager)
// 4. AIR-to-AIE conversion
// 5. Invocation of aiecc (mlir-aie C++ compiler driver) for backend
//
//===----------------------------------------------------------------------===//

#include "air/Dialect/AIR/AIRDialect.h"
#include "air/Dialect/AIRRt/AIRRtDialect.h"
#include "air/InitAll.h"

#if AIR_ENABLE_AIE
#include "aie/Dialect/AIE/IR/AIEDialect.h"
#include "aie/Dialect/AIE/Transforms/AIEPasses.h"
#include "aie/Dialect/AIEVec/IR/AIEVecDialect.h"
#include "aie/Dialect/AIEX/IR/AIEXDialect.h"
#endif

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/InitAllPasses.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/FileUtilities.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/Process.h"
#include "llvm/Support/Program.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

using namespace llvm;
using namespace mlir;

//===----------------------------------------------------------------------===//
// Command Line Options
//===----------------------------------------------------------------------===//

static cl::OptionCategory airCompilerOptions("AIR Compiler Options");

static cl::opt<std::string> inputFilename(cl::Positional,
                                          cl::desc("<input AIR MLIR file>"),
                                          cl::Required,
                                          cl::cat(airCompilerOptions));

static cl::opt<std::string> outputFilename("o", cl::desc("Output filename"),
                                           cl::init(""),
                                           cl::cat(airCompilerOptions));

static cl::opt<std::string>
    instsFilename("i", cl::desc("Output insts file name (NPU only)"),
                  cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<std::string> tmpDir("tmpdir",
                                   cl::desc("Directory for temporary files"),
                                   cl::init("air_project"),
                                   cl::cat(airCompilerOptions));

static cl::opt<bool> verbose("verbose", cl::desc("Enable verbose output"),
                             cl::init(false), cl::cat(airCompilerOptions));

static cl::alias verboseShort("v", cl::desc("Alias for --verbose"),
                              cl::aliasopt(verbose),
                              cl::cat(airCompilerOptions));

static cl::opt<int>
    rowOffset("row-offset",
              cl::desc("Default row offset for generated segments"),
              cl::init(-1), cl::cat(airCompilerOptions));

static cl::opt<int>
    colOffset("col-offset",
              cl::desc("Default column offset for generated segments"),
              cl::init(-1), cl::cat(airCompilerOptions));

static cl::opt<int>
    numRows("num-rows",
            cl::desc("Default number of rows for generated segments"),
            cl::init(-1), cl::cat(airCompilerOptions));

static cl::opt<int>
    numCols("num-cols",
            cl::desc("Default number of columns for generated segments"),
            cl::init(-1), cl::cat(airCompilerOptions));

static cl::opt<unsigned>
    traceSize("trace-size",
              cl::desc("Create packet routed traces for cores and memtiles"),
              cl::init(0), cl::cat(airCompilerOptions));

static cl::list<std::string>
    traceTiles("trace-tiles", cl::CommaSeparated,
               cl::desc("With --trace-size, trace only these core tiles"),
               cl::value_desc("col:row,..."), cl::cat(airCompilerOptions));

static cl::opt<unsigned>
    traceOffset("trace-offset",
                cl::desc("Trace buffer offset appended to output"), cl::init(0),
                cl::cat(airCompilerOptions));

static cl::opt<bool> xbridge("xbridge", cl::desc("Link using xbridge"),
                             cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> noXbridge("no-xbridge", cl::desc("Link using peano"),
                               cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> xchesscc("xchesscc", cl::desc("Compile using xchesscc"),
                              cl::init(false), cl::cat(airCompilerOptions));

// On by default for AIE4 when aiecc has the lowering, which most vector code
// needs; --enable-aie4-vectorization=false turns it off.
static cl::opt<bool> enableAIE4Vectorization(
    "enable-aie4-vectorization",
    cl::desc("Run mlir-aie's Vector->AIEVec lowering for AIE4 targets "
             "(default on for npu3 when aiecc has it)"),
    cl::init(true), cl::cat(airCompilerOptions));

static cl::opt<bool> noXchesscc("no-xchesscc", cl::desc("Compile using peano"),
                                cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<std::string> peanoInstallDir(
    "peano",
    cl::desc("Root directory where peano compiler is installed. "
             "Falls back to PEANO_INSTALL_DIR env var if not specified."),
    cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<std::string>
    deviceName("device", cl::desc("Target NPU device (e.g. npu1, npu2)"),
               cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<std::string> target("target",
                                   cl::desc("Target backend: 'aie' or 'gpu'"),
                                   cl::init("aie"),
                                   cl::cat(airCompilerOptions));

static cl::opt<std::string>
    gpuArch("gpu-arch",
            cl::desc("GPU architecture for ROCDL target (e.g., gfx942)"),
            cl::init("gfx942"), cl::cat(airCompilerOptions));

static cl::opt<std::string>
    gpuRuntime("gpu-runtime",
               cl::desc("GPU runtime for ROCDL target (HIP or OpenCL)"),
               cl::init("HIP"), cl::cat(airCompilerOptions));

static cl::opt<bool>
    omitWhileTrueLoop("omit-while-true-loop",
                      cl::desc("Do not add while(true) loop around per-core "
                               "logic"),
                      cl::init(false), cl::cat(airCompilerOptions));

// Use ValueOptional so --omit-ping-pong-transform (no value) defaults to "all"
// matching Python argparse nargs="?" const="all" behavior.
static cl::opt<std::string> omitPingpong(
    "omit-ping-pong-transform",
    cl::desc("Omit ping-pong buffering (values: '', L1, L2, all). "
             "Using the flag without a value is equivalent to 'all'."),
    cl::init(""), cl::ValueOptional, cl::cat(airCompilerOptions));

static cl::opt<std::string>
    lowerLinalgToFunc("lower-linalg-to-func",
                      cl::desc("Lower linalg.generic to function calls with "
                               "given object file"),
                      cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<bool> deriveLibraryCall(
    "derive-library-call",
    cl::desc("With --lower-linalg-to-func, name the callee after the operation "
             "and its operand types instead of MLIR's "
             "\"op_has_no_registered_library_name\" placeholder. Requires the "
             "kernel object to export the derived name."),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> fuseSequentialLoops(
    "fuse-sequential-loops",
    cl::desc("After air-split-l2-memref, let loops that run one after the "
             "other and stream equal transfers between the same places share "
             "their channels (air-fuse-channels sequential-loops). For "
             "designs with several variants of one loop, of which one runs"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool>
    airLoopFusion("air-loop-fusion",
                  cl::desc("Add air-loop-fusion pass to the pipeline"),
                  cl::init(false), cl::cat(airCompilerOptions));

static cl::list<unsigned> runtimeLoopTilingSizes(
    "air-runtime-loop-tiling-sizes",
    cl::desc("Tiling factors for the shim DMA BD optimization pass "
             "(forwarded to air-opt-shim-dma-bds as shim-dma-tile-sizes). "
             "Omit to disable tiling; provide one or more values to enable."),
    cl::cat(airCompilerOptions));

static cl::opt<bool> omitAutoBroadcast(
    "omit-auto-broadcast",
    cl::desc("Omit air-broadcast-detection / specialize-dma-broadcast"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::list<std::string> channelMultiplexing(
    "air-channel-multiplexing",
    cl::desc("Memory spaces for air channel time-multiplexing"),
    cl::cat(airCompilerOptions));

static cl::opt<bool> useLockRaceConditionFix(
    "use-lock-race-condition-fix",
    cl::desc("Enable fix for lock race condition (inserts extra dummy BDs)"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> useLockRaceConditionFixV2(
    "use-lock-race-condition-fix-v2",
    cl::desc("Enable daisy-chained lock emission for shared L2 "
             "buffers with multi-writer + single-reader (or single-writer + "
             "multi-reader) sub-region patterns. Mutually exclusive with "
             "use-lock-race-condition-fix."),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> allowDeadlockProneRouting(
    "allow-deadlock-prone-routing",
    cl::desc("Pass aiecc --allow-deadlock-prone-routing: route flows the "
             "static check cannot prove drain, for designs whose transfer "
             "order rules the cycle out"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> ctrlPktConfigure(
    "ctrl-pkt-configure",
    cl::desc("Configure the devices of an npu2 full ELF by control packets "
             "(aiecc --load-pdi-to-ctrl-pkt, one control multicast across "
             "the device's columns) instead of PDI loads; the shim inputs "
             "become packet routes so the control packets can share their "
             "channels"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> useLockRaceConditionFixAuto(
    "use-lock-race-condition-fix-auto",
    cl::desc("Pick a lock race fix per shared L2 buffer: "
             "use-lock-race-condition-fix where each transfer has a channel of "
             "its own, the plain counted lock where a channel moves several, "
             "and use-lock-race-condition-fix-v2 only where the first does "
             "not fit the BD pool. On unless either of the other two is "
             "given."),
    cl::init(false), cl::cat(airCompilerOptions));

// When several DMA channels share one counted lock on a memtile buffer, which
// of them gets a slot depends on timing, so every buffer gets a lock race fix
// unless the user picks one for the whole design.
static bool lockRaceFixAutoEnabled() {
  if (useLockRaceConditionFixAuto.getNumOccurrences())
    return useLockRaceConditionFixAuto;
  return !useLockRaceConditionFix && !useLockRaceConditionFixV2;
}

static cl::opt<bool> unrollFeedLoops(
    "unroll-feed-loops",
    cl::desc("Unroll constant host loops that free feeds without awaiting "
             "them (frees at the end of each trip); in loops that stay, await "
             "a feed before its free."),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> mergeContiguousFeeds(
    "merge-contiguous-feeds",
    cl::desc("After constant host loops are unrolled, merge a channel's "
             "unawaited linear feeds that continue one another in host memory "
             "into one task."),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> directLowering(
    "direct-lowering",
    cl::desc("Lower the placed AIR module to the aie.device and its runtime "
             "sequence in one pass (air-to-aie-direct), where it supports the "
             "program; otherwise take the general path. Also enabled by "
             "AIR_DIRECT_LOWERING=1."),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> coalesceShimDma(
    "coalesce-shim-dma",
    cl::desc("Coalesce consecutive contiguous shim DMA transfers on the same "
             "channel (marked air.preserve_shim_dma_order) into a single wide "
             "transfer, reducing host-issued DMA task triplets. Opt-in: enable "
             "only for feeds verified numerically equivalent when coalesced."),
    cl::init(false), cl::cat(airCompilerOptions));

enum PlacedIrVerifyMode { PIV_off, PIV_warn, PIV_error };

static cl::opt<PlacedIrVerifyMode> placedIrVerifiers(
    "placed-ir-verifiers",
    cl::desc(
        "Run AIR verifier passes on the placed IR before lowering to AIE."),
    cl::values(clEnumValN(PIV_off, "off", "Skip the verifier passes."),
               clEnumValN(PIV_warn, "warn", "Run; warn on undecidable cases."),
               clEnumValN(PIV_error, "error",
                          "Run; error on undecidable cases.")),
    cl::init(PIV_error), cl::cat(airCompilerOptions));

enum OutputFormatKind { OF_xclbin, OF_txn, OF_elf, OF_pdi, OF_none };

static cl::opt<OutputFormatKind> outputFormat(
    "output-format", cl::desc("Output format for the generated binary"),
    cl::values(clEnumValN(OF_xclbin, "xclbin", "Generate xclbin"),
               clEnumValN(OF_txn, "txn", "Generate transaction binary"),
               clEnumValN(OF_elf, "elf",
                          "Generate full ELF (npu2 and later only)"),
               clEnumValN(OF_pdi, "pdi",
                          "Generate PDI binary alongside NPU instruction "
                          "sequence (for alternative runtimes)"),
               clEnumValN(OF_none, "none", "Compile-only, no binary output")),
    cl::init(OF_xclbin), cl::cat(airCompilerOptions));

// Emit a C++ TXN builder alongside the usual artifacts. A runtime-valued
// access pattern (e.g. a KV readback whose extent is the context length) leaves
// a scalar in the runtime sequence, and a frozen insts.bin cannot represent it:
// the stream has to be assembled at dispatch. aie-translate --aie-npu-to-cpp
// emits exactly that builder, but nothing in the AIR flow reached it.
static cl::opt<bool>
    emitTxnCpp("emit-txn-cpp",
               cl::desc("Also emit a C++ TXN builder (<output>.txn.h) that "
                        "assembles the instruction stream at runtime from the "
                        "runtime sequence's scalar arguments"),
               cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<std::string> kernelName("xclbin-kernel-name",
                                       cl::desc("Kernel name in xclbin file"),
                                       cl::init(""),
                                       cl::cat(airCompilerOptions));

static cl::opt<std::string>
    instanceName("xclbin-instance-name",
                 cl::desc("Instance name in xclbin metadata"), cl::init(""),
                 cl::cat(airCompilerOptions));

static cl::opt<std::string> kernelId("xclbin-kernel-id",
                                     cl::desc("Kernel id in xclbin file"),
                                     cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<std::string>
    xclbinInput("xclbin-input",
                cl::desc("Generate kernel into existing xclbin file"),
                cl::init(""), cl::cat(airCompilerOptions));

static cl::opt<std::string>
    elfName("elf-name",
            cl::desc("Output filename for full ELF (--output-format=elf)"),
            cl::init("aie.elf"), cl::cat(airCompilerOptions));

static cl::opt<std::string>
    pdiName("pdi-name",
            cl::desc("Output filename for PDI binary (--output-format=pdi)"),
            cl::init("aie.pdi"), cl::cat(airCompilerOptions));

static cl::opt<bool>
    debugIr("debug-ir",
            cl::desc("Emit IR after each pass to <tmpdir>/debug_ir/"),
            cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool> verifyEach(
    "verify-each",
    cl::desc("Verify the IR after every pass rather than once after each "
             "pass pipeline"),
    cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<bool>
    bf16Emulation("bf16-emulation",
                  cl::desc("Emulate f32 vector arithmetic using bf16"),
                  cl::init(false), cl::cat(airCompilerOptions));

static cl::opt<unsigned> stackSize(
    "stack-size",
    cl::desc("Stack size in bytes per AIE core (default: 2048). Increase when "
             "kernels have deep call chains (e.g., scalar fdiv)."),
    cl::init(2048u), cl::cat(airCompilerOptions));

static cl::opt<std::string> deviceCache(
    "device-cache", cl::value_desc("dir"),
    cl::desc("Pass <dir> to aiecc's --device-cache: reuse compiled cores and "
             "linker commands across builds (Peano only)"),
    cl::init(""), cl::cat(airCompilerOptions));

// Arguments for the Peano `opt` and `llc` that compile the cores, handed to
// aiecc's -Xopt and -Xllc: one argument per occurrence, never split at commas.
static cl::list<std::string>
    xoptArgs("Xopt", cl::value_desc("arg"),
             cl::desc("Pass <arg> to aiecc's -Xopt (Peano opt)"),
             cl::cat(airCompilerOptions));
static cl::list<std::string>
    xllcArgs("Xllc", cl::value_desc("arg"),
             cl::desc("Pass <arg> to aiecc's -Xllc (Peano llc)"),
             cl::cat(airCompilerOptions));

//===----------------------------------------------------------------------===//
// Debug IR Support
//===----------------------------------------------------------------------===//

static unsigned passCounter = 0;
static std::string debugIrDir;

/// Represents one entry in the pass log.
struct PassLogEntry {
  unsigned index;
  std::string passName;
  std::string outputFile;
  bool isCheckpoint = false;
  std::string equivalentFile; // For checkpoints
};

static std::vector<PassLogEntry> passLog;

/// Extract a short name from a pass string for filename use.
/// Examples:
///   "canonicalize" -> "canonicalize"
///   "air-to-aie{emit-while-loop=true...}" -> "air-to-aie"
///   "func.func(air-renumber-dma)" -> "func.func_air-renumber-dma"
static std::string getPassShortName(StringRef passStr) {
  // Remove arguments in braces
  std::string name = passStr.split('{').first.str();
  // Replace parentheses with underscores for nested passes
  for (char &c : name) {
    if (c == '(')
      c = '_';
    else if (c == ')')
      c = '\0'; // will be trimmed
  }
  // Trim trailing nulls/underscores
  while (!name.empty() && (name.back() == '\0' || name.back() == '_'))
    name.pop_back();
  return name;
}

/// Split a pass pipeline string into individual passes.
/// Handles nested parentheses and braces:
///   "pass1,pass2{opt=val},func.func(nested-pass)"
///   -> ["pass1", "pass2{opt=val}", "func.func(nested-pass)"]
static std::vector<std::string> splitPipelineToPasses(StringRef pipeline) {
  // Remove builtin.module() wrapper if present
  StringRef inner = pipeline;
  if (inner.starts_with("builtin.module(") && inner.ends_with(")"))
    inner = inner.drop_front(15).drop_back(1);

  std::vector<std::string> passes;
  std::string current;
  int depth = 0;

  for (char c : inner) {
    if (c == '(' || c == '{') {
      ++depth;
      current += c;
    } else if (c == ')' || c == '}') {
      --depth;
      current += c;
    } else if (c == ',' && depth == 0) {
      // Top-level comma — end of current pass
      StringRef trimmed = StringRef(current).trim();
      if (!trimmed.empty())
        passes.push_back(trimmed.str());
      current.clear();
    } else {
      current += c;
    }
  }

  // Don't forget the last pass
  StringRef trimmed = StringRef(current).trim();
  if (!trimmed.empty())
    passes.push_back(trimmed.str());

  return passes;
}

/// Save IR to file after a pass (in debug mode).
static void saveDebugIr(ModuleOp moduleOp, StringRef passName) {
  if (debugIrDir.empty())
    return;

  ++passCounter;
  std::string shortName = getPassShortName(passName);
  SmallString<256> irFile(debugIrDir);
  char counterBuf[8];
  snprintf(counterBuf, sizeof(counterBuf), "%03u", passCounter);
  std::string filename =
      "pass_" + std::string(counterBuf) + "_after_" + shortName + ".mlir";
  // Sanitize any remaining special characters
  for (char &c : filename) {
    if (c == '{' || c == '}' || c == '(' || c == ')' || c == ' ' || c == '=' ||
        c == ',')
      c = '_';
  }
  sys::path::append(irFile, filename);

  std::error_code ec;
  raw_fd_ostream os(irFile, ec);
  if (!ec) {
    moduleOp.print(os);
  }

  if (verbose) {
    llvm::outs() << "[PASS " << format("%03u", passCounter) << "] " << passName
                 << "\n";
  }

  // Record in pass log
  PassLogEntry entry;
  entry.index = passCounter;
  entry.passName = passName.str();
  entry.outputFile = irFile.str().str();
  passLog.push_back(entry);
}

/// Add a checkpoint marker to the pass log.
static void addCheckpoint(StringRef name, StringRef equivalentFile) {
  PassLogEntry entry;
  entry.index = 0;
  entry.passName = name.str();
  entry.isCheckpoint = true;
  entry.equivalentFile = equivalentFile.str();
  if (!passLog.empty())
    entry.outputFile = passLog.back().outputFile;
  passLog.push_back(entry);
}

/// Write the pass log to a file.
static void dumpPassLog() {
  if (debugIrDir.empty())
    return;

  SmallString<256> logFile(debugIrDir);
  sys::path::append(logFile, "pass.log");

  std::error_code ec;
  raw_fd_ostream os(logFile, ec);
  if (ec)
    return;

  os << "# MLIR-AIR Compilation Pass Log\n";
  os << "# Generated by aircc (C++)\n";
  os << "#\n";
  os << "# Each pass_XXX_after_*.mlir file shows the IR AFTER that pass.\n";
  os << "# CHECKPOINT markers indicate standard output file equivalents.\n";
  os << "#\n\n";

  for (const auto &entry : passLog) {
    if (entry.isCheckpoint) {
      os << "\n";
      for (int i = 0; i < 70; ++i)
        os << "=";
      os << "\n";
      os << "CHECKPOINT: " << entry.passName << "\n";
      os << "  This is equivalent to: " << entry.equivalentFile << "\n";
      os << "  Debug IR file: " << entry.outputFile << "\n";
      for (int i = 0; i < 70; ++i)
        os << "=";
      os << "\n\n";
    } else {
      os << "[PASS " << format("%03u", entry.index) << "] " << entry.passName
         << "\n";
      if (!entry.outputFile.empty())
        os << "  -> Output: " << entry.outputFile << "\n";
    }
  }
}

//===----------------------------------------------------------------------===//
// Helper Functions
//===----------------------------------------------------------------------===//

// Forward declarations
static LogicalResult saveModule(ModuleOp moduleOp, StringRef path);

/// Execute a command and return success/failure.
static LogicalResult runCommand(ArrayRef<std::string> command) {
  if (verbose) {
    for (const auto &arg : command) {
      llvm::outs() << arg << " ";
    }
    llvm::outs() << "\n";
  }

  // Build argument list as StringRef vector
  std::vector<StringRef> args;
  for (const auto &arg : command) {
    args.push_back(arg);
  }

  std::string errMsg;
  auto program = sys::findProgramByName(command[0]);
  if (!program) {
    llvm::errs() << "Error: could not find program: " << command[0] << "\n";
    return failure();
  }

  int result = sys::ExecuteAndWait(*program, args,
                                   /*Env=*/std::nullopt,
                                   /*Redirects=*/{},
                                   /*secondsToWait=*/0,
                                   /*memoryLimit=*/0, &errMsg);
  if (result != 0) {
    llvm::errs() << "Error running command: " << command[0];
    if (!errMsg.empty())
      llvm::errs() << " (" << errMsg << ")";
    llvm::errs() << "\n";
    return failure();
  }
  return success();
}

/// Execute a command and capture stdout.
static LogicalResult runCommandCaptureOutput(ArrayRef<std::string> command,
                                             std::string &output) {
  // Create temp file for stdout
  SmallString<128> tempFile;
  std::error_code ec = sys::fs::createTemporaryFile("aircc", "out", tempFile);
  if (ec) {
    llvm::errs() << "Error creating temp file: " << ec.message() << "\n";
    return failure();
  }

  // Build args
  std::vector<StringRef> args;
  for (const auto &arg : command) {
    args.push_back(arg);
  }

  auto program = sys::findProgramByName(command[0]);
  if (!program) {
    llvm::errs() << "Error: could not find program: " << command[0] << "\n";
    return failure();
  }

  // Also capture stderr to a temp file for diagnostics on failure
  SmallString<128> stderrFile;
  ec = sys::fs::createTemporaryFile("aircc", "err", stderrFile);
  if (ec) {
    llvm::errs() << "Error creating stderr temp file: " << ec.message() << "\n";
    return failure();
  }

  std::optional<StringRef> redirects[] = {/*stdin=*/std::nullopt,
                                          /*stdout=*/StringRef(tempFile),
                                          /*stderr=*/StringRef(stderrFile)};

  std::string errMsg;
  int result = sys::ExecuteAndWait(*program, args,
                                   /*Env=*/std::nullopt, redirects,
                                   /*secondsToWait=*/0,
                                   /*memoryLimit=*/0, &errMsg);

  // Read the captured stdout
  auto bufOrErr = MemoryBuffer::getFile(tempFile);
  if (bufOrErr) {
    output = (*bufOrErr)->getBuffer().str();
  }

  if (result != 0) {
    llvm::errs() << "Error running command: " << command[0] << "\n";
    // Print captured stderr on failure for diagnostics
    auto stderrBuf = MemoryBuffer::getFile(stderrFile);
    if (stderrBuf && !(*stderrBuf)->getBuffer().empty()) {
      llvm::errs() << (*stderrBuf)->getBuffer();
    }
  }

  // Clean up temp files
  sys::fs::remove(tempFile);
  sys::fs::remove(stderrFile);

  if (result != 0) {
    return failure();
  }
  return success();
}

/// Whether this aiecc takes --enable-aie4-vectorization. mlir-aie added the
/// option together with the lowering it turns on, so the aiecc's own --help
/// tells whether the lowering is there.
static bool aieccHasAIE4Vectorization(StringRef aiecc) {
  std::string help;
  if (failed(runCommandCaptureOutput({aiecc.str(), "--help"}, help)))
    return false;
  return StringRef(help).contains("--enable-aie4-vectorization");
}

/// Run a single pass (wrapped in builtin.module) and save debug IR.
static LogicalResult runSinglePass(StringRef passStr, ModuleOp moduleOp) {
  MLIRContext *ctx = moduleOp.getContext();
  std::string fullPipeline = "builtin.module(" + passStr.str() + ")";

  auto parsedPm = parsePassPipeline(fullPipeline);
  if (failed(parsedPm)) {
    llvm::errs() << "Error: failed to parse pass: " << passStr << "\n";
    return failure();
  }

  PassManager pm(ctx);
  pm.enableVerifier(true);
  static_cast<OpPassManager &>(pm) = std::move(*parsedPm);

  if (failed(pm.run(moduleOp))) {
    llvm::errs() << "Error: pass failed: " << passStr << "\n";
    return failure();
  }

  saveDebugIr(moduleOp, passStr);
  return success();
}

/// Run an MLIR pass pipeline string on a module.
/// The pipeline should be in the form "builtin.module(pass1,pass2,...)".
///
/// In debug mode (--debug-ir), splits the pipeline into individual passes
/// and saves IR after each one.
/// This produces files like pass_001_after_air-dependency.mlir,
/// pass_002_after_air-dma-to-channel.mlir, etc.
static LogicalResult runPassPipeline(StringRef pipeline, ModuleOp moduleOp) {
  MLIRContext *ctx = moduleOp.getContext();

  if (debugIr) {
    // Split the pipeline and run each pass individually, saving IR after each.
    auto passes = splitPipelineToPasses(pipeline);

    if (verbose) {
      llvm::outs() << "[DEBUG] Splitting pipeline into " << passes.size()
                   << " individual passes\n";
    }

    // Save initial IR before first pipeline (only once)
    if (passCounter == 0 && !debugIrDir.empty()) {
      SmallString<256> initFile(debugIrDir);
      sys::path::append(initFile, "pass_000_initial_input.mlir");
      if (failed(saveModule(moduleOp, initFile)))
        return failure();

      PassLogEntry entry;
      entry.index = 0;
      entry.passName = "[Initial IR before passes]";
      entry.outputFile = initFile.str().str();
      passLog.push_back(entry);

      if (verbose)
        llvm::outs() << "[PASS 000] Saved initial IR\n";
    }

    for (const auto &singlePass : passes) {
      if (failed(runSinglePass(singlePass, moduleOp)))
        return failure();
    }

    // Write the pass log after each pipeline
    dumpPassLog();
    return success();
  }

  // Non-debug mode: run the whole pipeline at once
  auto parsedPm = parsePassPipeline(pipeline);
  if (failed(parsedPm)) {
    llvm::errs() << "Error: failed to parse pass pipeline: " << pipeline
                 << "\n";
    return failure();
  }

  PassManager pm(ctx);
  pm.enableVerifier(verifyEach);
  static_cast<OpPassManager &>(pm) = std::move(*parsedPm);

  if (verbose) {
    std::string pipelineStr;
    raw_string_ostream pipelineOS(pipelineStr);
    pm.printAsTextualPipeline(pipelineOS);
    llvm::outs() << "Running pipeline: " << pipelineStr << "\n";
  }

  if (failed(pm.run(moduleOp))) {
    llvm::errs() << "Error: pass pipeline failed: " << pipeline << "\n";
    return failure();
  }
  // Without --verify-each, check the result once per pipeline; rerun with
  // --verify-each to find the pass that broke it.
  if (!verifyEach && failed(verify(moduleOp))) {
    llvm::errs() << "Error: invalid IR after pass pipeline: " << pipeline
                 << "\n";
    return failure();
  }

  return success();
}

/// Save a module's IR to a file.
static LogicalResult saveModule(ModuleOp moduleOp, StringRef path) {
  std::error_code ec;
  raw_fd_ostream os(path, ec);
  if (ec) {
    llvm::errs() << "Error writing module to " << path << ": " << ec.message()
                 << "\n";
    return failure();
  }
  moduleOp.print(os);
  return success();
}

/// What a host needs besides the binary to run a sequence that patches
/// descriptors at run time: the control-packet table it passes as the
/// sequence's last argument, and, for each core scratchpad parameter, the
/// sequence argument it is written from (arg, scale, addend).
static LogicalResult writeHostSidecars(ModuleOp moduleOp) {
  SmallString<256> dir(tmpDir);
  sys::path::append(dir, "host");
  auto write =
      [&](StringRef name,
          llvm::function_ref<void(raw_ostream &)> body) -> LogicalResult {
    sys::fs::create_directories(dir);
    SmallString<256> path(dir);
    sys::path::append(path, name);
    std::error_code ec;
    raw_fd_ostream os(path, ec);
    if (ec) {
      llvm::errs() << "Error writing " << path << ": " << ec.message() << "\n";
      return failure();
    }
    body(os);
    return success();
  };
  // A rebuild into the same directory must not leave a previous build's files.
  for (StringRef name :
       {"air_ctrl_table.bin", "air_ctrl_bounds.txt", "air_params.txt"}) {
    SmallString<256> path(dir);
    sys::path::append(path, name);
    sys::fs::remove(path);
  }
  if (auto table =
          moduleOp->getAttrOfType<DenseI32ArrayAttr>("air.ctrl_table")) {
    if (failed(write("air_ctrl_table.bin", [&](raw_ostream &os) {
          for (int32_t w : table.asArrayRef())
            os.write(reinterpret_cast<const char *>(&w), sizeof(w));
        })))
      return failure();
  }
  // Per runtime size the host keeps in range: arg, scale, addend, and the
  // most it may be.
  if (auto bounds =
          moduleOp->getAttrOfType<DenseI64ArrayAttr>("air.ctrl_bounds")) {
    if (failed(write("air_ctrl_bounds.txt", [&](raw_ostream &os) {
          ArrayRef<int64_t> b = bounds.asArrayRef();
          for (size_t i = 0; i + 3 < b.size(); i += 4)
            os << b[i] << " " << b[i + 1] << " " << b[i + 2] << " " << b[i + 3]
               << "\n";
        })))
      return failure();
  }
  std::string params;
  moduleOp.walk([&](xilinx::AIEX::ScratchpadParameterOp p) {
    if (auto src = p->getAttrOfType<DenseI64ArrayAttr>("air.source"))
      params += p.getSymName().str() + " " + std::to_string(src[0]) + " " +
                std::to_string(src[1]) + " " + std::to_string(src[2]) + "\n";
  });
  if (!params.empty() &&
      failed(write("air_params.txt", [&](raw_ostream &os) { os << params; })))
    return failure();
  return success();
}

//===----------------------------------------------------------------------===//
// GPU Compilation Pipeline
//===----------------------------------------------------------------------===//

// Emit the C++ TXN builder from the per-sequence module aiecc itself lowered.
//
// Re-running the npu-dialect passes on a copy looks equivalent and is not: by
// the time aiecc reaches that lowering it has also assigned lock ids, buffer
// descriptor ids, tile controller ids and buffer addresses, and the DMA
// lowering reads all of them. A shortcut pipeline silently drops, among other
// things, the controller-id mask write that tags a transfer's completion token
// -- so every TCT wait in the emitted stream waits for a token that never
// matches. Ask aiecc for the module it actually translated instead.
static LogicalResult emitTxnCppBuilder(StringRef seqFile,
                                       StringRef headerFile) {
  auto aieTranslate = sys::findProgramByName("aie-translate");
  if (!aieTranslate) {
    llvm::errs() << "Error: --emit-txn-cpp needs aie-translate on PATH\n";
    return failure();
  }
  std::string out;
  if (failed(runCommandCaptureOutput(
          {*aieTranslate, "--aie-npu-to-cpp", seqFile.str()}, out)))
    return failure();
  std::error_code ec;
  llvm::raw_fd_ostream os(headerFile, ec);
  if (ec) {
    llvm::errs() << "Error: cannot write " << headerFile << ": " << ec.message()
                 << "\n";
    return failure();
  }
  os << out;
  os.close();
  if (verbose)
    llvm::outs() << "TXN builder written to: " << headerFile << "\n";
  return success();
}

// The per-sequence modules aiecc emitted for this run. The artifact name is
// templated on the sequence key, so the file lands next to aiecc's other --get
// outputs rather than at a name aircc chose. Directory iteration order is not
// stable, so sort: which sequence the builder is emitted for must not vary
// between two runs of the same compile.
static void collectNpuSeqFiles(StringRef dir,
                               SmallVectorImpl<std::string> &out) {
  std::error_code ec;
  size_t first = out.size();
  for (sys::fs::directory_iterator it(dir, ec), e; it != e && !ec;
       it.increment(ec)) {
    StringRef name = sys::path::filename(it->path());
    if (name.starts_with("npu_seq_") && name.ends_with(".mlir"))
      out.push_back(it->path());
  }
  std::sort(out.begin() + first, out.end());
}

static LogicalResult runGpuCompilation() {
  SmallString<256> baseName(sys::path::stem(inputFilename));

  // Find tools
  auto airOpt = sys::findProgramByName("air-opt");
  auto mlirOpt = sys::findProgramByName("mlir-opt");

  if (!airOpt) {
    llvm::errs() << "Error: could not find air-opt in PATH\n";
    return failure();
  }
  if (!mlirOpt) {
    llvm::errs() << "Error: could not find mlir-opt in PATH\n";
    return failure();
  }

  if (verbose) {
    llvm::outs() << "GPU compilation for " << inputFilename << "\n";
    llvm::outs() << "  Architecture: " << gpuArch << "\n";
    llvm::outs() << "  Runtime: " << gpuRuntime << "\n";
    llvm::outs() << "  Tmpdir: " << tmpDir << "\n";
  }

  // Step 1: AIR to ROCDL
  SmallString<256> step1(tmpDir);
  sys::path::append(step1, baseName + "_step1_rocdl.mlir");
  if (failed(runCommand(
          {*airOpt, inputFilename, "-air-to-rocdl", "-o", step1.str().str()})))
    return failure();

  // Step 2: GPU Kernel Outlining (AIR-specific)
  SmallString<256> step2(tmpDir);
  sys::path::append(step2, baseName + "_step2_outlined.mlir");
  if (failed(runCommand({*airOpt, step1.str().str(), "-air-gpu-outlining", "-o",
                         step2.str().str()})))
    return failure();

  // Step 3: LLVM Lowering + GPU kernel outlining
  SmallString<256> step3(tmpDir);
  sys::path::append(step3, baseName + "_step3_gpu.mlir");
  std::string step3Pipeline =
      "--pass-pipeline=builtin.module(func.func(lower-affine,"
      "convert-linalg-to-loops,convert-scf-to-cf),gpu-kernel-outlining)";
  if (failed(runCommand({*mlirOpt, step2.str().str(), step3Pipeline, "-o",
                         step3.str().str()})))
    return failure();

  // Step 4: ROCDL Binary Generation
  std::string gpu4Pipeline =
      std::string("--pass-pipeline=builtin.module(") +
      "rocdl-attach-target{chip=" + gpuArch.getValue() + " O=3}," +
      "gpu.module(convert-gpu-to-rocdl{chipset=" + gpuArch.getValue() +
      " runtime=" + gpuRuntime.getValue() + "},reconcile-unrealized-casts)," +
      "gpu-module-to-binary," + "func.func(gpu-async-region)," +
      "gpu-to-llvm," + "convert-to-llvm," + "reconcile-unrealized-casts)";

  std::string finalOutput;
  if (!outputFilename.empty()) {
    finalOutput = outputFilename;
  } else {
    SmallString<256> tmp(tmpDir);
    sys::path::append(tmp, baseName + "_final.mlir");
    finalOutput = tmp.str().str();
  }

  if (failed(runCommand(
          {*mlirOpt, step3.str().str(), gpu4Pipeline, "-o", finalOutput})))
    return failure();

  if (verbose)
    llvm::outs() << "GPU compilation complete! Output: " << finalOutput << "\n";

  // Print to stdout if no output file specified (matches Python behavior)
  if (outputFilename.empty()) {
    auto bufOrErr = MemoryBuffer::getFile(finalOutput);
    if (bufOrErr)
      llvm::outs() << (*bufOrErr)->getBuffer();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// AIE Compilation Pipeline (Core)
//===----------------------------------------------------------------------===//

/// Build the AIR optimization pass pipeline string.
// canonicalize with unused channel declarations erased by one walk per symbol
// table (air-erase-unused-channels) instead of one walk per channel (the
// FoldUnusedChannel pattern). Both erase the same declarations.
#define AIR_CANONICALIZE                                                       \
  "canonicalize{disable-patterns=FoldUnusedChannel},air-erase-unused-channels"

static std::string buildOptimizationPipeline(int resolvedNumCols) {
  std::string pipeline;
  raw_string_ostream os(pipeline);

  os << "air-dependency";
  // Second half of air-annotate-packet-ids: now that air-dependency has wrapped
  // each computation in an air.execute, write the routing header of every put
  // that names a `dest` INTO the region that produced the payload. Emitting it
  // in the early slot would make it an air.execute of its own, and the lock
  // placer brackets those one at a time -- the buffer would reach the DMA
  // before the header existed, and the consumer lock would be signalled twice
  // per production. Allocation already happened; this run reads those ids back.
  os << ",air-annotate-packet-ids{assign=true}";
  os << ",air-hoist-dma-in-accum-pattern";

  if (!omitAutoBroadcast) {
    os << ",air-broadcast-detection,air-specialize-dma-broadcast";
  }

  os << ",air-dma-to-channel," AIR_CANONICALIZE ",cse";
  os << ",air-dependency-canonicalize," AIR_CANONICALIZE ",cse";
  os << ",air-isolate-async-dma-loop-nests{scope=launch}," AIR_CANONICALIZE
        ",cse";

  // Channel multiplexing
  if (!channelMultiplexing.empty()) {
    os << ",air-fuse-channels{aggressive-mode=";
    for (size_t i = 0; i < channelMultiplexing.size(); ++i) {
      if (i > 0)
        os << ",";
      os << channelMultiplexing[i];
    }
    os << "}";
  } else {
    os << ",air-fuse-channels";
  }

  os << "," AIR_CANONICALIZE ",cse";

  // L2 splitting (skip for npu_1col)
  if (deviceName.getValue().find("npu_1col") == std::string::npos) {
    // Per-direction launch-arg channel cap. The split pass may multiply the
    // number of launch-scope (L3-touching) channel endpoints; the AIE shim
    // budget is (num_cols * 2) per direction (2 MM2S + 2 S2MM per shim col).
    // resolvedNumCols already encodes per-device defaults; a non-positive
    // value disables the cap (legacy behavior).
    unsigned cap = resolvedNumCols > 0 ? unsigned(resolvedNumCols) * 2 : 0;
    os << ",air-split-l2-memref{"
       << "max-launch-channels-mm2s=" << cap << " "
       << "max-launch-channels-s2mm=" << cap << "}"
       << "," AIR_CANONICALIZE ",cse";
    os << ",air-isolate-async-dma-loop-nests{scope=launch}," AIR_CANONICALIZE;
    if (fuseSequentialLoops)
      os << ",air-fuse-channels{sequential-loops=true}," AIR_CANONICALIZE
            ",cse";
  }

  // Loop fusion or alloc/dealloc optimization
  if (airLoopFusion) {
    os << ",air-loop-fusion";
  } else {
    os << ",func.func(air-fuse-alloc-dealloc)";
    os << ",air-shrink-memref-sizes-by-access";
  }

  // Ping-pong transform
  if (omitPingpong.getValue().empty() || omitPingpong.getValue() == "L1" ||
      omitPingpong.getValue() == "L2") {
    // Pass the device so the labeller can decline a candidate whose duplicated
    // L1 buffers would not fit the tile.
    std::string labelOpts = "device=" + deviceName.getValue();
    std::string ppOpts;
    if (omitPingpong.getValue() == "L1" || omitPingpong.getValue() == "L2") {
      labelOpts += " omit-memory-space=" + omitPingpong.getValue();
      ppOpts = "{omit-memory-space=" + omitPingpong.getValue() + "}";
    }
    std::string labelPass = "air-label-scf-for-to-ping-pong{" + labelOpts + "}";
    std::string ppPass = "air-ping-pong-transform" + ppOpts;
    os << "," << labelPass << "," << ppPass << "," AIR_CANONICALIZE ",cse";
  }

  // Linalg lowering
  if (!lowerLinalgToFunc.empty()) {
    os << ",air-linalg-to-func{link-with=" << lowerLinalgToFunc.getValue();
    if (deriveLibraryCall)
      os << " derive-library-call=true";
    os << "}";
  } else {
    os << ",func.func(convert-linalg-to-loops)";
  }

  os << ",air-opt-memtile-dma-bds{device=" << deviceName.getValue()
     << "}," AIR_CANONICALIZE;

  return pipeline;
}

/// Run the full AIE compilation pipeline.
static LogicalResult runAieCompilation() {
  SmallString<256> airMlirFilename(sys::path::filename(inputFilename));

  if (deviceName.getValue().find("npu") == std::string::npos) {
    llvm::errs() << "Error: --device must name an NPU device (e.g. npu1, "
                    "npu2), got '"
                 << deviceName.getValue() << "'\n";
    return failure();
  }

  // The device as mlir-aie names it, and whether its target model is an AIE4
  // one: an AIE4 device is whole-device only and takes the full-ELF flow.
  std::optional<xilinx::AIE::AIEDevice> aieDevice =
      xilinx::AIE::symbolizeAIEDevice(deviceName.getValue());
  bool isAIE4 =
      aieDevice && xilinx::AIE::getTargetModel(*aieDevice).getTargetArch() ==
                       xilinx::AIE::AIEArch::AIE4;

  // Resolve default device parameters (-1 means unset / use default).
  int resolvedNumCols = numCols;
  if (resolvedNumCols < 0) {
    if (deviceName.getValue().find("npu1") != std::string::npos)
      resolvedNumCols = 4;
    else if (deviceName.getValue() == "npu2_4col")
      resolvedNumCols = 4;
    else if (isAIE4)
      resolvedNumCols = xilinx::AIE::getTargetModel(*aieDevice).columns();
    else
      resolvedNumCols = 8;
  }

  int resolvedColOffset = colOffset >= 0 ? (int)colOffset : 0;

  int resolvedNumRows = numRows >= 0 ? (int)numRows : 6;
  int resolvedRowOffset = rowOffset >= 0 ? (int)rowOffset : 2;

  if (verbose) {
    llvm::outs() << "compiling " << inputFilename << " for "
                 << deviceName.getValue() << "\n";
  }

  // Validate output format: full ELF requires aiebu-asm aie2_config which
  // targets npu2/AIE2P and is not supported on npu1/Phoenix.
  //
  // An AIE4 device takes the full ELF only: it is the default there and other
  // formats are refused, except OF_none.
  if (outputFormat == OF_elf &&
      deviceName.getValue().find("npu1") != std::string::npos) {
    llvm::errs() << "Error: --output-format=elf is not supported for --device="
                 << deviceName.getValue()
                 << ". Use --output-format=xclbin (default) or "
                    "--output-format=pdi for npu1.\n";
    return failure();
  }
  if (isAIE4) {
    if (outputFormat == OF_xclbin) {
      // OF_xclbin is the default: promote it to ELF unless it was asked for.
      if (outputFormat.getNumOccurrences() == 0) {
        outputFormat.setValue(OF_elf);
        if (verbose)
          llvm::outs() << "Auto-selecting --output-format=elf for "
                       << deviceName.getValue()
                       << " (AIE4 supports only the full-ELF flow).\n";
      } else {
        llvm::errs() << "Error: output_format='xclbin' is not supported "
                        "for "
                     << deviceName.getValue()
                     << " target. AIE4 / npu3 only supports the full-ELF "
                        "flow (--output-format=elf).\n";
        return failure();
      }
    } else if (outputFormat == OF_txn || outputFormat == OF_pdi) {
      llvm::errs() << "Error: --output-format="
                   << (outputFormat == OF_txn ? "txn" : "pdi")
                   << " is not supported for --device=" << deviceName.getValue()
                   << ". AIE4 / npu3 only supports the full-ELF flow "
                      "(--output-format=elf).\n";
      return failure();
    }
  }

  // Setup debug IR directory
  if (debugIr) {
    SmallString<256> dir(tmpDir);
    sys::path::append(dir, "debug_ir");
    std::error_code ec = sys::fs::create_directories(dir);
    if (ec) {
      llvm::errs() << "Error creating debug_ir directory: " << ec.message()
                   << "\n";
      return failure();
    }
    debugIrDir = dir.str().str();
    if (verbose)
      llvm::outs() << "Debug mode enabled: saving IRs to " << debugIrDir
                   << "\n";
  }

  // Find aiecc
  auto aiecc = sys::findProgramByName("aiecc");
  if (!aiecc) {
    // Fallback for older mlir-aie
    aiecc = sys::findProgramByName("aiecc.py");
  }
  if (!aiecc) {
    llvm::errs() << "Error: could not find aiecc in PATH\n";
    return failure();
  }

  if (verbose)
    llvm::outs() << "Using aiecc from: " << *aiecc << "\n";

  // --- Set up MLIR context and parse input ---
  mlir::registerAllPasses();
  xilinx::air::registerAllPasses();
#if AIR_ENABLE_AIE
  // Required so we can invoke `aie-place-tiles` from the AIE-side pipeline
  // below — AIR emits aie.logical_tile<...>(...) for memtiles and shim
  // tiles, and aie-place-tiles resolves them to physical aie.tile ops.
  xilinx::AIE::registerAIEPasses();
#endif

  DialectRegistry registry;
  registerAllDialects(registry);
  xilinx::air::registerAllDialects(registry);
#if AIR_ENABLE_AIE
  registry.insert<xilinx::AIE::AIEDialect>();
  registry.insert<xilinx::AIEX::AIEXDialect>();
  // Front ends emit aievec ops into herds; air-opt registers the dialect too.
  registry.insert<xilinx::aievec::AIEVecDialect>();
#endif
  registerAllExtensions(registry);

  MLIRContext context;
  context.appendDialectRegistry(registry);

  // Parse input file
  OwningOpRef<ModuleOp> inputModule;
  {
    auto fileOrErr = MemoryBuffer::getFileOrSTDIN(inputFilename);
    if (auto err = fileOrErr.getError()) {
      llvm::errs() << "Error reading file " << inputFilename << ": "
                   << err.message() << "\n";
      return failure();
    }

    SourceMgr sourceMgr;
    sourceMgr.AddNewSourceBuffer(std::move(*fileOrErr), SMLoc());
    inputModule = parseSourceFile<ModuleOp>(sourceMgr, &context);
    if (!inputModule) {
      llvm::errs() << "Error parsing MLIR file: " << inputFilename << "\n";
      return failure();
    }
  }

  // Note: initial IR is saved by runPassPipeline() on first invocation
  // in debug mode.

  // --- Build and run the placement pipeline ---
  int traceColOffset = traceSize > 0 ? 1 : 0;

  std::string placementPipeline;
  {
    raw_string_ostream os(placementPipeline);
    os << "builtin.module(";
    // FIRST, before any other AIR pass sees the IR. A producer that re-sends
    // one resident buffer N times is written as an N-trip loop around a single
    // put; this collapses it and records N on the carrier air-to-aie reads.
    // It has to run here rather than next to air-to-aie:
    // air-opt-memtile-dma-bds erases such a loop (its body is one BD, so it
    // looks like a redundant wrapper), which would silently drop the re-sends.
    // Folding up front means every pass downstream sees exactly the IR it saw
    // when the count was written by hand.
    os << "air-annotate-refeed";
    // Same slot, same reason. Derives a demux channel's packet id count from
    // its fan-out shape and checks the ids against the ones its kernel stamps.
    // Header emission is deferred to a second run of this pass, inside the
    // optimization pipeline just after air-dependency -- see there.
    os << ",air-annotate-packet-ids{assign=true emit-headers=false}";
    os << ",air-rank-to-launch";
    os << ",air-insert-launch-around-herd{insert-segment=true}";
    os << ",func.func(air-lower-herd-parallel)";
    os << ",scf-forall-to-parallel";

    os << "," << buildOptimizationPipeline(resolvedNumCols);

    // Place herds
    os << ",air-place-herds{";
    os << "num-rows=" << resolvedNumRows;
    os << " num-cols=" << resolvedNumCols;
    os << " row-anchor=" << resolvedRowOffset;
    os << " col-anchor=" << (resolvedColOffset + traceColOffset);
    os << "}";
    // Preserve air.channel FIFO order across temporally-reused channels. Runs
    // after fusion+canonicalize so it adds direct op-to-op deps (which survive)
    // rather than loop-carried ordering deps (which canonicalize strips). No
    // canonicalize runs after this point in the pipeline. Host nests run
    // trip by trip first, so that the order it keeps is the final one.
    os << ",air-interleave-host-trips";
    os << ",air-enforce-channel-fifo-order";
    os << ",func.func(air-renumber-dma)";
    os << ")";
  }

  // Each stage transforms the module in place after the previous stage has
  // written its output; nothing reads an earlier stage's module afterwards.
  OwningOpRef<ModuleOp> placedModule = std::move(inputModule);

  SmallString<256> placedFile(tmpDir);
  sys::path::append(placedFile, "placed." + airMlirFilename);
  if (failed(runPassPipeline(placementPipeline, placedModule.get())))
    return failure();
  if (failed(saveModule(placedModule.get(), placedFile)))
    return failure();

  if (debugIr)
    addCheckpoint("AIR Placement Complete", "placed.air.mlir");

  // Split launch for non-tile-aligned DMA padding. No-op if no launch
  // has the air.actual_sizes attribute (set by air-wrap-func-with-parallel).
  if (failed(runPassPipeline("builtin.module(air-split-launch-for-padding{"
                             "pad-location=memtile})",
                             placedModule.get())))
    return failure();

  // Run AIR verifier passes on the placed IR, gated by --placed-ir-verifiers.
  // NOTE: air-annotate-packet-ids (placement pipeline above) fills in the
  // single-destination forwarding hops by propagating the demux's declared list
  // back up the chain -- those carry an unordered SET, so they are derivable.
  // The demux itself still declares its own packet_ids, because there the list
  // is ORDERED (air-to-aie routes destination i with packet_ids[i]) and that
  // order is not recoverable: the kernel's constants reveal only the set, and
  // harvesting them on llama yields [4,1,8] where the design needs [1,4,8],
  // which routes rope's packets to rms and hangs (device-confirmed on
  // llama-3b). Deriving it too needs an IR surface tying each id to its
  // destination. The remaining
  // disagreement between a channel's packet_ids and the ids its kernel stamps,
  // and a definitive finding is an error regardless of the strictness setting
  // (same rule the locality verifier uses for definitive races). When it cannot
  // prove either side it stays silent.
  if (placedIrVerifiers != PIV_off) {
    std::string strict = (placedIrVerifiers == PIV_error) ? "true" : "false";
    std::string pipeline =
        "builtin.module(air-verify-hierarchy-locality{strict=" + strict + "})";
    if (failed(runPassPipeline(pipeline, placedModule.get())))
      return failure();
  }

  // --- AIR to AIE conversion ---
  // After air-to-aie + air-merge-unrolled-devices the device contains
  // aie.logical_tile<...>(...) ops for memtiles and shim DMA tiles. We
  // intentionally do NOT resolve those LTOs here — the aieModule we save
  // (and pass to aiecc) is left with LTOs so aiecc's own placement
  // pipeline runs aie-place-tiles with the full objfifo/flow connectivity
  // visible. aie.* is written before the NPU stage takes over the same
  // module and runs its own place-tiles ahead of airrt-to-npu (which needs
  // physical shim cols).
  std::string airToAiePipeline;
  {
    raw_string_ostream os(airToAiePipeline);
    os << "builtin.module(";
    os << "air-to-aie{";
    os << "emit-while-loop=" << (omitWhileTrueLoop ? "false" : "true");
    os << " row-offset=" << resolvedRowOffset;
    os << " col-offset=" << resolvedColOffset;
    os << " device=" << deviceName.getValue();
    if (traceSize > 0)
      os << " insert-trace-packet-flow=true";
    if (traceSize > 0 && !traceTiles.empty())
      os << " trace-tiles=" << llvm::join(traceTiles, ",");
    os << " use-lock-race-condition-fix="
       << (useLockRaceConditionFix ? "true" : "false");
    os << " use-lock-race-condition-fix-v2="
       << (useLockRaceConditionFixV2 ? "true" : "false");
    os << " use-lock-race-condition-fix-auto="
       << (lockRaceFixAutoEnabled() ? "true" : "false");
    // The full-ELF output is a static TXN, which cannot hold a runtime herd
    // scalar; only there does AIRToAIE route one through a scratchpad
    // parameter instead of the RTP control-plane write.
    os << " output-elf=" << (outputFormat == OF_elf ? "true" : "false");
    if (stackSize.getNumOccurrences() > 0)
      os << " stack-size=" << stackSize.getValue();
    os << "}";
    os << ",air-merge-unrolled-devices";
#if AIR_ENABLE_AIE
    // AIR emits unhinted shim/memtile aie.logical_tile ops. Run
    // aie-place-tiles here so the saved aieModule already has physical
    // aie.tile ops; aiecc's runPlacementPipeline will see no logical
    // tiles and no-op via its hasLogicalTileOps guard.
    // merge-logical-tiles=false keeps the placer from collapsing AIR's
    // pre-aggregated logical tiles onto shared physical tiles.
    os << ",aie-place-tiles{merge-logical-tiles=false}";
#endif
    os << ")";
  }

  SmallString<256> npuFile(tmpDir);
  sys::path::append(npuFile, "npu." + airMlirFilename);
  bool directDone = false;
  // AIR_DIRECT_REPORT=<file>: append whether this call took the direct path,
  // or why not.
  auto reportDirect = [&](StringRef what) {
    const char *f = std::getenv("AIR_DIRECT_REPORT");
    if (!f)
      return;
    std::error_code ec;
    raw_fd_ostream os(f, ec, sys::fs::OF_Append | sys::fs::OF_Text);
    if (!ec)
      os << what << "\n";
  };
  // Control-packet configuration replaces the PDI loads of an npu2 full ELF.
  bool ctrlPkt = ctrlPktConfigure && outputFormat == OF_elf && !isAIE4;
  if (ctrlPktConfigure && !ctrlPkt) {
    llvm::errs() << "Error: --ctrl-pkt-configure needs --output-format=elf "
                    "on an npu2 device.\n";
    return failure();
  }
  // The passes both lowerings' devices take last: the L1 bank placement of
  // the kernels that ask for it, and the shim inputs made packet routes for
  // control-packet configuration.
  std::string devicePostPasses = "air-l1-bank-placement";
  if (ctrlPkt)
    devicePostPasses += ",air-ctrl-pkt-shim-sharing{multicast-span=" +
                        std::to_string(resolvedNumCols) + "}";
  bool direct = directLowering;
  if (const char *e = std::getenv("AIR_DIRECT_LOWERING"))
    direct = direct || StringRef(e) == "1";
  if (direct) {
    std::string pipeline =
        "builtin.module(air-to-aie-direct{device=" + deviceName.getValue() +
        " output-elf=" + (outputFormat == OF_elf ? "true" : "false") +
        " emit-while-loop=" + (omitWhileTrueLoop ? "false" : "true") +
        " coalesce-shim-dma=" + (coalesceShimDma ? "true" : "false") +
        (traceSize > 0 ? " trace-size=" + std::to_string(traceSize) +
                             " trace-offset=" + std::to_string(traceOffset)
                       : std::string()) +
        (traceSize > 0 && !traceTiles.empty()
             ? " trace-tiles=" + llvm::join(traceTiles, ",")
             : std::string()) +
        (stackSize.getNumOccurrences() > 0
             ? " stack-size=" + std::to_string(stackSize.getValue())
             : std::string()) +
        "})";
    if (failed(runPassPipeline(pipeline, placedModule.get())))
      return failure();
    if (auto why = placedModule.get()->getAttrOfType<StringAttr>(
            "air.direct_unsupported")) {
      if (verbose)
        llvm::outs() << "Direct lowering not applicable: " << why.getValue()
                     << "\n";
      reportDirect(why.getValue());
      placedModule.get()->removeAttr("air.direct_unsupported");
    } else {
      SmallString<256> aieFile(tmpDir);
      sys::path::append(aieFile, "aie." + airMlirFilename);
      if (failed(saveModule(placedModule.get(), aieFile)))
        return failure();
      if (failed(runPassPipeline("builtin.module(" + devicePostPasses + ")",
                                 placedModule.get())))
        return failure();
      if (failed(saveModule(placedModule.get(), npuFile)))
        return failure();
      if (failed(writeHostSidecars(placedModule.get())))
        return failure();
      directDone = true;
      reportDirect("direct");
    }
  }

  if (!directDone) {
    OwningOpRef<ModuleOp> aieModule = std::move(placedModule);

    SmallString<256> aieFile(tmpDir);
    sys::path::append(aieFile, "aie." + airMlirFilename);
    if (failed(runPassPipeline(airToAiePipeline, aieModule.get())))
      return failure();
    if (failed(saveModule(aieModule.get(), aieFile)))
      return failure();

    if (debugIr)
      addCheckpoint("AIR to AIE Conversion Complete", "aie.air.mlir");

    // --- NPU path ---
    // Build shim DMA BD optimization pass
    std::string shimBdPass;
    {
      raw_string_ostream os(shimBdPass);
      os << "air-opt-shim-dma-bds{device=" << deviceName.getValue();
      if (!runtimeLoopTilingSizes.empty()) {
        os << " shim-dma-tile-sizes=";
        for (size_t i = 0; i < runtimeLoopTilingSizes.size(); ++i) {
          if (i > 0)
            os << ",";
          os << runtimeLoopTilingSizes[i];
        }
      }
      os << "}";
    }

    // Build airrt-to-npu pass
    std::string airrtToNpuPass;
    {
      raw_string_ostream os(airrtToNpuPass);
      os << "airrt-to-npu{";
      os << " trace-size=" << traceSize;
      os << " trace-offset=" << traceOffset;
      bool outputElf = (outputFormat == OF_elf);
      os << " output-elf=" << (outputElf ? "true" : "false");
      os << " coalesce-shim-dma=" << (coalesceShimDma ? "true" : "false");
      os << " unroll-feed-loops=" << (unrollFeedLoops ? "true" : "false");
      os << " merge-contiguous-feeds="
         << (mergeContiguousFeeds ? "true" : "false");
      os << "}";
    }

    std::string npuPipeline;
    {
      raw_string_ostream os(npuPipeline);
      os << "builtin.module(";
      // No aie-place-tiles here. AIR sets a col hint on every shim
      // aie.logical_tile (matching the compute-side col), and the
      // downstream aiecc placer respects those hints — so airrt-to-npu's
      // LTO-aware getColFromTileValue() reads the same col aiecc will
      // pick. Calling the placer here too would mean two independent
      // placement runs (this one + aiecc's), and any drift between them
      // produces NPU instructions targeting different shim cols than the
      // cores aiecc actually places. Place once, in aiecc only.
      os << shimBdPass;
      os << "," AIR_CANONICALIZE ",cse";
      // a host loop's trips overlap their transfers' completion with the next
      // trip's (airrt-to-npu carries the transfers)
      os << ",air-defer-host-loop-waits";
      os << ",air-to-std";
      os << ",symbol-dce";
      os << ",affine-expand-index-ops";
      os << "," AIR_CANONICALIZE ",cse";
      // airrt-to-npu re-arms an AIE4 device's finite tile DMA tasks by BD id.
      if (isAIE4)
        os << ",aie.device(aie-assign-bd-ids)";
      os << "," << airrtToNpuPass;
      os << "," AIR_CANONICALIZE ",cse";
      os << "," << devicePostPasses;
      os << ")";
    }

    OwningOpRef<ModuleOp> npuModule = std::move(aieModule);
    if (failed(runPassPipeline(npuPipeline, npuModule.get())))
      return failure();
    if (failed(saveModule(npuModule.get(), npuFile)))
      return failure();
    if (failed(writeHostSidecars(npuModule.get())))
      return failure();

    if (debugIr) {
      addCheckpoint("NPU Instruction Generation Complete", "npu.air.mlir");
      dumpPassLog();
      if (verbose)
        llvm::outs() << "Pass log written to: " << debugIrDir << "/pass.log\n";
    }

  } // !directDone

  // --- Invoke aiecc for backend compilation ---
  std::string xclbinFile;
  if (!outputFilename.empty()) {
    xclbinFile = outputFilename.getValue();
  } else {
    xclbinFile = "aie.xclbin";
  }

  std::string instsFile;
  if (!instsFilename.empty()) {
    instsFile = instsFilename.getValue();
  } else {
    // Derive from xclbin name
    instsFile = xclbinFile;
    StringRef ref(instsFile);
    if (ref.ends_with(".xclbin"))
      instsFile = ref.drop_back(7).str() + ".insts.bin";
  }

  // Build aiecc command
  std::vector<std::string> aieccCmd;
  aieccCmd.push_back(*aiecc);

  if (verbose)
    aieccCmd.push_back("--verbose");

  // Core backend. mlir-aie #3501 dropped aiecc's --no-xchesscc/--no-xbridge
  // and made Peano the default, so the Peano case is now expressed by saying
  // nothing. The two Chess flags imply each other unless both are stated, so
  // an asymmetric request has to spell out the negative half explicitly.
  if (xchesscc || xbridge) {
    aieccCmd.push_back(xchesscc ? "--xchesscc" : "--xchesscc=false");
    aieccCmd.push_back(xbridge ? "--xbridge" : "--xbridge=false");
  }
  aieccCmd.push_back("--tmpdir=" + tmpDir.getValue());
  if (!deviceCache.empty()) {
    llvm::SmallString<256> dir(deviceCache.getValue());
    llvm::sys::fs::make_absolute(dir);
    aieccCmd.push_back("--device-cache=" + std::string(dir));
  }
  if (allowDeadlockProneRouting)
    aieccCmd.push_back("--allow-deadlock-prone-routing");

  // Refused on other targets, where it would do nothing. On AIE4 without the
  // lowering in aiecc, the default quietly stays off and an explicit request
  // is an error.
  if (isAIE4) {
    if (enableAIE4Vectorization) {
      if (aieccHasAIE4Vectorization(*aiecc)) {
        aieccCmd.push_back("--enable-aie4-vectorization");
      } else if (enableAIE4Vectorization.getNumOccurrences()) {
        llvm::errs() << "Error: --enable-aie4-vectorization needs an aiecc "
                        "with the AIE4 Vector->AIEVec lowering, and "
                     << *aiecc << " does not have it.\n";
        return failure();
      }
    }
  } else if (enableAIE4Vectorization.getNumOccurrences() &&
             enableAIE4Vectorization) {
    llvm::errs() << "Error: --enable-aie4-vectorization applies to AIE4 "
                    "targets only, but --device="
                 << deviceName.getValue() << ".\n";
    return failure();
  }

  // Output format options. The mlir-aie v1.4.0 aiecc is a declarative
  // driver: each artifact is requested with --get-<name> and named with
  // --<name>-name=. (Replaces the older --aie-generate-* toggles.)
  //
  // --expand-load-pdis belongs to the npu2 PDI flow; an AIE4 full ELF does
  // not load per-segment PDIs.
  if (outputFormat == OF_elf) {
    aieccCmd.push_back("--get-full-elf");
    if (ctrlPkt) {
      aieccCmd.push_back("--load-pdi-to-ctrl-pkt");
      aieccCmd.push_back("--ctrlpkt-optimize");
      aieccCmd.push_back("--ctrlpkt-multicast-span=" +
                         std::to_string(resolvedNumCols));
    } else if (!isAIE4) {
      aieccCmd.push_back("--expand-load-pdis");
    }
    aieccCmd.push_back("--full-elf-name=" + elfName.getValue());
    // The scratchpad-parameter lowering runs unconditionally in aiecc; this
    // only asks it to also write the layout out. Without params.txt the host
    // has no way to name a runtime parameter -- ParameterScratchpad indexes
    // the state table by the names in that file -- so an ELF carrying a
    // runtime herd scalar would be unusable.
    aieccCmd.push_back("--get-scratchpad-parameters");
  } else if (outputFormat == OF_xclbin) {
    aieccCmd.push_back("--get-xclbin");
    aieccCmd.push_back("--xclbin-name=" + xclbinFile);
  } else if (outputFormat == OF_txn) {
    aieccCmd.push_back("--get-txn");
    aieccCmd.push_back("--txn-name=" + (outputFilename.empty()
                                            ? std::string("aie.txn.mlir")
                                            : outputFilename.getValue()));
  } else if (outputFormat == OF_pdi) {
    aieccCmd.push_back("--get-pdi");
    aieccCmd.push_back("--pdi-name=" + pdiName.getValue());
  }
  // OF_none = no output generation options

  // NPU instruction generation.
  // - ELF: sequences are embedded in the ELF by aiebu-asm, skip.
  // - none: compile-only, no binary output requested, skip.
  // - PDI: sidecar insts file needed by the alternative runtime to program
  //   shim DMAs at dispatch time.
  // - xclbin/txn: always needed.
  // A runtime sequence holding a scalar cannot be frozen into insts.bin at
  // all -- aiecc rightly refuses a non-constant write32 -- so ask for the
  // lowered per-sequence module instead and hand that to the TXN builder.
  // The host assembles the stream from it per dispatch.
  if (emitTxnCpp) {
    aieccCmd.push_back("--get=npu_seq_{0}.mlir");
  } else if (outputFormat != OF_elf && outputFormat != OF_none) {
    aieccCmd.push_back("--get-npu-insts");
    aieccCmd.push_back("--npu-insts-name=" + instsFile);
  }

  // When tracing, also request the address-annotated module so downstream
  // trace parsing (aie.utils.trace.parse) can map events back to source.
  // The v1.4.0 aiecc writes --get-* artifacts (including
  // input_with_addresses.mlir) to the current working directory, not the
  // --tmpdir workdir.
  if (traceSize > 0)
    aieccCmd.push_back("--get-input-with-addresses");

  // Xclbin metadata (xclbin mode only)
  if (outputFormat == OF_xclbin) {
    if (!kernelName.empty())
      aieccCmd.push_back("--xclbin-kernel-name=" + kernelName.getValue());
    if (!instanceName.empty())
      aieccCmd.push_back("--xclbin-instance-name=" + instanceName.getValue());
    if (!kernelId.empty())
      aieccCmd.push_back("--xclbin-kernel-id=" + kernelId.getValue());
    if (!xclbinInput.empty())
      aieccCmd.push_back("--xclbin-input=" + xclbinInput.getValue());
  }

  // Peano — use --peano=<dir> (equals-joined) so that downstream aiecc
  // never risks consuming the next argument as the peano value.
  if (!peanoInstallDir.empty()) {
    aieccCmd.push_back("--peano=" + peanoInstallDir.getValue());
  }

  aieccCmd.push_back("-O");
  aieccCmd.push_back("3");
  // Which core backend aiecc will use; the same condition selects it above.
  const bool useChess = xchesscc || xbridge;
  // Chess is not parallel-safe -- concurrent xchesscc/noodle instances die
  // with a kill signal -- so it stays sequential. Peano has no such limit and
  // builds cores in parallel. Both halves are stated rather than left to
  // aiecc's default, which has flipped before (mlir-aie 1ba5b5c).
  aieccCmd.push_back("-j");
  aieccCmd.push_back(useChess ? "1" : "0");
  // Lower each device's cores once rather than once per core; every core
  // still compiles and links its own object. Asked for on the Peano path
  // only, and asked for rather than stated on both: the two drivers disagree
  // on the default (C++ aiecc per-core, aiecc.py unified), so naming Chess's
  // half here would change it on one of them.
  if (!useChess)
    aieccCmd.push_back("--unified");

  // bf16 emulation
  if (bf16Emulation)
    aieccCmd.push_back("--bf16-emulation");

  // A copy loop past llc's inline memcpy limit would become a call to the
  // library memcpy, which on AIE is a byte loop. Peano compiles the cores
  // unless --xchesscc, with --xbridge or without.
  if (!xchesscc)
    aieccCmd.push_back("-Xopt=-disable-loop-idiom-memcpy");
  for (const std::string &a : xoptArgs)
    aieccCmd.push_back("-Xopt=" + a);
  for (const std::string &a : xllcArgs)
    aieccCmd.push_back("-Xllc=" + a);

  // Input file
  aieccCmd.push_back(npuFile.str().str());

  if (verbose) {
    llvm::outs() << "Running aiecc with options: ";
    for (const auto &arg : aieccCmd) {
      llvm::outs() << arg << " ";
    }
    llvm::outs() << "\n";
  }

  if (failed(runCommand(aieccCmd)))
    return failure();

  if (emitTxnCpp) {
    SmallVector<std::string> seqFiles;
    collectNpuSeqFiles(".", seqFiles);
    collectNpuSeqFiles(tmpDir, seqFiles);
    if (seqFiles.empty()) {
      llvm::errs() << "Error: --emit-txn-cpp requested but aiecc produced no "
                      "npu_seq_*.mlir\n";
      return failure();
    }
    SmallString<256> headerFile(tmpDir);
    sys::path::append(headerFile, "npu." + airMlirFilename);
    sys::path::replace_extension(headerFile, "txn.h");
    // aiecc writes one module per runtime sequence, and each holds every
    // sequence of its device: several funcs sharing a device give several
    // identical files and one header with a builder per sequence.
    SmallVector<std::string> contents;
    for (StringRef f : seqFiles) {
      auto buf = MemoryBuffer::getFile(f);
      if (!buf) {
        llvm::errs() << "Error: cannot read " << f << "\n";
        return failure();
      }
      contents.push_back((*buf)->getBuffer().str());
    }
    if (llvm::any_of(contents,
                     [&](const std::string &c) { return c != contents[0]; })) {
      // Picking one silently would hand the host a builder for whichever
      // sequence sorted first, so make it an error rather than a warning.
      llvm::errs() << "Error: --emit-txn-cpp found " << seqFiles.size()
                   << " runtime sequences and cannot choose between them:\n";
      for (StringRef f : seqFiles)
        llvm::errs() << "  " << f << "\n";
      return failure();
    }
    if (failed(emitTxnCppBuilder(seqFiles.front(), headerFile)))
      return failure();
  }

  return success();
}

//===----------------------------------------------------------------------===//
// Main Entry Point
//===----------------------------------------------------------------------===//

int main(int argc, char **argv) {
  InitLLVM y(argc, argv);

  cl::ParseCommandLineOptions(argc, argv,
                              "AIR Compiler Driver\n"
                              "  Compiles AIR MLIR programs for "
                              "AIE/NPU devices.\n");

  // Create tmpdir
  std::error_code ec = sys::fs::create_directory(tmpDir);
  if (ec && ec != std::errc::file_exists) {
    llvm::errs() << "Error creating directory " << tmpDir << ": "
                 << ec.message() << "\n";
    return 1;
  }

  // Resolve --peano: fall back to PEANO_INSTALL_DIR env var when --peano was
  // not specified on the command line. This matches the Python backend behavior
  // (e.g. python/air/backend/xrt.py) where callers read the env var and pass
  // it via --peano. Supporting the env var directly lets callers omit --peano
  // entirely when the value may be empty. Note that if a shell invocation
  // expands to `--peano input.mlir` (e.g. `--peano $EMPTY_VAR input.mlir`
  // with EMPTY_VAR unset), cl::ParseCommandLineOptions will consume the input
  // path as the option value before this fallback runs. To avoid this, callers
  // should either omit --peano entirely or use `--peano=$VAR`.
  //
  // Gate on getNumOccurrences() so that explicit `--peano=` (intentionally
  // empty) is not silently overridden by the env var.
  if (peanoInstallDir.getNumOccurrences() == 0) {
    if (auto envPeano = sys::Process::GetEnv("PEANO_INSTALL_DIR"))
      peanoInstallDir = *envPeano;
  }

  // Resolve conflicting options
  if (noXbridge)
    xbridge = false;
  if (noXchesscc)
    xchesscc = false;

  // Handle --omit-ping-pong-transform with no value (ValueOptional).
  // When the flag is present but no value given, cl::ValueOptional sets the
  // string to "". Map this to "all" for backward compatibility with Python
  // argparse nargs="?" const="all".
  if (omitPingpong.getNumOccurrences() > 0 && omitPingpong.getValue().empty())
    omitPingpong.setValue("all");

  // Dispatch based on target
  if (target.getValue() == "gpu") {
    return failed(runGpuCompilation()) ? 1 : 0;
  } else {
    return failed(runAieCompilation()) ? 1 : 0;
  }
}
