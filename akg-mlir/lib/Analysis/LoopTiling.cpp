/**
 * Copyright 2023-2026 Huawei Technologies Co., Ltd
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "akg/Analysis/LoopTiling.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <thread>
#include <unordered_set>

#include "akg/Analysis/BufferAnalysis.h"
#include "akg/Analysis/AutoTiling.h"
#include "akg/Analysis/TilingSolver.h"
#include "akg/Utils/GlobalVars.hpp"
#include "akg/Utils/AnalysisCommon.hpp"
#include "akg/Utils/AnalysisForGpu.hpp"
#include "akg/Utils/AnalysisForNpu.hpp"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/AffineMap.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/RegionUtils.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "akg/Utils/Constants.h"

using llvm::DenseMap;
using llvm::SmallVector;
using llvm::SmallVectorImpl;
using llvm::Twine;
using mlir::autotiling::buildModelGraph;
using mlir::autotiling::buildNpuModelGraph;
using mlir::autotiling::getHeuristicTilingSolver;
using mlir::autotiling::getTileSizeWithSolver;
using mlir::autotiling::parseIr;
using mlir::autotiling::TilingSolverPtr;
using mlir::autotiling::TilingTaskDesc;
using mlir::hacc::HACCFuncType;
using mlir::hacc::HACCFuncTypeAttr;
using mlir::hacc::KernelArgType;
using mlir::hacc::KernelArgTypeAttr;

namespace mlir {
namespace autotiling {

static constexpr const char *kTreeNodeIdAttr = "node_id";
static constexpr const char *kTreeLeafAttr = "leaf";
static constexpr const char *kInnerLoopAttr = "inner";
static constexpr const char *kDeleteLoopAttr = "delete";
static constexpr const char *kNotInnerDimensionBroadcastLoopAttr = "not_inner_dimension_broadcast";
static constexpr const char *kDynamicVectorAlignUnitAttr = "dynamic_vector_align_unit";
static constexpr const char *kDynamicVectorCaseMaxTilesAttr = "dynamic_vector_case_max_tiles";
static constexpr int64_t kDefaultNpuCoreNum = 48;
static constexpr int64_t kDefaultTilingKey = 0;
static constexpr unsigned kTilingFuncReservedArgCount = 2;
static constexpr unsigned kTilingDataArgOffset = 1;

// Main tiling functions
struct CreateTilingFuncParams {
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  bool isStaticShape;
  int64_t tilingKey;
  TilingMetadata *metadata;
  bool enablePto;
};

static LogicalResult createTilingFuncDefault(const CreateTilingFuncParams &params, func::FuncOp &tilingFunc);
struct BandTilingOutput {
  std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> &bandsToUse;
  std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> &allBandTileSizes;
  std::vector<SmallVector<int, kSmallVectorSizeSix>> &allBandConstraintMaxs;
};

static LogicalResult calculateTileSizesForBands(func::FuncOp funcOp, bool useAutoTiling, BandTilingOutput output,
                                                size_t &levelToTile, bool enablePto);
struct ApplyTilingParams {
  mutable mlir::scf::ForOp loop;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  OpBuilder &builder;
  std::map<int64_t, Value> &constantCache;
  Operation *parallelMapLoop = nullptr;
  mutable mlir::scf::ForOp parallelTileLoop;
  Value parallelTileCoord;
  bool useRuntimeTileCounts;
};

static LogicalResult applyTilingToLoop(const ApplyTilingParams &params);

struct LeafBranchBandPlan {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> representativeBand;
  SmallVector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>, kSmallVectorSizeFour> branchBands;
  unsigned representativeLeafDim = 0;
  bool hasLeafBranching = false;
};
static LogicalResult buildLeafBranchBandPlanForRoot(mlir::scf::ForOp rootLoop, LeafBranchBandPlan &plan);
static LogicalResult buildLeafBranchBandPlans(func::FuncOp funcOp, std::vector<LeafBranchBandPlan> &plans,
                                              bool &hasUnsupportedTreeShape);
static bool isInnermostScfLoop(mlir::scf::ForOp forOp);

static LogicalResult wrapFunctionBodyWithFor(func::FuncOp func, OpBuilder &builder);
// Helper struct for loop bounds
struct LoopBounds {
  Value lb;
  Value ub;
  Value step;
  ValueRange inits;
};

// Helper struct for dynamic axis mapping
struct DynamicAxisMapping {
  unsigned inputMemrefIndex;
  unsigned dimIndex;
  Value upperBound;
};

// Bundled parameters for processSingleTileLoop to stay under readability-function-size_parameters limit.
struct TileLoopParams {
  int i;
  int j;
  int bandSize;
  int tileNum;
  MutableArrayRef<mlir::scf::ForOp> newLoops;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
};

// Bundled state for one band's tile rewrite traversal.
// Lives only on the stack and references caller-owned containers.
struct TileRewriteContext {
  const llvm::DenseSet<mlir::Operation *> &escapeReduceLoops;
  Operation *parallelMapLoop = nullptr;
  mlir::scf::ForOp parallelTileLoop;
  Value parallelTileCoord;
  int64_t dynamicTileCoreNum = kDefaultNpuCoreNum;
  bool useRuntimeFirstLevelTileCount = false;
  bool dropMappedOutermostFirstLevelIterArgs = false;
};

struct TileLoopCtx {
  std::map<int64_t, Value> &constantCache;
  const TileRewriteContext &ctx;
};

// Loop tiling core helpers
// Wrapper-level no-split kind. Wrapper levels (FirstLevel/Middle) collapse the loop to a
// single iteration; the point level keeps the original range.
enum class NoSplitKind { FirstLevel, Middle, Point };

// Bundled build context for createPointLoopBounds (no kernel needed).
struct BuildContext {
  mlir::Location loc;
  OpBuilder &builder;
  std::map<int64_t, Value> &constantCache;
};

// Bundled params for buildNoSplitBounds to stay under readability-function-size_parameters limit.
struct NoSplitBoundsParams {
  mutable mlir::scf::ForOp origLoop;
  mutable mlir::scf::ForOp prevLoop;
  NoSplitKind kind;
  bool dropReductionInits;
};

// Bundled params for createFirstLevelTileLoopBounds to stay under readability-function-size_parameters limit.
struct FirstLevelTileBoundsParams {
  mutable mlir::scf::ForOp origLoop;
  Value tilesize;
  unsigned tilesizeInt;
  bool dropFirstLevelReductionIterArgs;
  int64_t dynamicTileCoreNum;
  bool useRuntimeTileCount;
};

// Bundled params for createMiddleLevelTileLoopBounds to stay under readability-function-size_parameters limit.
struct MiddleLevelTileBoundsParams {
  mutable mlir::scf::ForOp origLoop;
  Value curTilesize;
  Value prevTilesize;
  mutable mlir::scf::ForOp prevLoop;
  bool escapeReduceIterArgs;
  Value outerTileCoord;
};

static LoopBounds buildNoSplitBounds(const BuildContext &bc, const NoSplitBoundsParams &params);
static LoopBounds createFirstLevelTileLoopBounds(const BuildContext &bc, const FirstLevelTileBoundsParams &params);
static LoopBounds createMiddleLevelTileLoopBounds(const BuildContext &bc, const MiddleLevelTileBoundsParams &params);

static LoopBounds createPointLoopBounds(const BuildContext &bc, mlir::scf::ForOp origLoop,
                                        ArrayRef<std::pair<Value, Value>> levelInfo, mlir::scf::ForOp prevLoop);
static mlir::scf::ForOp replaceLoopWithNewBounds(mlir::scf::ForOp oldLoop, const LoopBounds &bounds, mlir::Location loc,
                                                 OpBuilder &builder);
static void processSingleTileLoop(
  const TileLoopParams &p, SmallVectorImpl<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>> &tileLevelInfo,
  mlir::Location loc, const TileLoopCtx &tc);
// Bundled loop data for constructTiledIndexStatic to stay under readability-function-size_parameters limit.
struct TileLoopData {
  MutableArrayRef<mlir::scf::ForOp> newLoops;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
};

static void constructTiledIndexStatic(const TileLoopData &data, OpBuilder &builder,
                                      std::map<int64_t, Value> &constantCache, const TileRewriteContext &ctx);

// Dynamic axis mapping and tile size helpers
static std::vector<DynamicAxisMapping> buildDynamicAxisMappingForBand(ArrayRef<mlir::scf::ForOp> band,
                                                                      ArrayRef<unsigned> bandTileSizes,
                                                                      func::FuncOp originalKernel);
static void initializeEmptyMultiVecMasks(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                         TilingMetadata &metadata);
static void captureMultiVecMasks(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                 TilingMetadata &metadata);
static SmallVector<TilingMetadata, kSmallVectorSizeThree> buildDynamicVectorCaseMetadata(
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse, const TilingMetadata &baseMetadata,
  bool enablePto);
struct DynamicTilePerDimParams {
  Location loc;
  OpBuilder &builder;
  Value dim;
  int constraintMax;
  int64_t dynamicTileCoreNum;
};

static Value emitDynamicTilePerDim(const DynamicTilePerDimParams &params);
struct KernelBuildContext {
  mutable func::FuncOp originalKernel;
  mlir::Location loc;
  OpBuilder &builder;
  std::map<int64_t, Value> &constantCache;
};
static LogicalResult computeDynamicTileSizeValue(const DynamicAxisMapping &mapping, int constraintMax,
                                                 const KernelBuildContext &kbc, Value &result);
static LogicalResult prepareTileSizesForStaticShape(
  const KernelBuildContext &kbc, const BandTilingOutput &bandData,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues);
// Bundled params for prepareTileSizesFromMemref to stay under readability-function-size_parameters limit.
struct PrepareTileSizesFromMemrefParams {
  mutable func::FuncOp originalKernel;
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands;
  mlir::Location loc;
  OpBuilder &builder;
  ArrayRef<SmallVector<unsigned, kSmallVectorSizeSix>> allBandTileSizesInt;
  ArrayRef<SmallVector<char, kSmallVectorSizeSix>> allBandMultiVecAxisMasks;
  int64_t maxVectorTile;
};

static LogicalResult prepareTileSizesFromMemref(
  const PrepareTileSizesFromMemrefParams &params,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues);
static LogicalResult prepareLeafBranchPlansForApply(func::FuncOp originalKernel, OpBuilder &builder,
                                                    std::vector<LeafBranchBandPlan> &leafBranchPlans,
                                                    bool isStaticShape, bool &shouldReturnEarly);
// Bundled params for prepareTileMetadataForApply to stay under readability-function-size_parameters limit.
struct PrepareTileMetadataParams {
  mutable func::FuncOp originalKernel;
  bool isStaticShape;
  BandTilingOutput bandOutput;
  const TilingMetadata *metadata;
  bool enablePto;
};

static LogicalResult prepareTileMetadataForApply(
  const PrepareTileMetadataParams &params, const BuildContext &bc,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues);
// Bundled params for applySingleLinearBandDecoupled to stay under readability-function-size_parameters limit.
struct SingleLinearBandParams {
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  size_t bandIdx;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  bool useRuntimeTileCounts;
};

static LogicalResult applySingleLinearBandDecoupled(const SingleLinearBandParams &params, int64_t &nextNodeId);
// Bundled params for applySingleLeafBranchBandDecoupled to stay under readability-function-size_parameters limit.
struct SingleLeafBranchBandParams {
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  size_t bandIdx;
  const LeafBranchBandPlan &plan;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  bool useRuntimeTileCounts;
};

static LogicalResult applySingleLeafBranchBandDecoupled(const SingleLeafBranchBandParams &params, int64_t &nextNodeId);
// Bundled params for buildLeafBranchTileSlices to stay under readability-function-size_parameters limit.
struct LeafBranchTileSlicesInput {
  const LeafBranchBandPlan &plan;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  unsigned bandSize;
  unsigned tileLevels;
};
struct LeafBranchTileSlicesOutput {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> &prefixBand;
  SmallVector<Value, kSmallVectorSizeSix> &prefixTileValues;
  SmallVector<unsigned, kSmallVectorSizeSix> &prefixTileSizesInt;
};

static void buildLeafBranchTileSlices(const LeafBranchTileSlicesInput &in, const LeafBranchTileSlicesOutput &out);
// Bundled params for collectAndTagLeafBranchLoops to stay under readability-function-size_parameters limit.
struct CollectTagLeafBranchParams {
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  size_t bandIdx;
  const LeafBranchBandPlan &plan;
  ArrayRef<mlir::scf::ForOp> band;
};

static LogicalResult collectAndTagLeafBranchLoops(const CollectTagLeafBranchParams &params, int64_t &nextNodeId,
                                                  SmallVector<int64_t, kSmallVectorSizeSix> &branchRootNodeIds);
// Bundled params for applyLeafBandsByNodeId to stay under readability-function-size_parameters limit.
struct ApplyLeafBandsParams {
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  size_t bandIdx;
  const LeafBranchBandPlan &plan;
  ArrayRef<int64_t> branchRootNodeIds;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  unsigned bandSize;
  unsigned tileLevels;
  bool useRuntimeTileCounts;
  int64_t &nextNodeId;
};

static LogicalResult applyLeafBandsByNodeId(const ApplyLeafBandsParams &params);
// Bundled band apply data for applyAllBandsWithPlans.
struct BandApplyData {
  const std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> &bandsToUse;
  const std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues;
  const std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> &allBandTileSizesInt;
};

static LogicalResult applyAllBandsWithPlans(func::FuncOp originalKernel, OpBuilder &builder,
                                            const std::vector<LeafBranchBandPlan> &leafBranchPlans,
                                            const BandApplyData &bandData, bool useRuntimeTileCounts);
static void runApplyPostProcessing(func::FuncOp originalKernel, OpBuilder &builder);

// Tiling function creation helpers
// Bundled params for buildTilingFunctionSignature to stay under readability-function-size_parameters limit.
struct TilingSignatureParams {
  FunctionType origTy;
  MLIRContext *ctx;
  OpBuilder &builder;
  int64_t tilingStructMemrefSize;
};

static void buildTilingFunctionSignature(const TilingSignatureParams &params, SmallVector<Type> &argTypes,
                                         SmallVector<Type> &resTypes);
static func::FuncOp createAndInitTilingFunc(func::FuncOp originalKernel, ArrayRef<Type> argTypes,
                                            ArrayRef<Type> resTypes, OpBuilder &builder, int64_t tilingKey);
struct BandTilingData {
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands;
  ArrayRef<SmallVector<unsigned, kSmallVectorSizeSix>> allBandTileSizes;
  ArrayRef<SmallVector<int, kSmallVectorSizeSix>> allBandConstraintMaxs;
  ArrayRef<std::vector<DynamicAxisMapping>> allBandDynamicMappings;
  ArrayRef<SmallVector<char, kSmallVectorSizeSix>> allBandMultiVecAxisMasks;
  ArrayRef<SmallVector<int64_t, kSmallVectorSizeSix>> allBandAxisAlignUnits;
  int64_t maxVectorTile;
};
static LogicalResult storeTileSizesToMemref(func::FuncOp tilingFunc, func::FuncOp originalKernel,
                                            const BandTilingData &bandData, OpBuilder &builder);
static void getOperandsTree(mlir::Operation *op, llvm::SmallVectorImpl<mlir::Operation *> &ops,
                            llvm::SmallPtrSetImpl<mlir::Operation *> &visited);
static mlir::Value cloneUpperBoundDefinition(mlir::Value upperBound, func::FuncOp originalKernel,
                                             func::FuncOp tilingFunc, OpBuilder &builder,
                                             std::string *failureReason = nullptr);

// Attribute marking helpers
static Value stripIndexLikeCasts(Value value);
static void markBandTransposeLoops(func::FuncOp funcOp, const LeafBranchBandPlan &plan);
static void preprocessLoopAttrsForTileCalculation(func::FuncOp funcOp, const LeafBranchBandPlan &plan);
static ReduceDirection getReduceType(mlir::scf::ForOp loop);
static void markInnermostLoopsWithVectorAttr(func::FuncOp funcOp, OpBuilder &builder);
static void setBlockDimAttribute(func::FuncOp funcOp, OpBuilder &builder);

// Tail block creation
static LogicalResult createTailBlockForBodyStatic(mlir::scf::ForOp forOp, OpBuilder &builder,
                                                  std::map<int64_t, Value> &constantCache);
static LogicalResult createTailBlockStatic(mlir::scf::ForOp forOp, OpBuilder &builder,
                                           std::map<int64_t, Value> &constantCache);
static LogicalResult createTailBlockStaticImpl(mlir::scf::ForOp forOp, int64_t differenceUbAndLb, OpBuilder &builder,
                                               std::map<int64_t, Value> &constantCache);
static LogicalResult createTailBlockDynamicImpl(mlir::scf::ForOp forOp, mlir::Value dynamicBound, OpBuilder &builder,
                                                std::map<int64_t, Value> &constantCache);

// Loop structure helpers
static std::tuple<std::optional<int64_t>, mlir::Value, mlir::Value> getDifferenceUbAndLb(mlir::scf::ForOp forOp);
static std::optional<int64_t> getConstantIndexValue(mlir::Value value);
static Value recreateConstantOrSelf(Value v, OpBuilder &builder);
static bool isAncestorOp(mlir::Operation *maybeAncestor, mlir::Operation *op);
static mlir::LogicalResult verifyBandIsNestedChain(llvm::ArrayRef<mlir::scf::ForOp> band);

// Operation cloning helpers
static void collectChainComputeOps(llvm::ArrayRef<mlir::scf::ForOp> band,
                                   llvm::SmallVectorImpl<mlir::Operation *> &ops);
static mlir::LogicalResult cloneComputeIntoInnermostPointLoop(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                              llvm::ArrayRef<mlir::scf::ForOp> tiledLoops,
                                                              unsigned tileSizesNum, mlir::scf::ForOp rootScfForOp,
                                                              mlir::OpBuilder &builder, mlir::IRMapping &mapping);
static void splitOpsAroundChildLoop(mlir::scf::ForOp parent, mlir::Operation *childLoopOp,
                                    llvm::SmallVectorImpl<mlir::Operation *> &preOps,
                                    llvm::SmallVectorImpl<mlir::Operation *> &postOps);
static bool isReductionLoopWithIterArgs(mlir::scf::ForOp loop);
static bool isLoopResultEscapingBand(mlir::scf::ForOp loop, mlir::scf::ForOp bandRoot);
static unsigned getMiddleLevelLoopIndex(unsigned tileSizesNum, unsigned bandSize, unsigned dim);
static void initIVMapping(llvm::ArrayRef<mlir::scf::ForOp> band, llvm::ArrayRef<mlir::scf::ForOp> tiledLoops,
                          unsigned tileSizesNum, mlir::IRMapping &mapping);
static void updatePointLoopYieldsFromOriginalLoops(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                   llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                   unsigned tileSizesNum, mlir::IRMapping &mapping,
                                                   mlir::OpBuilder &builder);
static bool isMultiVecPointLoop(mlir::scf::ForOp loop);
static void sinkMultiVecPointLoops(func::FuncOp funcOp);
static void forwardIterArgsThroughWrapperLoops(llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                               mlir::OpBuilder &builder);
static LogicalResult collectReduceResultUserOps(mlir::scf::ForOp rootLoop, Operation *userAnchorLoop,
                                                llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet);
static void collectOpsInOrderAfter(Operation *startOp,
                                   const llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet,
                                   SmallVectorImpl<Operation *> &opsInOrder);
static void moveOpsAfterLoop(mlir::scf::ForOp destLoop, ArrayRef<Operation *> ops, OpBuilder &builder);
static void replaceUsesInOps(ValueRange oldResults, ValueRange newResults, ArrayRef<Operation *> ops);
static LogicalResult sinkReduceLoopResultsToMiddleLevel(mlir::scf::ForOp rootLoop, Operation *userAnchorLoop,
                                                        llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                        unsigned tileSizesNum, unsigned bandSize,
                                                        mlir::OpBuilder &builder);
static void cloneOpsToPointLoop(mlir::scf::ForOp pointLoop, llvm::ArrayRef<mlir::Operation *> ops, bool insertAtStart,
                                mlir::OpBuilder &builder, mlir::IRMapping &mapping);
static mlir::LogicalResult cloneNonPerfectChainIntoPointLoops(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                              llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                              unsigned tileSizesNum, mlir::OpBuilder &builder,
                                                              mlir::IRMapping &mapping);
// Helper: collect all defining ops in the operand tree (post-order)
static void getOperandsTree(mlir::Operation *op, llvm::SmallVectorImpl<mlir::Operation *> &ops,
                            llvm::SmallPtrSetImpl<mlir::Operation *> &visited) {
  if ((op == nullptr) || !visited.insert(op).second) {
    return;
  }
  for (Value operand : op->getOperands()) {
    if (auto *def = operand.getDefiningOp()) {
      getOperandsTree(def, ops, visited);
    }
  }
  ops.push_back(op);
}

// Helper: clone the upper bound definition chain into tiling function
static mlir::Value cloneUpperBoundDefinition(mlir::Value upperBound, func::FuncOp originalKernel,
                                             func::FuncOp tilingFunc, OpBuilder &builder, std::string *failureReason) {
  if (failureReason != nullptr) {
    failureReason->clear();
  }
  if (!upperBound) {
    return {};
  }

  mlir::IRMapping mapping;

  // Map original kernel arguments to tiling function arguments by index.
  auto &origEntry = originalKernel.getBody().front();
  for (auto [origArg, tilingArg] : llvm::zip(origEntry.getArguments(), tilingFunc.getArguments())) {
    mapping.map(origArg, tilingArg);
  }

  // If upperBound is already an entry block argument, return mapped value.
  if (auto blockArg = mlir::dyn_cast<BlockArgument>(upperBound)) {
    if (blockArg.getOwner() == &origEntry) {
      return mapping.lookupOrDefault(upperBound);
    }
    llvm::dbgs() << "cloneUpperBoundDefinition: non-entry block argument\n";
    return {};
  }

  auto *def = upperBound.getDefiningOp();
  if (def == nullptr) {
    llvm::dbgs() << "cloneUpperBoundDefinition: no defining op\n";
    return {};
  }

  llvm::SmallVector<mlir::Operation *, kSmallVectorSizeSixteen> ops;
  llvm::SmallPtrSet<mlir::Operation *, kSmallVectorSizeThirtyTwo> visited;
  getOperandsTree(def, ops, visited);

  auto isSupportedOp = [](mlir::Operation *op) -> bool {
    if (!op || op->getNumRegions() != 0) {
      return false;
    }
    return isa<arith::ConstantOp, arith::ConstantIndexOp, arith::ConstantIntOp, arith::IndexCastOp,
               arith::IndexCastUIOp, arith::CmpIOp, arith::SelectOp, arith::AddIOp, arith::SubIOp, arith::MulIOp,
               arith::DivSIOp, arith::DivUIOp, arith::CeilDivSIOp, arith::RemSIOp, arith::RemUIOp, arith::MinSIOp,
               arith::MinUIOp, arith::MaxSIOp, arith::MaxUIOp, memref::DimOp, memref::CollapseShapeOp,
               memref::ExpandShapeOp, affine::AffineApplyOp, affine::AffineMinOp>(op);
  };

  for (auto *op : ops) {
    if (!isSupportedOp(op)) {
      if (failureReason != nullptr) {
        llvm::raw_string_ostream os(*failureReason);
        os << "unsupported clone op " << op->getName();
      }
      llvm::dbgs() << "cloneUpperBoundDefinition: unsupported clone op " << op->getName() << "\n";
      return {};
    }

    // Ensure operands are mappable.
    for (Value operand : op->getOperands()) {
      if (mapping.contains(operand)) {
        continue;
      }
      if (auto blockArg = mlir::dyn_cast<BlockArgument>(operand)) {
        if (blockArg.getOwner() == &origEntry) {
          mapping.map(blockArg, tilingFunc.getArgument(blockArg.getArgNumber()));
          continue;
        }
        llvm::dbgs() << "cloneUpperBoundDefinition: non-entry block argument in chain\n";
        return {};
      }
      llvm::dbgs() << "cloneUpperBoundDefinition: operand not mapped for op " << op->getName() << "\n";
      return {};
    }

    Operation *cloned = builder.clone(*op, mapping);
    mapping.map(op, cloned);
  }

  if (auto mapped = mapping.lookupOrNull(upperBound)) {
    return mapped;
  }
  llvm::dbgs() << "cloneUpperBoundDefinition: upper bound not mapped\n";
  return {};
}

static bool isNoSplitLoop(mlir::scf::ForOp loop) {
  return loop && (loop->hasAttr(kReductionLoopAttr) || loop->hasAttr(kNotInnerDimensionBroadcastLoopAttr));
}

static bool isReductionLoop(mlir::scf::ForOp loop) { return loop && loop->hasAttr(kReductionLoopAttr); }

[[maybe_unused]] static bool isInnerDimensionBroadcastLoop(mlir::scf::ForOp loop) {
  return loop
    .walk([&loop](memref::StoreOp store) -> WalkResult {
      if (store.getIndices().empty() || !CommonUtils::valueDependsOnLoopIV(store.getIndices().back(), loop)) {
        return WalkResult::advance();
      }

      llvm::SmallVector<Value, kSmallVectorSizeEight> worklist{store.getValueToStore()};
      llvm::DenseSet<Value> visited;
      while (!worklist.empty()) {
        Value value = worklist.pop_back_val();
        if (!visited.insert(value).second) {
          continue;
        }

        if (auto load = value.getDefiningOp<memref::LoadOp>()) {
          if (llvm::none_of(load.getIndices(),
                            [&loop](Value idx) { return CommonUtils::valueDependsOnLoopIV(idx, loop); })) {
            return WalkResult::interrupt();
          }
          continue;
        }

        if (Operation *defOp = value.getDefiningOp()) {
          auto operands = defOp->getOperands();
          std::copy(operands.begin(), operands.end(), std::back_inserter(worklist));
        }
      }
      return WalkResult::advance();
    })
    .wasInterrupted();
}

static void setNotInnerDimensionBroadcastLoopAttr(func::FuncOp funcOp) {
  OpBuilder builder(funcOp.getContext());
  bool hasOuterInnerDimensionBroadcastLoop = false;
  funcOp.walk([&hasOuterInnerDimensionBroadcastLoop, &builder](mlir::scf::ForOp loop) {
    loop->removeAttr(kBroadcastLoopAttr);
    loop->removeAttr(kNotInnerDimensionBroadcastLoopAttr);
  });
}

static void clearNotInnerDimensionBroadcastLoopAttr(func::FuncOp funcOp) {
  funcOp.walk([](mlir::scf::ForOp loop) {
    if (loop->hasAttr(kNotInnerDimensionBroadcastLoopAttr)) {
      loop->removeAttr(kNotInnerDimensionBroadcastLoopAttr);
    }
  });
}

static void clearAllBroadcastLoopAttrs(func::FuncOp funcOp) {
  funcOp.walk([](mlir::scf::ForOp loop) {
    loop->removeAttr(kBroadcastLoopAttr);
    loop->removeAttr(kNotInnerDimensionBroadcastLoopAttr);
  });
}

static void preprocessLoopAttrsForTileCalculation(func::FuncOp funcOp, const LeafBranchBandPlan &plan) {
  if (plan.representativeBand.empty()) {
    return;
  }
  if (plan.hasLeafBranching || plan.representativeBand.size() <= 1) {
    clearAllBroadcastLoopAttrs(funcOp);
    const bool hasNonLeafBranch = plan.hasLeafBranching && llvm::any_of(plan.branchBands, [](const auto &branchBand) {
                                    return branchBand.size() != 1;
                                  });
    if (hasNonLeafBranch) {
      funcOp.walk([](mlir::scf::ForOp loop) { loop->removeAttr(kTransposeLoopAttr); });
      return;
    }
    markBandTransposeLoops(funcOp, plan);
    return;
  }

  mlir::scf::ForOp innerLoop = plan.representativeBand.back();
  if (isReductionLoop(innerLoop)) {
    clearAllBroadcastLoopAttrs(funcOp);
    markBandTransposeLoops(funcOp, plan);
    return;
  }

  markBandTransposeLoops(funcOp, plan);
  setNotInnerDimensionBroadcastLoopAttr(funcOp);
}

static void clearValuelessBroadcastLoopAttr(func::FuncOp funcOp) {
  funcOp.walk([](mlir::scf::ForOp loop) {
    if (!loop->getAttrOfType<UnitAttr>(kBroadcastLoopAttr)) {
      return;
    }
    loop->removeAttr(kBroadcastLoopAttr);
  });
}

// Helper function to get constant index value from Value
static std::optional<int64_t> getConstantIndexValue(mlir::Value value) {
  // BlockArgument (e.g., iter_args) has no defining op, getDefiningOp() returns nullptr
  if (!value || (value.getDefiningOp() == nullptr)) {
    return std::nullopt;
  }
  if (auto constOp = value.getDefiningOp<mlir::arith::ConstantIndexOp>()) {
    return constOp.value();
  }
  if (auto constOp = value.getDefiningOp<mlir::arith::ConstantOp>()) {
    if (auto intAttr = mlir::dyn_cast<mlir::IntegerAttr>(constOp.getValue())) {
      return intAttr.getInt();
    }
  }
  return std::nullopt;
}

static int64_t getLoopExtent(mlir::scf::ForOp loop) {
  if (!loop) {
    return kVectorSize;
  }
  if (auto innerAttr = loop->getAttrOfType<IntegerAttr>(kInnerLoopAttr)) {
    return innerAttr.getInt();
  }

  std::optional<int64_t> lb = getConstantIndexValue(loop.getLowerBound());
  std::optional<int64_t> ub = getConstantIndexValue(loop.getUpperBound());
  if (lb && ub) {
    return *ub - *lb;
  }

  return kVectorSize;
}

static int64_t ceilDivPositive(int64_t lhs, int64_t rhs) { return (lhs <= 0 || rhs <= 0) ? 1 : (lhs + rhs - 1) / rhs; }

static int64_t getNpuCoreNum(func::FuncOp funcOp) {
  if (!funcOp) {
    return kDefaultNpuCoreNum;
  }
  if (auto archAttr = funcOp->getAttrOfType<StringAttr>("arch")) {
    uint32_t coreNum = akg::NpuInfo::getInstance(archAttr.getValue().str()).getCoreNumAiv();
    if (coreNum > 0) {
      return static_cast<int64_t>(coreNum);
    }
  }
  return kDefaultNpuCoreNum;
}

bool getStaticTripCount(mlir::scf::ForOp loop, int64_t &tripCount) {
  auto [extent, dynamicUb, dynamicLb] = getDifferenceUbAndLb(loop);
  (void)dynamicUb;
  (void)dynamicLb;
  std::optional<int64_t> step = getConstantIndexValue(loop.getStep());
  if (!extent || !step || *extent <= 0 || *step <= 0) {
    return false;
  }
  tripCount = ceilDivPositive(*extent, *step);
  return true;
}

static bool getStaticParallelTileWork(mlir::scf::ForOp loop, unsigned tileSize0, int64_t &parallelWork) {
  if (!loop || tileSize0 == 0 || tileSize0 == static_cast<unsigned>(-1)) {
    return false;
  }
  int64_t tripCount = 0;
  if (!getStaticTripCount(loop, tripCount)) {
    return false;
  }
  parallelWork = ceilDivPositive(tripCount, static_cast<int64_t>(tileSize0));
  return parallelWork > 0;
}

static bool isDynamicParallelCandidate(mlir::scf::ForOp loop, unsigned tileSize0) {
  if (!loop || tileSize0 == 0) {
    return false;
  }
  int64_t tripCount = 0;
  return tileSize0 == static_cast<unsigned>(-1) || !getStaticTripCount(loop, tripCount);
}

static bool isParallelCandidate(mlir::scf::ForOp loop, unsigned tileSize0, int64_t &parallelWork,
                                bool &isDynamicCandidate) {
  isDynamicCandidate = false;
  if (!loop || loop->hasAttr(kReductionLoopAttr) || loop->hasAttr(kNotInnerDimensionBroadcastLoopAttr)) {
    return false;
  }
  if (isDynamicParallelCandidate(loop, tileSize0)) {
    isDynamicCandidate = true;
    parallelWork = 0;
    return true;
  }
  return getStaticParallelTileWork(loop, tileSize0, parallelWork);
}

static bool isStrictPerfectLoopEdge(mlir::scf::ForOp parent, mlir::scf::ForOp child) {
  if (!parent || !child) {
    return false;
  }
  bool sawChild = false;
  for (Operation &op : parent.getBody()->without_terminator()) {
    if (&op == child.getOperation()) {
      if (sawChild) {
        return false;
      }
      sawChild = true;
      continue;
    }
    return false;
  }
  return sawChild;
}

bool canEnableSingleAxisStaticLoop(func::FuncOp kernel) {
  const char *value = std::getenv("AKG_SINGLE_AXIS_STATIC_LOOP");
  if (!value || llvm::StringRef(value) != "1") return false;

  // Static buffers can still have runtime loop bounds.
  auto result = kernel.walk([](scf::ForOp loop) {
    int64_t trips;
    return getStaticTripCount(loop, trips) ? WalkResult::advance() : WalkResult::interrupt();
  });
  return !result.wasInterrupted();
}

bool useSingleAxisStaticLoop(Operation *op) {
  if (!op) return false;
  auto kernel = dyn_cast<func::FuncOp>(op);
  if (!kernel) kernel = op->getParentOfType<func::FuncOp>();
  return kernel && kernel->hasAttr(kSingleAxisStaticLoopAttr);
}

static bool hasStaticRoundPipeline(int64_t tasks, int64_t cores) { return tasks / cores > 1; }

static void collectParallelPrefixDims(ArrayRef<mlir::scf::ForOp> band, ArrayRef<unsigned> tileSizesInt,
                                      SmallVectorImpl<unsigned> &parallelDims) {
  parallelDims.clear();
  if (band.empty() || tileSizesInt.size() < band.size()) {
    return;
  }

  const bool singleAxis = useSingleAxisStaticLoop(band.front());
  int64_t bestWork = 0;
  for (unsigned dim = 0; dim < band.size(); ++dim) {
    int64_t parallelWork = 0;
    bool isDynamicCandidate = false;
    if (isReductionLoop(band[dim])) {
      break;
    }
    if (!isParallelCandidate(band[dim], tileSizesInt[dim], parallelWork, isDynamicCandidate)) {
      break;
    }
    bool hasNextPerfect = dim + 1 < band.size() && isStrictPerfectLoopEdge(band[dim], band[dim + 1]);
    if (!CommonUtils::loopIvFeedsIfCondition(band[dim])) {
      // Honor the solver's choice. Manual and limited-core tiles fall back to the largest task dimension.
      if (!singleAxis) {
        parallelDims.push_back(dim);
      } else if (band[dim]->hasAttr(kParallelAxisAttr)) {
        parallelDims.assign(1, dim);
        return;
      } else if (parallelWork > bestWork) {
        parallelDims.assign(1, dim);
        bestWork = parallelWork;
      }
    }
    if (!hasNextPerfect) {
      break;
    }
  }
}

scf::ForOp collectStaticParallelDispatch(func::FuncOp func, ArrayRef<scf::ForOp> band, ArrayRef<unsigned> outerTiles,
                                         SmallVectorImpl<scf::ForOp> &loops) {
  loops.clear();
  if (band.empty() || (band.front()->getNumResults() != 0 && !isReductionLoopWithIterArgs(band.front()))) {
    return {};
  }
  SmallVector<unsigned, kSmallVectorSizeSix> dims;
  collectParallelPrefixDims(band, outerTiles, dims);
  int64_t totalTiles = 1;
  const int64_t cores = getNpuCoreNum(func);
  if (dims.size() == 1 && useSingleAxisStaticLoop(band.front())) {
    unsigned dim = dims.front();
    int64_t work = 0;
    if (!getStaticParallelTileWork(band[dim], outerTiles[dim], work)) return {};
    // Within each full round (and the separate tail), a unit dispatch tile
    // makes this IV invariant across all serial axes in the task body.
    if (outerTiles[dim] == 1 && band.front()->getNumResults() == 0) loops.push_back(band[dim]);
    return hasStaticRoundPipeline(work, cores) ? band.front() : scf::ForOp{};
  }
  for (unsigned dim : dims) {
    int64_t work = 0;
    if (!getStaticParallelTileWork(band[dim], outerTiles[dim], work)) return {};
    if (work > cores / totalTiles) return band.front();
    totalTiles *= work;
  }
  if (band.front()->getNumResults() != 0) return {};
  for (unsigned dim : dims) {
    if (outerTiles[dim] == 1) {
      loops.push_back(band[dim]);
    }
  }
  return {};
}

static Value emitLoopTripCountInCurrentFunc(Location loc, OpBuilder &builder, mlir::scf::ForOp loop) {
  int64_t staticTripCount = 0;
  if (getStaticTripCount(loop, staticTripCount)) {
    return builder.create<arith::ConstantIndexOp>(loc, staticTripCount);
  }

  Value extent = builder.create<arith::SubIOp>(loc, recreateConstantOrSelf(loop.getUpperBound(), builder),
                                               recreateConstantOrSelf(loop.getLowerBound(), builder));
  return builder.create<arith::CeilDivSIOp>(loc, extent, recreateConstantOrSelf(loop.getStep(), builder));
}

// Bundled params for emitLoopTripCountInTilingFunc to stay under readability-function-size_parameters limit.
struct TripCountEmitParams {
  mutable func::FuncOp tilingFunc;
  mutable func::FuncOp originalKernel;
  mutable mlir::scf::ForOp loop;
  OpBuilder &builder;
};

static LogicalResult emitLoopTripCountInTilingFunc(const TripCountEmitParams &params, Value &tripCount) {
  auto &tilingFunc = params.tilingFunc;
  auto &loop = params.loop;
  auto &builder = params.builder;
  const auto &originalKernel = params.originalKernel;
  int64_t staticTripCount = 0;
  if (getStaticTripCount(loop, staticTripCount)) {
    tripCount = builder.create<arith::ConstantIndexOp>(tilingFunc.getLoc(), staticTripCount);
    return success();
  }

  auto emitCloneBoundFailure = [&tilingFunc](StringRef boundName, const std::string &failureReason) {
    auto diag = tilingFunc.emitError("failed to clone loop ");
    diag << boundName << " when computing runtime parallel tile size";
    if (!failureReason.empty()) {
      diag << ": " << failureReason;
    }
    return failure();
  };

  std::string failureReason;
  Value lb = cloneUpperBoundDefinition(loop.getLowerBound(), originalKernel, tilingFunc, builder, &failureReason);
  if (!lb) {
    return emitCloneBoundFailure("lower bound", failureReason);
  }
  Value ub = cloneUpperBoundDefinition(loop.getUpperBound(), originalKernel, tilingFunc, builder, &failureReason);
  if (!ub) {
    return emitCloneBoundFailure("upper bound", failureReason);
  }
  Value step = cloneUpperBoundDefinition(loop.getStep(), originalKernel, tilingFunc, builder, &failureReason);
  if (!step) {
    return emitCloneBoundFailure("step", failureReason);
  }

  Location loc = tilingFunc.getLoc();
  Value extent = builder.create<arith::SubIOp>(loc, ub, lb);
  tripCount = builder.create<arith::CeilDivSIOp>(loc, extent, step);
  return success();
}

static Value emitTileCountFromTileSize(Location loc, OpBuilder &builder, mlir::scf::ForOp loop, Value tileSize) {
  Value tileCount =
    builder.create<arith::CeilDivSIOp>(loc, emitLoopTripCountInCurrentFunc(loc, builder, loop), tileSize);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  return builder.create<arith::MaxSIOp>(loc, tileCount, one);
}

// Bundled params for computeParallelDimTileSize to stay under readability-function-size_parameters limit.
struct ParallelDimTileParams {
  mutable func::FuncOp tilingFunc;
  mutable func::FuncOp originalKernel;
  mutable mlir::scf::ForOp loop;
  OpBuilder &builder;
  Value coreNum;
  Value one;
};

static LogicalResult computeParallelDimTileSize(const ParallelDimTileParams &params, Value &producedTasks,
                                                Value &tileSize) {
  auto &tilingFunc = params.tilingFunc;
  const auto &originalKernel = params.originalKernel;
  const auto &loop = params.loop;
  auto &builder = params.builder;
  const auto &coreNum = params.coreNum;
  const auto &one = params.one;
  Location loc = tilingFunc.getLoc();
  Value tripCount;
  if (failed(emitLoopTripCountInTilingFunc({tilingFunc, originalKernel, loop, builder}, tripCount))) {
    return failure();
  }

  Value hasEnoughTasks = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::sge, producedTasks, coreNum);
  Value remainingTarget = builder.create<arith::DivSIOp>(loc, coreNum, producedTasks);
  remainingTarget = builder.create<arith::MaxSIOp>(loc, remainingTarget, one);
  Value splitTile = builder.create<arith::CeilDivSIOp>(loc, tripCount, remainingTarget);
  splitTile = builder.create<arith::MaxSIOp>(loc, splitTile, one);
  tileSize = builder.create<arith::SelectOp>(loc, hasEnoughTasks, tripCount, splitTile);
  Value tileCount = builder.create<arith::CeilDivSIOp>(loc, tripCount, tileSize);
  tileCount = builder.create<arith::MaxSIOp>(loc, tileCount, one);
  producedTasks = builder.create<arith::MulIOp>(loc, producedTasks, tileCount);
  return success();
}

// Bundled params for emitParallelOuterTilesForBand to stay under readability-function-size_parameters limit.
struct ParallelOuterTileParams {
  mutable func::FuncOp tilingFunc;
  mutable func::FuncOp originalKernel;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<unsigned> parallelDims;
  OpBuilder &builder;
};

static LogicalResult emitParallelOuterTilesForBand(const ParallelOuterTileParams &params,
                                                   SmallVectorImpl<Value> &outerTileByDim) {
  auto &tilingFunc = params.tilingFunc;
  const auto &originalKernel = params.originalKernel;
  const auto &band = params.band;
  const auto &parallelDims = params.parallelDims;
  auto &builder = params.builder;
  outerTileByDim.assign(band.size(), Value());
  if (parallelDims.empty()) {
    return success();
  }

  Location loc = tilingFunc.getLoc();
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value coreNum = builder.create<arith::ConstantIndexOp>(loc, getNpuCoreNum(originalKernel));
  Value producedTasks = one;

  for (unsigned dim : parallelDims) {
    if (dim >= band.size()) {
      continue;
    }
    Value tileSize;
    if (failed(computeParallelDimTileSize({tilingFunc, originalKernel, band[dim], builder, coreNum, one}, producedTasks,
                                          tileSize))) {
      return failure();
    }
    outerTileByDim[dim] = tileSize;
  }
  return success();
}

static int64_t multiplyAndCapPositive(int64_t lhs, int64_t rhs) {
  if (lhs <= 0 || rhs <= 0) {
    return 1;
  }
  return (lhs > std::numeric_limits<int64_t>::max() / rhs) ? std::numeric_limits<int64_t>::max() : lhs * rhs;
}

std::string formatTilingKeySuffix(int64_t key) {
  std::string keyStr = std::to_string(key);
  return keyStr.size() == 1 ? "0" + keyStr : keyStr;
}

// Helper function to calculate difference between upper and lower bounds
// Returns: (static_diff, dynamic_ub, dynamic_lb)
static std::tuple<std::optional<int64_t>, mlir::Value, mlir::Value> getDifferenceUbAndLb(mlir::scf::ForOp forOp) {
  auto lb = forOp.getLowerBound();
  auto ub = forOp.getUpperBound();

  // Try to get constant values
  auto lbConst = getConstantIndexValue(lb);
  auto ubConst = getConstantIndexValue(ub);
  if (lbConst.has_value() && ubConst.has_value()) {
    // Static case: return constant difference
    return std::make_tuple(ubConst.value() - lbConst.value(), mlir::Value(), mlir::Value());
  }

  // Dynamic case: return ub and lb, let caller create diff in the correct block
  return std::make_tuple(std::nullopt, ub, lb);
}

// Helper function to copy HACC IO attributes from original to destination function
static void copyHaccIOAttrsFrom(func::FuncOp orig, func::FuncOp dst) {
  if (std::optional<ArrayAttr> maybeArray = orig.getArgAttrs()) {
    ArrayAttr arr = *maybeArray;
    unsigned n = std::min<unsigned>(arr.size(), dst.getNumArguments());
    for (unsigned i = 0; i < n; ++i) {
      if (auto dict = dyn_cast_or_null<DictionaryAttr>(arr[i])) {
        SmallVector<NamedAttribute, kSmallVectorSizeFour> attrs;
        attrs.reserve(dict.size());
        std::copy(dict.begin(), dict.end(), std::back_inserter(attrs));
        for (const auto &na : attrs) {
          dst.setArgAttr(i, na.getName(), na.getValue());
        }
      }
    }
  }
}

// Helper function to set tiling key and data argument attributes
static void setTilingKeyAndDataArgAttrs(func::FuncOp func, unsigned keyIdx, unsigned tilingDataIdx, MLIRContext *ctx) {
  auto katName = StringAttr::get(ctx, KernelArgTypeAttr::name);

  auto setArgKernelKind = [&func, &ctx, &katName](unsigned idx, KernelArgType kind) {
    DictionaryAttr old = func.getArgAttrDict(idx);
    SmallVector<NamedAttribute> nas;
    if (old) {
      nas.reserve(old.size() + 1);
      std::copy(old.begin(), old.end(), std::back_inserter(nas));
    }
    auto kat = KernelArgTypeAttr::get(ctx, kind);

    bool replaced = false;
    for (auto &na : nas) {
      if (na.getName() == katName) {
        na = NamedAttribute(katName, kat);
        replaced = true;
        break;
      }
    }
    if (!replaced) {
      nas.emplace_back(katName, kat);
    }

    func.setArgAttrs(idx, DictionaryAttr::get(ctx, nas));
  };

  setArgKernelKind(keyIdx, KernelArgType::kTilingKey);
  setArgKernelKind(tilingDataIdx, KernelArgType::kTilingStruct);
}

// Helper function to trace the source of a dynamic upper bound
// Returns {argIndex, dimIndex} if the upper bound comes from memref.dim(arg, dim)
// Returns {-1, -1} if not found
static std::pair<int, int> traceDynamicUpperBound(Value upperBound, func::FuncOp func) {
  // Check if upperBound is directly from memref.dim
  auto dimOp = upperBound.getDefiningOp<memref::DimOp>();
  if (!dimOp) {
    return {-1, -1};
  }
  Value source = dimOp.getSource();
  Value dimIdx = dimOp.getIndex();

  // Check if source is a function argument
  auto blockArg = dyn_cast<BlockArgument>(source);
  if (!blockArg || blockArg.getOwner() != &func.getBody().front()) {
    return {-1, -1};
  }
  unsigned argIndex = blockArg.getArgNumber();

  // Check if dimIdx is a non-negative constant
  auto constOp = dimIdx.getDefiningOp<arith::ConstantIndexOp>();
  if (!constOp) {
    return {-1, -1};
  }
  int64_t dimValue = constOp.value();
  if (dimValue < 0) {
    return {-1, -1};
  }
  return {static_cast<int>(argIndex), static_cast<int>(dimValue)};
}

static void forwardWrapperLoopResults(Operation *topLoop, Operation *terminator, bool hasIterArgs) {
  if (terminator == nullptr || !hasIterArgs || !isa<mlir::scf::YieldOp>(terminator)) {
    return;
  }
  auto innerLoop = dyn_cast<mlir::scf::ForOp>(topLoop);
  if (!innerLoop || innerLoop.getResults().empty()) {
    return;
  }
  terminator->setOperands(innerLoop.getResults());
}

static void collectDirectChildLoopsInOrder(mlir::scf::ForOp parent, SmallVectorImpl<mlir::scf::ForOp> &children) {
  children.clear();
  Block *body = parent.getBody();
  if (body == nullptr) {
    return;
  }
  for (Operation &op : body->without_terminator()) {
    if (auto childLoop = dyn_cast<mlir::scf::ForOp>(&op)) {
      children.push_back(childLoop);
    }
  }
}

static LogicalResult collectSingleChain(mlir::scf::ForOp root, SmallVectorImpl<mlir::scf::ForOp> &chain) {
  chain.clear();
  for (mlir::scf::ForOp current = root; current;) {
    chain.push_back(current);
    SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> children;
    collectDirectChildLoopsInOrder(current, children);
    if (children.empty()) {
      return success();
    }
    if (children.size() != 1) {
      chain.clear();
      return failure();
    }
    current = children.front();
  }
  return failure();
}

static LogicalResult buildLeafBranchBandPlanForRoot(mlir::scf::ForOp rootLoop, LeafBranchBandPlan &plan) {
  if (!rootLoop) {
    return failure();
  }

  plan = LeafBranchBandPlan{};
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> linearPrefix;
  linearPrefix.push_back(rootLoop);
  mlir::scf::ForOp current = rootLoop;

  while (true) {
    SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> children;
    collectDirectChildLoopsInOrder(current, children);
    if (children.empty()) {
      plan.representativeBand = linearPrefix;
      plan.representativeLeafDim = static_cast<unsigned>(linearPrefix.size() - 1);
      plan.hasLeafBranching = false;
      return success();
    }

    if (children.size() == 1) {
      current = children.front();
      linearPrefix.push_back(current);
      continue;
    }

    plan.branchBands.clear();
    for (mlir::scf::ForOp child : children) {
      SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> branchBand;
      if (failed(collectSingleChain(child, branchBand))) {
        return failure();
      }
      plan.branchBands.push_back(std::move(branchBand));
    }
    auto representativeIt =
      llvm::max_element(plan.branchBands, [](const auto &lhs, const auto &rhs) { return lhs.size() < rhs.size(); });
    if (representativeIt == plan.branchBands.end()) {
      return failure();
    }

    plan.representativeBand = linearPrefix;
    plan.representativeLeafDim = static_cast<unsigned>(linearPrefix.size());
    plan.representativeBand.append(representativeIt->begin(), representativeIt->end());
    plan.hasLeafBranching = true;
    return success();
  }
}

static LogicalResult buildLeafBranchBandPlans(func::FuncOp funcOp, std::vector<LeafBranchBandPlan> &plans,
                                              bool &hasUnsupportedTreeShape) {
  plans.clear();
  hasUnsupportedTreeShape = false;

  Block *body = &funcOp.getBody().front();
  for (Operation &op : *body) {
    auto rootLoop = dyn_cast<mlir::scf::ForOp>(&op);
    if (!rootLoop) {
      continue;
    }

    LeafBranchBandPlan plan;
    if (failed(buildLeafBranchBandPlanForRoot(rootLoop, plan))) {
      hasUnsupportedTreeShape = true;
      plans.clear();
      return success();
    }
    plans.push_back(std::move(plan));
  }

  return success();
}

static void collectRepresentativeBands(ArrayRef<LeafBranchBandPlan> plans,
                                       std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> &bands) {
  bands.clear();
  bands.reserve(plans.size());
  for (const LeafBranchBandPlan &plan : plans) {
    if (!plan.representativeBand.empty()) {
      bands.push_back(plan.representativeBand);
    }
  }
}

static LogicalResult rejectDynamicMultiTopLevelBands(func::FuncOp funcOp, bool isStaticShape,
                                                     ArrayRef<LeafBranchBandPlan> plans) {
  if (isStaticShape || plans.size() <= 1) {
    return success();
  }
  funcOp.emitError("dynamic shape with multiple top-level bands is not supported by NPU auto tiling");
  return failure();
}

static SmallVector<int64_t, kSmallVectorSizeThree> getDynamicVectorCaseMaxTiles(mlir::scf::ForOp loop,
                                                                                int64_t fallback = 0) {
  SmallVector<int64_t, kSmallVectorSizeThree> maxTiles;
  if (auto attr = loop->getAttrOfType<DenseI64ArrayAttr>(kDynamicVectorCaseMaxTilesAttr)) {
    maxTiles.append(attr.asArrayRef().begin(), attr.asArrayRef().end());
  }
  if (maxTiles.empty() && fallback > 0) {
    maxTiles.push_back(fallback);
  }
  return maxTiles;
}

static SmallVector<int64_t, kSmallVectorSizeThree> collectDynamicVectorCaseMaxTiles(
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands) {
  for (const auto &band : bands) {
    for (mlir::scf::ForOp loop : band) {
      auto maxTiles = getDynamicVectorCaseMaxTiles(loop);
      if (!maxTiles.empty()) {
        return maxTiles;
      }
    }
  }
  return {};
}

static void logAllBandTileSizes(const std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> &allBandTileSizes,
                                const std::vector<SmallVector<int, kSmallVectorSizeSix>> &allBandConstraintMaxs,
                                bool isDynamicShape, ArrayRef<int64_t> maxTiles) {
  llvm::dbgs() << "=== All Band Tile Sizes ===\n";
  for (size_t i = 0; i < allBandTileSizes.size(); ++i) {
    llvm::dbgs() << "Band " << i << " tile sizes: [";
    for (size_t j = 0; j < allBandTileSizes[i].size(); ++j) {
      if (j > 0) {
        llvm::dbgs() << ", ";
      }
      if (allBandTileSizes[i][j] == static_cast<unsigned>(-1)) {
        int constraintMax =
          (i < allBandConstraintMaxs.size() && j < allBandConstraintMaxs[i].size()) ? allBandConstraintMaxs[i][j] : 0;
        llvm::dbgs() << "dynamic(max=" << constraintMax << ")";
      } else {
        llvm::dbgs() << allBandTileSizes[i][j];
      }
    }
    llvm::dbgs() << "]\n";
  }
  if (isDynamicShape) {
    llvm::dbgs() << "maxTiles: [";
    llvm::interleaveComma(maxTiles, llvm::dbgs());
    llvm::dbgs() << "]\n";
  }
  llvm::dbgs() << "==========================\n";
}

static LogicalResult calculateTileSizesForBands(func::FuncOp funcOp, bool useAutoTiling, BandTilingOutput output,
                                                size_t &levelToTile, bool enablePto) {
  auto &bandsToUse = output.bandsToUse;
  auto &allBandTileSizes = output.allBandTileSizes;
  auto &allBandConstraintMaxs = output.allBandConstraintMaxs;
  allBandTileSizes.clear();
  allBandConstraintMaxs.clear();

  if (bandsToUse.empty()) {
    return success();
  }

  if (std::any_of(bandsToUse.begin(), bandsToUse.end(),
                  [](const auto &band) { return failed(verifyBandIsNestedChain(band)); })) {
    funcOp.emitError("tile size solver requires nested-chain bands");
    return failure();
  }

  // Determine target (default to NPU)
  std::string target = mlir::kTargetNpu;  // "aicore"
  Attribute processAttr = funcOp->getAttr("process");
  if (processAttr) {
    if (auto stringAttr = dyn_cast<mlir::StringAttr>(processAttr)) {
      target = stringAttr.getValue().str();
    }
  }

  // Determine feature (default empty)
  std::string feature = "";
  Attribute computeCapabilityAttr = funcOp->getAttr("compute_capability");
  if (computeCapabilityAttr) {
    if (auto stringAttr = dyn_cast<mlir::StringAttr>(computeCapabilityAttr)) {
      feature = stringAttr.getValue().str();
    }
  }

  // Determine arch (default empty)
  std::string arch = "";
  Attribute archAttr = funcOp->getAttr("arch");
  if (archAttr) {
    if (auto stringAttr = dyn_cast<mlir::StringAttr>(archAttr)) {
      arch = stringAttr.getValue().str();
    }
  }

  // Check if dynamic shape (for autoTiling, not loop dynamic shape)
  bool isDynamicShape = akgglobal::ShapeAlignTool::getInstance().getFuncArgSizes() > 0;

  if (!useAutoTiling) {
    // If not using auto-tiling, return empty (will be handled by caller)
    return success();
  }

  mlir::akg::BufferAnalysisOptions options;
  countMaxBuffer(funcOp, options);

  // Parse IR and build model graph
  auto initGraph = parseIr(funcOp, bandsToUse);
  initGraph->setHardware(target);
  initGraph->setFeature(feature);
  initGraph->setArch(arch);
  initGraph->setIsDynamicShape(isDynamicShape);
  initGraph->setTilingMode("auto");

  // Strategy construction uses a diagnostic-only interface. Propagate its
  // errors before the solver can synthesize defaults for an incomplete plan.
  bool strategyError = false;
  auto modelGraph = [&] {
    const auto thread = std::this_thread::get_id();
    ScopedDiagnosticHandler handler(funcOp.getContext(), [&](Diagnostic &diagnostic) {
      if (thread == std::this_thread::get_id() && diagnostic.getSeverity() == DiagnosticSeverity::Error)
        strategyError = true;
      return failure();  // Forward the diagnostic to the caller's handler.
    });
    return buildModelGraph(initGraph, enablePto);
  }();
  if (strategyError) return failure();
  auto solver = getHeuristicTilingSolver(modelGraph);
  levelToTile = modelGraph->levelToTile;

  // Calculate tile sizes for each band (with constraint max for dynamic shapes)
  for (size_t bandIdx = 0; bandIdx < bandsToUse.size(); ++bandIdx) {
    SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> curBand = bandsToUse[bandIdx];
    SmallVector<unsigned, kSmallVectorSizeSix> bandTileSizes;
    SmallVector<int, kSmallVectorSizeSix> bandConstraintMaxs;

    for (size_t level = 0; level < levelToTile; ++level) {
      getTileSizeWithSolver(solver, curBand, &bandTileSizes, &bandConstraintMaxs, TilingTaskDesc(bandIdx, level));
    }

    allBandTileSizes.push_back(bandTileSizes);
    allBandConstraintMaxs.push_back(bandConstraintMaxs);
  }

  SmallVector<int64_t, kSmallVectorSizeThree> maxTiles =
    isDynamicShape ? collectDynamicVectorCaseMaxTiles(bandsToUse) : SmallVector<int64_t, kSmallVectorSizeThree>{};
  logAllBandTileSizes(allBandTileSizes, allBandConstraintMaxs, isDynamicShape, maxTiles);

  return success();
}

// Helper function to get or create constant (for use in static functions)
static Value getOrCreateConstantStatic(Location loc, int64_t value, OpBuilder &builder,
                                       std::map<int64_t, Value> &constantCache) {
  auto it = constantCache.find(value);
  if (it != constantCache.end()) {
    if (auto constOp = it->second.getDefiningOp<mlir::arith::ConstantIndexOp>()) {
      if (constOp.value() == value) {
        return it->second;
      }
    }
    constantCache.erase(it);
  }
  Value constVal = builder.create<mlir::arith::ConstantIndexOp>(loc, value);
  if (auto constOp = constVal.getDefiningOp<mlir::arith::ConstantIndexOp>()) {
    if (constOp.value() == value) {
      constantCache[value] = constVal;
    }
  }
  return constVal;
}

// Helper to recreate constant at current insertion point, or return original value
static Value recreateConstantOrSelf(Value v, OpBuilder &builder) {
  if (!v) {
    return v;
  }

  // If it's a constant, always recreate it at builder's current insertion point
  // This ensures constants are defined before they're used
  if (auto constOp = v.getDefiningOp<arith::ConstantIndexOp>()) {
    return builder.create<arith::ConstantIndexOp>(v.getLoc(), constOp.value());
  }
  if (auto constOp = v.getDefiningOp<arith::ConstantOp>()) {
    return builder.clone(*constOp)->getResult(0);
  }

  // For non-constant values, return as-is
  return v;
}

// Helper function to construct tiled loop structure
// Bundled params for constructTiledLoopStatic to stay under readability-function-size_parameters limit.
struct ConstructTiledLoopParams {
  mutable mlir::scf::ForOp rootScfForOp;
  unsigned width;
  MutableArrayRef<mlir::scf::ForOp> tiledLoops;
  OpBuilder &builder;
  std::map<int64_t, Value> &constantCache;
};

static void constructTiledLoopStatic(const ConstructTiledLoopParams &params) {
  auto &rootScfForOp = params.rootScfForOp;
  auto &builder = params.builder;
  auto &constantCache = params.constantCache;
  const auto &width = params.width;
  const auto &tiledLoops = params.tiledLoops;
  mlir::Location loc = rootScfForOp.getLoc();
  mlir::Operation *topLoop = rootScfForOp.getOperation();

  // Get original init args - used for ALL wrapper loops during initial construction
  // The correct init args chaining will be established when bounds are replaced
  auto origInits = rootScfForOp.getInitArgs();
  bool hasIterArgs = !origInits.empty();

  // Create width number of nested loops (from innermost to outermost)
  for (unsigned i = 0; i < width; ++i) {
    builder.setInsertionPoint(topLoop);

    mlir::Value c0 = getOrCreateConstantStatic(loc, 0, builder, constantCache);
    mlir::Value c1 = getOrCreateConstantStatic(loc, 1, builder, constantCache);

    // All loops use original init args during construction
    // This ensures SSA validity - origInits are defined outside all loops
    // The correct iter_args chaining is established in replaceLoopWithNewBounds
    ValueRange inits = hasIterArgs ? origInits : ValueRange{};

    // CRITICAL: Must provide explicit body builder to ensure yield terminator is created
    // Without this, scf.for may create an empty body without terminator
    auto wrapperLoop = builder.create<mlir::scf::ForOp>(
      loc, c0, c0, c1, inits,
      [](mlir::OpBuilder &nestedBuilder, mlir::Location nestedLoc, mlir::Value /* iv */, mlir::ValueRange iterArgs) {
        // Create yield with iter args (pass through by default)
        nestedBuilder.create<mlir::scf::YieldOp>(nestedLoc, iterArgs);
      });

    // Insert topLoop before the terminator in wrapperLoop's body
    auto *terminator = wrapperLoop.getBody()->getTerminator();
    mlir::Block::iterator insertLoc =
      (terminator != nullptr) ? terminator->getIterator() : wrapperLoop.getBody()->end();
    wrapperLoop.getBody()->getOperations().splice(insertLoc, topLoop->getBlock()->getOperations(), topLoop);

    // CRITICAL: Update yield to use inner loop's results (for loops with iter_args)
    // This ensures value flow: inner.results -> outer.yield -> outer.results
    forwardWrapperLoopResults(topLoop, terminator, hasIterArgs);

    tiledLoops[width - 1 - i] = wrapperLoop;
    topLoop = wrapperLoop.getOperation();
  }
}

// Create the block-id iteration space directly in the form consumed by the backend.
static Operation *createParallelMapLoop(func::FuncOp funcOp, scf::ForOp bandRoot, int64_t useCore, OpBuilder &builder) {
  if (!bandRoot || useCore <= 0) {
    return nullptr;
  }
  OpBuilder::InsertionGuard guard(builder);
  Location loc = bandRoot.getLoc();
  builder.setInsertionPoint(bandRoot);
  Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value c1 = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value core = builder.create<arith::ConstantIndexOp>(loc, useCore);
  auto mapLoop = builder.create<scf::ForallOp>(
    loc, ArrayRef<OpFoldResult>{c0}, ArrayRef<OpFoldResult>{core}, ArrayRef<OpFoldResult>{c1}, ValueRange{},
    builder.getArrayAttr({hivm::HIVMBlockMappingAttr::get(builder.getContext())}));
  funcOp->setAttr(kBlockDimAttr, builder.getI64IntegerAttr(useCore));
  bandRoot->moveBefore(mapLoop.getBody()->getTerminator());
  return mapLoop.getOperation();
}

static Value getParallelMapInductionVar(Operation *loop) {
  return cast<scf::ForallOp>(loop).getInductionVars().front();
}

// Bundled params for buildParallelTileCoordMap to stay under readability-function-size_parameters limit.
struct ParallelTileCoordMapParams {
  ArrayRef<unsigned> parallelDims;
  ArrayRef<Value> tileCountsByDim;
  Operation *parallelMapLoop = nullptr;
  mutable mlir::scf::ForOp parallelTileLoop;
  mutable mlir::scf::ForOp insertBeforeLoop;
  OpBuilder &builder;
  Value linearTaskId;
  bool preserveOuterOverflow = false;
};

static Value decodeParallelTileCoord(Location loc, OpBuilder &builder, Value remaining, Value tileCount,
                                     AffineMap remMap, bool preserveOverflow) {
  if (preserveOverflow) {
    return remaining;
  }
  if (auto tileCountConst = getConstantIndexValue(tileCount); tileCountConst && *tileCountConst == 1) {
    return builder.create<arith::ConstantIndexOp>(loc, 0);
  }
  return builder.create<affine::AffineApplyOp>(loc, remMap, ValueRange{remaining, tileCount});
}

static void buildParallelTileCoordMap(const ParallelTileCoordMapParams &params,
                                      SmallVectorImpl<Value> &parallelTileCoordByDim) {
  const auto &parallelDims = params.parallelDims;
  const auto &tileCountsByDim = params.tileCountsByDim;
  mlir::scf::ForOp insertBeforeLoop = params.insertBeforeLoop;
  const auto &parallelMapLoop = params.parallelMapLoop;
  auto &parallelTileLoop = params.parallelTileLoop;
  auto &builder = params.builder;
  Value remaining = params.linearTaskId;
  if ((!remaining && (!parallelMapLoop || !parallelTileLoop)) || !insertBeforeLoop || parallelDims.empty()) {
    return;
  }

  OpBuilder::InsertionGuard guard(builder);
  mlir::Location loc = insertBeforeLoop.getLoc();
  builder.setInsertionPoint(insertBeforeLoop);
  if (!remaining) {
    AffineExpr taskLoopExpr = builder.getAffineDimExpr(0);
    AffineExpr mapLoopExpr = builder.getAffineDimExpr(1);
    auto taskIdMap = AffineMap::get(2, 0, taskLoopExpr + mapLoopExpr, builder.getContext());
    remaining = builder.create<affine::AffineApplyOp>(
      loc, taskIdMap, ValueRange{parallelTileLoop.getInductionVar(), getParallelMapInductionVar(parallelMapLoop)});
  }
  AffineExpr remainingExpr = builder.getAffineDimExpr(0);
  AffineExpr tileCountExpr = builder.getAffineSymbolExpr(0);
  auto remMap = AffineMap::get(1, 1, remainingExpr % tileCountExpr, builder.getContext());
  auto divMap = AffineMap::get(1, 1, remainingExpr.floorDiv(tileCountExpr), builder.getContext());
  for (int64_t pos = static_cast<int64_t>(parallelDims.size()) - 1; pos >= 0; --pos) {
    unsigned dim = parallelDims[static_cast<size_t>(pos)];
    if (dim >= tileCountsByDim.size() || dim >= parallelTileCoordByDim.size()) {
      continue;
    }
    Value tileCount = tileCountsByDim[dim];
    if (!tileCount) {
      continue;
    }
    parallelTileCoordByDim[dim] =
      decodeParallelTileCoord(loc, builder, remaining, tileCount, remMap, pos == 0 && params.preserveOuterOverflow);
    if (pos > 0) {
      remaining = builder.create<affine::AffineApplyOp>(loc, divMap, ValueRange{remaining, tileCount});
    }
  }
}

// Bundled params for createParallelTileLoop to stay under readability-function-size_parameters limit.
struct ParallelTileLoopParams {
  Operation *mapLoop;
  mutable mlir::scf::ForOp bandRoot;
  Value totalTiles;
  int64_t useCore;
  OpBuilder &builder;
};

static mlir::scf::ForOp createParallelTileLoop(const ParallelTileLoopParams &params) {
  const auto &mapLoop = params.mapLoop;
  auto &bandRoot = params.bandRoot;
  const auto &totalTiles = params.totalTiles;
  const auto &useCore = params.useCore;
  auto &builder = params.builder;
  if (!mapLoop || !bandRoot || !totalTiles || useCore <= 0) {
    return {};
  }

  OpBuilder::InsertionGuard guard(builder);
  mlir::Location loc = bandRoot.getLoc();
  builder.setInsertionPoint(bandRoot);
  Value c0 = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value step = builder.create<arith::ConstantIndexOp>(loc, useCore);
  AffineExpr taskNumExpr = builder.getAffineDimExpr(0);
  AffineExpr mapLoopExpr = builder.getAffineDimExpr(1);
  auto taskUbMap = AffineMap::get(2, 0, taskNumExpr - mapLoopExpr, builder.getContext());
  Value taskUb =
    builder.create<affine::AffineApplyOp>(loc, taskUbMap, ValueRange{totalTiles, getParallelMapInductionVar(mapLoop)});
  auto tileLoop =
    builder.create<mlir::scf::ForOp>(loc, c0, taskUb, step, ValueRange{},
                                     [](mlir::OpBuilder &nestedBuilder, mlir::Location nestedLoc, mlir::Value,
                                        mlir::ValueRange) { nestedBuilder.create<mlir::scf::YieldOp>(nestedLoc); });
  // The UB model assumes double buffering; only multi-task dispatch has a next tile.
  tileLoop->setAttr("pipeline", builder.getI64IntegerAttr(2));
  bandRoot->moveBefore(tileLoop.getBody()->getTerminator());
  return tileLoop;
}

// Bundled input params for createParallelMapAndTileLoop to stay under readability-function-size_parameters limit.
struct ParallelMapTileInput {
  mutable func::FuncOp funcOp;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  ArrayRef<unsigned> parallelDims;
  bool useRuntimeTileCounts;
  OpBuilder &builder;
};

// Bundled output params for createParallelMapAndTileLoop.
struct ParallelMapTileOutput {
  Operation *&parallelMapLoop;
  mlir::scf::ForOp &parallelTileLoop;
  SmallVectorImpl<Value> &parallelTileCoordByDim;
  int64_t &parallelUseCore;
};

struct ParallelTileCountState {
  SmallVectorImpl<Value> &tileCountsByDim;
  Value &totalTilesValue;
  int64_t &totalTiles;
};

static void collectParallelTileCounts(const ParallelMapTileInput &in, int64_t coreNum, mlir::Location loc,
                                      ParallelTileCountState state) {
  const auto &band = in.band;
  const auto &tileSizeValues = in.tileSizeValues;
  const auto &tileSizesInt = in.tileSizesInt;
  const auto &parallelDims = in.parallelDims;
  const auto &useRuntimeTileCounts = in.useRuntimeTileCounts;
  auto &builder = in.builder;
  auto &tileCountsByDim = state.tileCountsByDim;
  auto &totalTilesValue = state.totalTilesValue;
  auto &totalTiles = state.totalTiles;
  for (unsigned dim : parallelDims) {
    if (dim >= band.size() || dim >= tileSizesInt.size() || tileSizesInt[dim] == 0) {
      continue;
    }
    if (useRuntimeTileCounts) {
      if (dim >= tileSizeValues.size() || !tileSizeValues[dim]) {
        continue;
      }
      tileCountsByDim[dim] = emitTileCountFromTileSize(loc, builder, band[dim], tileSizeValues[dim]);
      totalTilesValue = builder.create<arith::MulIOp>(loc, totalTilesValue, tileCountsByDim[dim]);
    } else {
      int64_t tileCount = 0;
      if (tileSizesInt[dim] == static_cast<unsigned>(-1) ||
          !getStaticParallelTileWork(band[dim], tileSizesInt[dim], tileCount)) {
        tileCount = coreNum;
      }
      tileCountsByDim[dim] = builder.create<arith::ConstantIndexOp>(loc, std::max<int64_t>(tileCount, 1));
      totalTiles = multiplyAndCapPositive(totalTiles, std::max<int64_t>(tileCount, 1));
    }
    band[dim]->setAttr(kParallelAxisAttr, builder.getUnitAttr());
  }
}

static int64_t createStaticDispatch(const ParallelMapTileInput &in, ParallelMapTileOutput &out, int64_t totalTiles) {
  OpBuilder &builder = in.builder;
  OpBuilder::InsertionGuard guard(builder);
  scf::ForOp root = in.band.front();
  Location loc = root.getLoc();
  builder.setInsertionPoint(root);
  const int64_t cores = out.parallelUseCore;
  Value core = getParallelMapInductionVar(out.parallelMapLoop);
  Value zero = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value rounds = builder.create<arith::ConstantIndexOp>(loc, totalTiles / cores);
  Value one = builder.create<arith::ConstantIndexOp>(loc, 1);
  auto loop = builder.create<scf::ForOp>(loc, zero, rounds, one);
  if (hasStaticRoundPipeline(totalTiles, cores)) loop->setAttr("pipeline", builder.getI64IntegerAttr(2));
  root->moveBefore(loop.getBody()->getTerminator());
  builder.setInsertionPoint(root);
  auto tileMap = AffineMap::get(2, 0, builder.getAffineDimExpr(0) * cores + builder.getAffineDimExpr(1));
  out.parallelTileCoordByDim[in.parallelDims.front()] =
    builder.create<affine::AffineApplyOp>(loc, tileMap, ValueRange{loop.getInductionVar(), core});
  out.parallelTileLoop = loop;
  return totalTiles % cores;
}

// Wait until the entire band is tiled so the extra iteration includes every leaf.
static void emitStaticDispatchTail(scf::ForOp loop, int64_t extraCores) {
  if (!extraCores) return;
  OpBuilder builder(loop);
  builder.setInsertionPointAfter(loop);
  Location loc = loop.getLoc();
  Value core = getParallelMapInductionVar(loop->getParentOp());
  Value limit = builder.create<arith::ConstantIndexOp>(loc, extraCores);
  Value active = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, core, limit);
  auto tail = builder.create<scf::IfOp>(loc, active, /*withElseRegion=*/false);
  builder.setInsertionPointToStart(tail.thenBlock());
  IRMapping mapping;
  mapping.map(loop.getInductionVar(), loop.getUpperBound());
  for (Operation &op : loop.getBody()->without_terminator()) builder.clone(op, mapping);
}

static int64_t createParallelMapAndTileLoop(const ParallelMapTileInput &in, ParallelMapTileOutput out) {
  const auto &funcOp = in.funcOp;
  const auto &band = in.band;
  const auto &parallelDims = in.parallelDims;
  const auto &useRuntimeTileCounts = in.useRuntimeTileCounts;
  auto &builder = in.builder;
  auto &parallelMapLoop = out.parallelMapLoop;
  auto &parallelTileLoop = out.parallelTileLoop;
  auto &parallelTileCoordByDim = out.parallelTileCoordByDim;
  auto &parallelUseCore = out.parallelUseCore;
  parallelMapLoop = nullptr;
  parallelTileLoop = mlir::scf::ForOp();
  parallelUseCore = 0;
  parallelTileCoordByDim.assign(band.size(), Value());
  if (band.empty()) {
    return 0;
  }

  mlir::scf::ForOp root = band.front();
  if (root.getNumResults() != 0 && !isReductionLoopWithIterArgs(root)) {
    return 0;
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(root);

  int64_t coreNum = getNpuCoreNum(funcOp);
  mlir::Location loc = root.getLoc();
  SmallVector<Value, kSmallVectorSizeSix> tileCountsByDim(band.size(), Value());
  Value totalTilesValue;
  int64_t totalTiles = 1;
  if (useRuntimeTileCounts) {
    totalTilesValue = builder.create<arith::ConstantIndexOp>(loc, 1);
  }

  collectParallelTileCounts(in, coreNum, loc, {tileCountsByDim, totalTilesValue, totalTiles});

  if (!useRuntimeTileCounts) {
    totalTilesValue = builder.create<arith::ConstantIndexOp>(loc, totalTiles);
  }
  parallelUseCore =
    parallelDims.empty() ? 1 : (useRuntimeTileCounts ? coreNum : std::min<int64_t>(coreNum, totalTiles));
  parallelMapLoop = createParallelMapLoop(funcOp, root, parallelUseCore, builder);
  if (!parallelMapLoop || parallelDims.empty()) {
    return 0;
  }

  if (useRuntimeTileCounts || totalTiles <= parallelUseCore) {
    buildParallelTileCoordMap({parallelDims, tileCountsByDim, parallelMapLoop, parallelTileLoop, root, builder,
                               getParallelMapInductionVar(parallelMapLoop), useRuntimeTileCounts},
                              parallelTileCoordByDim);
    return 0;
  }
  if (useSingleAxisStaticLoop(root)) return createStaticDispatch(in, out, totalTiles);
  parallelTileLoop = createParallelTileLoop({parallelMapLoop, root, totalTilesValue, parallelUseCore, builder});
  buildParallelTileCoordMap({parallelDims, tileCountsByDim, parallelMapLoop, parallelTileLoop, root, builder, Value()},
                            parallelTileCoordByDim);
  return 0;
}

// Build the LoopBounds for a no-split origLoop at the requested level.
// `dropReductionInits` is honored only on wrapper levels (FirstLevel/Middle); the point level
// always keeps `origLoop.getInitArgs()` so per-iteration reduction semantics are preserved.
// `prevLoop` is only consulted for non-FirstLevel/non-reduction inits.
static LoopBounds buildNoSplitBounds(const BuildContext &bc, const NoSplitBoundsParams &params) {
  auto &builder = bc.builder;
  auto &origLoop = params.origLoop;
  const auto &kind = params.kind;
  LoopBounds bounds;
  if (kind == NoSplitKind::Point) {
    bounds.lb = recreateConstantOrSelf(origLoop.getLowerBound(), builder);
    bounds.ub = recreateConstantOrSelf(origLoop.getUpperBound(), builder);
    bounds.step = recreateConstantOrSelf(origLoop.getStep(), builder);
  } else {
    const auto &loc = bc.loc;
    auto &constantCache = bc.constantCache;
    bounds.lb = getOrCreateConstantStatic(loc, 0, builder, constantCache);
    bounds.ub = getOrCreateConstantStatic(loc, 1, builder, constantCache);
    bounds.step = getOrCreateConstantStatic(loc, 1, builder, constantCache);
  }
  if (isReductionLoop(origLoop)) {
    const auto &dropReductionInits = params.dropReductionInits;
    bounds.inits =
      (kind == NoSplitKind::Point || !dropReductionInits) ? ValueRange(origLoop.getInitArgs()) : ValueRange{};
  } else {
    auto &prevLoop = params.prevLoop;
    bounds.inits =
      (kind == NoSplitKind::FirstLevel) ? ValueRange(origLoop.getInitArgs()) : ValueRange(prevLoop.getResults());
  }
  return bounds;
}

// Helper: Create bounds for first level tile loop
static LoopBounds createFirstLevelTileLoopBounds(const BuildContext &bc, const FirstLevelTileBoundsParams &params) {
  const auto &loc = bc.loc;
  auto &builder = bc.builder;
  auto &constantCache = bc.constantCache;
  auto &origLoop = params.origLoop;
  const auto &tilesizeInt = params.tilesizeInt;
  const auto &dynamicTileCoreNum = params.dynamicTileCoreNum;
  const auto &useRuntimeTileCount = params.useRuntimeTileCount;
  if (isNoSplitLoop(origLoop)) {
    const auto &dropFirstLevelReductionIterArgs = params.dropFirstLevelReductionIterArgs;
    return buildNoSplitBounds(bc,
                              {origLoop, {} /* prevLoop */, NoSplitKind::FirstLevel, dropFirstLevelReductionIterArgs});
  }

  LoopBounds bounds;
  Value origUb = origLoop.getUpperBound();

  // lb = 0
  bounds.lb = getOrCreateConstantStatic(loc, 0, builder, constantCache);

  // Determine if this is a dynamic axis by checking origUb
  auto origUbConst = getConstantIndexValue(origUb);

  if (useRuntimeTileCount) {
    const auto &tilesize = params.tilesize;
    bounds.ub = emitTileCountFromTileSize(loc, builder, origLoop, tilesize);
  } else if (origUbConst && tilesizeInt != static_cast<unsigned>(-1) && tilesizeInt != 0) {
    // Static axis with known tilesize: compute ceildiv statically
    // Use tilesizeInt (original unsigned value) instead of trying to extract from Value
    int64_t numBlocks = (origUbConst.value() + tilesizeInt - 1) / tilesizeInt;
    bounds.ub = getOrCreateConstantStatic(loc, numBlocks, builder, constantCache);
  } else {
    // Dynamic axis: tilesize is computed as ceildiv(origUb, coreNum).
    bounds.ub = getOrCreateConstantStatic(loc, dynamicTileCoreNum, builder, constantCache);
  }

  // step = 1
  bounds.step = getOrCreateConstantStatic(loc, 1, builder, constantCache);
  bounds.inits = origLoop.getInitArgs();

  return bounds;
}

// A partial outer transpose tile can contain fewer subtiles than a full one.
// Visiting the excess subtiles would vectorize an empty scalar iteration space.
static Value getTransposeSubtileCount(const BuildContext &bc, const MiddleLevelTileBoundsParams &params,
                                      int64_t outerSize, int64_t innerSize) {
  auto constant = [&](int64_t n) { return getOrCreateConstantStatic(bc.loc, n, bc.builder, bc.constantCache); };
  assert(innerSize != 0 && "constant inner tile size must be nonzero");
  int64_t fullCount = (outerSize + innerSize - 1) / innerSize;
  auto loop = params.origLoop;
  auto extent = getConstantIndexValue(loop.getUpperBound());
  if (!params.outerTileCoord || !extent || *extent <= 0 || outerSize <= 0 || innerSize < 0 ||
      getConstantIndexValue(loop.getLowerBound()) != 0 || getConstantIndexValue(loop.getStep()) != 1 ||
      loop.getNumResults() != 0 || isReductionLoop(loop))
    return constant(fullCount);
  int64_t tail = *extent % outerSize;
  int64_t tailCount = ceilDivPositive(tail, innerSize);
  if (tail == 0 || tailCount == fullCount) return constant(fullCount);
  auto func = loop->getParentOfType<func::FuncOp>();
  if (!func || !func->hasAttr(kOperatorTypeStr) || CommonUtils::getOperatorType(func) != OperatorTemplate::Transpose)
    return constant(fullCount);
  Value last = constant(*extent / outerSize);
  Value isLast = bc.builder.create<arith::CmpIOp>(bc.loc, arith::CmpIPredicate::eq, params.outerTileCoord, last);
  return bc.builder.create<arith::SelectOp>(bc.loc, isLast, constant(tailCount), constant(fullCount));
}

// Helper: Create bounds for middle level tile loop
static LoopBounds createMiddleLevelTileLoopBounds(const BuildContext &bc, const MiddleLevelTileBoundsParams &params) {
  const auto &loc = bc.loc;
  auto &builder = bc.builder;
  auto &constantCache = bc.constantCache;
  auto &prevLoop = params.prevLoop;
  auto &origLoop = params.origLoop;
  const auto &curTilesize = params.curTilesize;
  const auto &prevTilesize = params.prevTilesize;
  if (isNoSplitLoop(origLoop)) {
    const auto &escapeReduceIterArgs = params.escapeReduceIterArgs;
    // Drop reduction inits on the middle level unless this loop's results escape and we want
    // sinkReduceLoopResultsToMiddleLevel to consume them.
    bool dropReductionInits = origLoop.getNumResults() == 0 || !escapeReduceIterArgs;
    return buildNoSplitBounds(bc, {origLoop, prevLoop, NoSplitKind::Middle, dropReductionInits});
  }

  LoopBounds bounds;
  bounds.lb = getOrCreateConstantStatic(loc, 0, builder, constantCache);

  // ub = ceildiv(previous tile size, current tile size)
  auto prevConst = getConstantIndexValue(prevTilesize);
  auto curConst = getConstantIndexValue(curTilesize);
  if (prevTilesize == curTilesize) {
    bounds.ub = getOrCreateConstantStatic(loc, 1, builder, constantCache);
  } else if (prevConst && curConst && curConst.value() != 0) {
    bounds.ub = getTransposeSubtileCount(bc, params, *prevConst, *curConst);
  } else {
    // curTilesize is dynamic: compute ceildiv dynamically
    auto ceildivMap =
      AffineMap::get(1, 1, builder.getAffineDimExpr(0).ceilDiv(builder.getAffineSymbolExpr(0)), builder.getContext());
    bounds.ub = builder.create<mlir::affine::AffineApplyOp>(
      loc, ceildivMap, ValueRange{recreateConstantOrSelf(prevTilesize, builder), curTilesize});
  }

  // step = 1
  bounds.step = getOrCreateConstantStatic(loc, 1, builder, constantCache);

  bounds.inits = prevLoop.getResults();
  return bounds;
}

static bool collectStaticFullPointTileSizes(mlir::scf::ForOp origLoop, ArrayRef<std::pair<Value, Value>> levelInfo,
                                            SmallVectorImpl<int64_t> &tileSizes) {
  tileSizes.clear();
  if (!origLoop || isReductionLoop(origLoop) || levelInfo.empty()) {
    return false;
  }

  std::optional<int64_t> origLb = getConstantIndexValue(origLoop.getLowerBound());
  std::optional<int64_t> origUb = getConstantIndexValue(origLoop.getUpperBound());
  std::optional<int64_t> origStep = getConstantIndexValue(origLoop.getStep());
  if (!origLb || !origUb || !origStep || *origLb != 0 || *origStep != 1 || *origUb <= *origLb) {
    return false;
  }

  tileSizes.reserve(levelInfo.size());
  for (const auto &entry : levelInfo) {
    const auto &tileSizeValue = entry.second;
    std::optional<int64_t> tileSize = getConstantIndexValue(tileSizeValue);
    if (!tileSize || *tileSize <= 0) {
      tileSizes.clear();
      return false;
    }
    tileSizes.push_back(*tileSize);
  }

  int64_t extent = *origUb - *origLb;
  if (extent % tileSizes.front() != 0) {
    return false;
  }
  for (size_t i = 1; i < tileSizes.size(); ++i) {
    if (tileSizes[i - 1] % tileSizes[i] != 0) {
      return false;
    }
  }
  return true;
}

// Bundled params for createFullTilePointBound to stay under readability-function-size_parameters limit.
struct FullTilePointBoundParams {
  mlir::Location loc;
  ArrayRef<std::pair<Value, Value>> levelInfo;
  ArrayRef<int64_t> tileSizes;
  int64_t offset;
  OpBuilder &builder;
};

static Value createFullTilePointBound(const FullTilePointBoundParams &params) {
  const auto &loc = params.loc;
  const auto &levelInfo = params.levelInfo;
  const auto &tileSizes = params.tileSizes;
  const auto &offset = params.offset;
  auto &builder = params.builder;
  MLIRContext *context = builder.getContext();
  SmallVector<Value, kSmallVectorSizeEight> operands;
  operands.reserve(levelInfo.size());
  AffineExpr expr = builder.getAffineConstantExpr(offset);
  for (auto [idx, entry] : llvm::enumerate(levelInfo)) {
    operands.push_back(entry.first);
    expr = expr + builder.getAffineDimExpr(static_cast<unsigned>(idx)) * tileSizes[idx];
  }
  auto map = AffineMap::get(static_cast<unsigned>(levelInfo.size()), 0 /* symbolCount */, expr, context);
  return builder.create<mlir::affine::AffineApplyOp>(loc, map, operands);
}

// Helper: Create bounds for point loop
static LoopBounds createPointLoopBounds(const BuildContext &bc, mlir::scf::ForOp origLoop,
                                        ArrayRef<std::pair<Value, Value>> levelInfo, mlir::scf::ForOp prevLoop) {
  const auto &loc = bc.loc;
  auto &builder = bc.builder;
  auto &constantCache = bc.constantCache;
  if (isNoSplitLoop(origLoop)) {
    constexpr bool dropReductionInits = false;
    return buildNoSplitBounds(bc, {origLoop, prevLoop, NoSplitKind::Point, dropReductionInits});
  }

  LoopBounds bounds;
  SmallVector<int64_t, kSmallVectorSizeFour> fullTileSizes;
  if (collectStaticFullPointTileSizes(origLoop, levelInfo, fullTileSizes)) {
    int64_t origUb = *getConstantIndexValue(origLoop.getUpperBound());
    if (fullTileSizes.back() == origUb) {
      bounds.lb = recreateConstantOrSelf(origLoop.getLowerBound(), builder);
      bounds.ub = recreateConstantOrSelf(origLoop.getUpperBound(), builder);
    } else {
      bounds.lb = createFullTilePointBound({loc, levelInfo, fullTileSizes, 0 /* offset */, builder});
      bounds.ub = createFullTilePointBound({loc, levelInfo, fullTileSizes, fullTileSizes.back(), builder});
    }
    bounds.step = getOrCreateConstantStatic(loc, 1, builder, constantCache);
    bounds.inits = prevLoop.getResults();
    return bounds;
  }

  Value origUb = origLoop.getUpperBound();
  Value clampedOrigUb = recreateConstantOrSelf(origUb, builder);
  SmallVector<Value, kSmallVectorSizeEight> operands;
  operands.reserve(levelInfo.size() * kSmallVectorSizeTwo + kSmallVectorSizeOne);
  for (const auto &entry : levelInfo) {
    const auto &iv = entry.first;
    operands.push_back(iv);
  }
  operands.push_back(clampedOrigUb);
  for (const auto &entry : levelInfo) {
    const auto &tileSize = entry.second;
    operands.push_back(tileSize);
  }

  auto levels = static_cast<unsigned>(levelInfo.size());
  AffineExpr lbExpr = builder.getAffineConstantExpr(0);
  AffineExpr origUbExpr = builder.getAffineDimExpr(levels);
  SmallVector<AffineExpr, kSmallVectorSizeFour> ubExprs{origUbExpr};
  for (unsigned k = 0; k < levels; ++k) {
    lbExpr = lbExpr + builder.getAffineDimExpr(k) * builder.getAffineSymbolExpr(k);
    ubExprs.push_back(lbExpr + builder.getAffineSymbolExpr(k));
  }

  SmallVector<AffineExpr, kSmallVectorSizeTwo> lbExprs{lbExpr, origUbExpr};
  auto lbMap = AffineMap::get(levels + 1, levels, lbExprs, builder.getContext());
  bounds.lb = builder.create<mlir::affine::AffineMinOp>(loc, lbMap, operands);

  auto ubMap = AffineMap::get(levels + 1, levels, ubExprs, builder.getContext());
  bounds.ub = builder.create<mlir::affine::AffineMinOp>(loc, ubMap, operands);

  // step = 1
  bounds.step = getOrCreateConstantStatic(loc, 1, builder, constantCache);
  bounds.inits = prevLoop.getResults();

  return bounds;
}

// Helper: Replace loop with new bounds (create new loop, move body, replace old)
static mlir::scf::ForOp replaceLoopWithNewBounds(mlir::scf::ForOp oldLoop, const LoopBounds &bounds, mlir::Location loc,
                                                 OpBuilder &builder) {
  builder.setInsertionPoint(oldLoop);

  // Create new loop with explicit body builder to ensure yield is created
  auto newLoop = builder.create<mlir::scf::ForOp>(
    loc, bounds.lb, bounds.ub, bounds.step, bounds.inits,
    [](mlir::OpBuilder &nestedBuilder, mlir::Location nestedLoc, mlir::Value /* iv */, mlir::ValueRange iterArgs) {
      // Create default yield - will be updated later with correct operands
      nestedBuilder.create<mlir::scf::YieldOp>(nestedLoc, iterArgs);
    });

  auto *oldBody = oldLoop.getBody();
  auto *newBody = newLoop.getBody();

  // CRITICAL: Replace uses of old IV and old region iter args BEFORE saving yield operands
  // This ensures that yield operands reference the new loop's values after replacement
  oldLoop.getInductionVar().replaceAllUsesWith(newLoop.getInductionVar());
  for (auto [oldArg, newArg] : llvm::zip(oldLoop.getRegionIterArgs(), newLoop.getRegionIterArgs())) {
    oldArg.replaceAllUsesWith(newArg);
  }
  if (newLoop.getRegionIterArgs().empty() && !oldLoop.getRegionIterArgs().empty()) {
    for (auto [oldArg, initArg] : llvm::zip(oldLoop.getRegionIterArgs(), oldLoop.getInitArgs())) {
      oldArg.replaceAllUsesWith(initArg);
    }
  }

  // Save old yield operands AFTER replacing uses
  // Now yield operands correctly reference new loop's regionIterArgs if they were using old ones
  SmallVector<Value> yieldOperands;
  if (auto oldYield = dyn_cast<mlir::scf::YieldOp>(oldBody->getTerminator())) {
    yieldOperands.assign(oldYield.getOperands().begin(), oldYield.getOperands().end());
  }

  // Remove the default yield created by body builder
  auto *newTerminator = newBody->getTerminator();
  if (newTerminator != nullptr) {
    newTerminator->erase();
  }

  // Move body operations from old to new (excluding terminator)
  if (!oldBody->empty()) {
    Operation *oldTerminator = oldBody->getTerminator();
    if (oldTerminator != nullptr) {
      // Move all operations except the terminator
      for (Operation &op : llvm::make_early_inc_range(*oldBody)) {
        if (&op == oldTerminator) {
          break;
        }
        op.moveBefore(newBody, newBody->end());
      }
    }
  }

  // Create new terminator with the saved operands.
  builder.setInsertionPointToEnd(newBody);
  if (newLoop.getNumResults() == 0) {
    builder.create<mlir::scf::YieldOp>(loc);
  } else if (yieldOperands.empty()) {
    auto regionIterArgs = newLoop.getRegionIterArgs();
    if (regionIterArgs.empty()) {
      builder.create<mlir::scf::YieldOp>(loc);
    } else {
      builder.create<mlir::scf::YieldOp>(loc, regionIterArgs);
    }
  } else {
    builder.create<mlir::scf::YieldOp>(loc, yieldOperands);
  }

  // Replace all uses of old loop results with new loop results
  if (oldLoop.getNumResults() == newLoop.getNumResults()) {
    oldLoop.replaceAllUsesWith(newLoop.getResults());
  }
  oldLoop.erase();

  return newLoop;
}

// Bundled params for buildLoopBoundsForTileLevel to stay under readability-function-size_parameters limit.
struct TileLevelBoundsInput {
  int i;
  int j;
  int bandSize;
  int tileNum;
  int curTile;
  int lastTile;
  MutableArrayRef<mlir::scf::ForOp> newLoops;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  const SmallVectorImpl<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>> &tileLevelInfo;
  bool escapeReduceIterArgs;
};

static bool buildLoopBoundsForTileLevel(const BuildContext &bc, const TileLevelBoundsInput &in,
                                        const TileRewriteContext &ctx, LoopBounds &bounds) {
  const auto &i = in.i;
  const auto &j = in.j;
  const auto &tileNum = in.tileNum;
  const auto &curTile = in.curTile;
  const auto &lastTile = in.lastTile;
  const auto &newLoops = in.newLoops;
  const auto &band = in.band;
  const auto &tileSizeValues = in.tileSizeValues;
  const auto &escapeReduceIterArgs = in.escapeReduceIterArgs;
  const auto &loc = bc.loc;
  auto &loopBuilder = bc.builder;
  auto &constantCache = bc.constantCache;
  mlir::scf::ForOp origLoop = band[j];

  if (i == 0) {
    const auto &tileSizesInt = in.tileSizesInt;
    unsigned tilesizeInt =
      (curTile < static_cast<int>(tileSizesInt.size())) ? tileSizesInt[curTile] : static_cast<unsigned>(-1);
    bool dropFirstLevelReductionIterArgs = ctx.dropMappedOutermostFirstLevelIterArgs && j == 0;
    bounds =
      createFirstLevelTileLoopBounds(BuildContext{loc, loopBuilder, constantCache},
                                     {origLoop, tileSizeValues[curTile], tilesizeInt, dropFirstLevelReductionIterArgs,
                                      ctx.dynamicTileCoreNum, ctx.useRuntimeFirstLevelTileCount});
    return true;
  }

  if (lastTile < 0 || lastTile >= static_cast<int>(newLoops.size())) {
    return false;
  }
  mlir::scf::ForOp prevLoop = newLoops[lastTile];

  if (i == tileNum) {
    const auto &tileLevelInfo = in.tileLevelInfo;
    bounds = createPointLoopBounds(BuildContext{loc, loopBuilder, constantCache}, origLoop, tileLevelInfo[j], prevLoop);
    return true;
  }

  bounds = createMiddleLevelTileLoopBounds(
    BuildContext{loc, loopBuilder, constantCache},
    {origLoop, tileSizeValues[curTile], tileSizeValues[lastTile], prevLoop, escapeReduceIterArgs,
     i == 1 && in.tileLevelInfo[j].size() == 1 ? in.tileLevelInfo[j].front().first : Value()});
  return true;
}

static bool shouldPropagateTransposeAttrToTileLoop(int tileLevel, int tileNum, mlir::scf::ForOp origLoop) {
  if (!origLoop || !origLoop->hasAttr(kTransposeLoopAttr)) {
    return false;
  }
  return tileLevel == tileNum || origLoop->hasAttr(kTreeLeafAttr);
}

static bool shouldDeleteRedundantTileWrapper(const TileLoopParams &p, mlir::scf::ForOp origLoop) {
  int i = p.i;
  int j = p.j;
  int bandSize = p.bandSize;
  int tileNum = p.tileNum;
  const auto &tileSizesInt = p.tileSizesInt;
  const auto &tileSizeValues = p.tileSizeValues;
  if (i >= tileNum) {
    return false;
  }
  int curTile = i * bandSize + j;
  if (curTile < 0 || curTile >= static_cast<int>(tileSizesInt.size())) {
    return false;
  }
  int lastTile = curTile - bandSize;
  if (i > 0 && lastTile >= 0 && curTile < static_cast<int>(tileSizeValues.size()) &&
      tileSizeValues[curTile] == tileSizeValues[lastTile]) {
    return true;
  }
  unsigned curTileSize = tileSizesInt[curTile];
  if (curTileSize == 0 || curTileSize == static_cast<unsigned>(-1)) {
    return false;
  }

  if (i == 0) {
    int64_t tripCount = 0;
    return getStaticTripCount(origLoop, tripCount) && tripCount <= static_cast<int64_t>(curTileSize);
  }

  if (lastTile < 0 || lastTile >= static_cast<int>(tileSizesInt.size())) {
    return false;
  }
  unsigned prevTileSize = tileSizesInt[lastTile];
  return prevTileSize != 0 && prevTileSize != static_cast<unsigned>(-1) && prevTileSize <= curTileSize;
}

// Bundled params for updateLoopAttrsForTileLoop to stay under readability-function-size_parameters limit.
struct UpdateLoopAttrsParams {
  int i;
  int j;
  int bandSize;
  int tileNum;
  mutable mlir::scf::ForOp origLoop;
  mutable mlir::scf::ForOp newLoop;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  mlir::OpBuilder &builder;
};

static void updateLoopAttrsForTileLoop(const UpdateLoopAttrsParams &params) {
  const auto &i = params.i;
  const auto &j = params.j;
  const auto &bandSize = params.bandSize;
  const auto &tileNum = params.tileNum;
  const auto &origLoop = params.origLoop;
  auto &newLoop = params.newLoop;
  const auto &tileSizesInt = params.tileSizesInt;
  const auto &tileSizeValues = params.tileSizeValues;
  auto &builder = params.builder;
  if (!origLoop) {
    return;
  }

  if (shouldPropagateTransposeAttrToTileLoop(i, tileNum, origLoop)) {
    newLoop->setAttr(kTransposeLoopAttr, builder.getUnitAttr());
  }
  if (origLoop->hasAttr(kParallelAxisAttr)) {
    newLoop->setAttr(kParallelAxisAttr, builder.getUnitAttr());
  }

  if (!isReductionLoop(origLoop) && !origLoop->hasAttr(kNotInnerDimensionBroadcastLoopAttr) &&
      shouldDeleteRedundantTileWrapper(TileLoopParams{i, j, bandSize, tileNum, {}, {}, tileSizeValues, tileSizesInt},
                                       origLoop)) {
    newLoop->setAttr(kDeleteLoopAttr, builder.getUnitAttr());
  }

  if (isReductionLoop(origLoop)) {
    ReduceDirection reduceType = getReduceType(origLoop);
    if (reduceType == ReduceDirection::Y) {
      // For reduce-y, remove all wrappers and keep only the point loop in final IR.
      if (i < tileNum) {
        newLoop->setAttr(kDeleteLoopAttr, builder.getUnitAttr());
      }
      if (i == tileNum) {
        newLoop->setAttr(kReductionLoopAttr, builder.getUnitAttr());
      }
      return;
    }

    // For reduce-x/all, wrapper levels are single-iteration shells after no-split tiling.
    if (i < tileNum) {
      newLoop->setAttr(kDeleteLoopAttr, builder.getUnitAttr());
    }

    // For inner point loop: preserve reduction attribute from original loop.
    if (i == tileNum && j == (bandSize - 1)) {
      newLoop->setAttr(kReductionLoopAttr, builder.getUnitAttr());
    }
    return;
  }

  if (origLoop->hasAttr(kNotInnerDimensionBroadcastLoopAttr) && i < tileNum) {
    newLoop->setAttr(kDeleteLoopAttr, builder.getUnitAttr());
  }
}

static void copySemanticLoopAttrsToPointLoop(mlir::scf::ForOp origLoop, mlir::scf::ForOp pointLoop) {
  assert(origLoop && pointLoop && "copySemanticLoopAttrsToPointLoop: null loop");
  for (NamedAttribute attr : origLoop->getAttrs()) {
    StringRef name = attr.getName().strref();
    if (name == kTreeNodeIdAttr || name == kTreeLeafAttr || name == kDeleteLoopAttr || name == kInnerLoopAttr ||
        name == kParallelAxisAttr) {
      continue;
    }
    pointLoop->setAttr(attr.getName(), attr.getValue());
  }
  pointLoop->setAttr(kInnerLoopAttr, UnitAttr::get(pointLoop.getContext()));
}

// Bundled tile info context for recordTileLevelInfoForLoop.
struct TileInfoContext {
  int i;
  int j;
  int tileNum;
  int curTile;
  ArrayRef<Value> tileSizeValues;
  SmallVectorImpl<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>> &tileLevelInfo;
};

static void recordTileLevelInfoForLoop(const TileInfoContext &tic, mlir::scf::ForOp newLoop, Value mappedIv = Value()) {
  const auto &i = tic.i;
  const auto &j = tic.j;
  const auto &tileNum = tic.tileNum;
  auto &curTile = tic.curTile;
  auto &tileSizeValues = tic.tileSizeValues;
  auto &tileLevelInfo = tic.tileLevelInfo;
  if (i >= tileNum || curTile >= static_cast<int>(tileSizeValues.size())) {
    return;
  }

  tileLevelInfo[j].push_back({mappedIv ? mappedIv : newLoop.getInductionVar(), tileSizeValues[curTile]});
}

// Bundled tile loop context for moveFirstTileLoopBodyToParallelScope.
struct TileLoopContext {
  int i;
  int j;
  int tileNum;
  int curTile;
  MutableArrayRef<mlir::scf::ForOp> newLoops;
  ArrayRef<Value> tileSizeValues;
  SmallVectorImpl<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>> &tileLevelInfo;
};

static bool moveFirstTileLoopBodyToParallelScope(mlir::scf::ForOp loop, Operation *parallelScopeLoop,
                                                 Value parallelTileCoord, const TileLoopContext &tlc) {
  const auto &i = tlc.i;
  const auto &j = tlc.j;
  const auto &tileNum = tlc.tileNum;
  const auto &curTile = tlc.curTile;
  auto &newLoops = tlc.newLoops;
  auto &tileLevelInfo = tlc.tileLevelInfo;
  const auto &tileSizeValues = tlc.tileSizeValues;
  if (!loop || !parallelScopeLoop || !parallelTileCoord || loop.getNumResults() != 0) {
    return false;
  }

  if (isa<scf::ForallOp>(parallelScopeLoop)) {
    // Keep serial tile scaffolding for result wiring; post-processing inlines it.
    OpBuilder builder(loop);
    loop.setUpperBound(builder.create<arith::ConstantIndexOp>(loop.getLoc(), 1));
    loop.getInductionVar().replaceAllUsesWith(parallelTileCoord);
    loop->setAttr(kDeleteLoopAttr, builder.getUnitAttr());
    recordTileLevelInfoForLoop(TileInfoContext{i, j, tileNum, curTile, tileSizeValues, tileLevelInfo}, loop,
                               parallelTileCoord);
    return true;
  }
  loop.getInductionVar().replaceAllUsesWith(parallelTileCoord);
  Block *body = loop.getBody();
  Operation *terminator = body->getTerminator();
  while (!body->empty() && &body->front() != terminator) {
    body->front().moveBefore(loop);
  }
  loop.erase();
  newLoops[curTile] = cast<scf::ForOp>(parallelScopeLoop);
  recordTileLevelInfoForLoop(TileInfoContext{i, j, tileNum, curTile, tileSizeValues, tileLevelInfo},
                             cast<scf::ForOp>(parallelScopeLoop), parallelTileCoord);
  return true;
}

static bool tryMapFirstTileLoopToParallelWork(const TileLoopContext &tlc, const TileRewriteContext &ctx) {
  const auto &i = tlc.i;
  const auto &curTile = tlc.curTile;
  const auto &newLoops = tlc.newLoops;
  if (!ctx.parallelTileCoord || i != 0) {
    return false;
  }
  auto tileLoop = ctx.parallelTileLoop;
  Operation *parallelScopeLoop = tileLoop ? tileLoop.getOperation() : ctx.parallelMapLoop;
  return moveFirstTileLoopBodyToParallelScope(newLoops[curTile], parallelScopeLoop, ctx.parallelTileCoord, tlc);
}

// Helper: Process a single tile loop (extracted to reduce cyclomatic complexity)
static void processSingleTileLoop(
  const TileLoopParams &p, SmallVectorImpl<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>> &tileLevelInfo,
  mlir::Location loc, const TileLoopCtx &tc) {
  auto &constantCache = tc.constantCache;
  auto &ctx = tc.ctx;
  int i = p.i;
  int j = p.j;
  int bandSize = p.bandSize;
  int tileNum = p.tileNum;
  auto &newLoops = p.newLoops;
  const auto &band = p.band;
  const auto &tileSizeValues = p.tileSizeValues;
  const auto &tileSizesInt = p.tileSizesInt;
  int curTile = i * bandSize + j;
  int lastTile = curTile - bandSize;
  if (curTile >= static_cast<int>(newLoops.size())) {
    return;
  }

  mlir::scf::ForOp loop = newLoops[curTile];
  if (!loop) {
    return;
  }

  if (tryMapFirstTileLoopToParallelWork(
        TileLoopContext{i, j, tileNum, curTile, newLoops, tileSizeValues, tileLevelInfo}, ctx)) {
    return;
  }

  mlir::scf::ForOp origLoop = band[j];
  mlir::OpBuilder loopBuilder(loop);
  bool escapeReduceIterArgs = origLoop && ctx.escapeReduceLoops.contains(origLoop.getOperation());

  LoopBounds bounds;
  if (!buildLoopBoundsForTileLevel(
        BuildContext{loc, loopBuilder, constantCache},
        TileLevelBoundsInput{i, j, bandSize, tileNum, curTile, lastTile, newLoops, band, tileSizeValues, tileSizesInt,
                             tileLevelInfo, escapeReduceIterArgs},
        ctx, bounds)) {
    return;
  }

  mlir::scf::ForOp newLoop = replaceLoopWithNewBounds(loop, bounds, loc, loopBuilder);
  newLoops[curTile] = newLoop;

  if (i == tileNum) {
    copySemanticLoopAttrsToPointLoop(origLoop, newLoop);
    if (lastTile >= 0 && lastTile < static_cast<int>(tileSizesInt.size())) {
      unsigned pointVectorSize = tileSizesInt[lastTile];
      if (pointVectorSize != static_cast<unsigned>(-1)) {
        newLoop->setAttr(kInnerLoopAttr, loopBuilder.getI64IntegerAttr(pointVectorSize));
      }
    }
  }

  updateLoopAttrsForTileLoop({i, j, bandSize, tileNum, origLoop, newLoop, tileSizeValues, tileSizesInt, loopBuilder});
  recordTileLevelInfoForLoop(TileInfoContext{i, j, tileNum, curTile, tileSizeValues, tileLevelInfo}, newLoop);
}

// Helper function to construct tiled index (bounds and steps) using tileSizeValues from memref
static void constructTiledIndexStatic(const TileLoopData &data, OpBuilder &builder,
                                      // cppcheck-suppress constParameter
                                      std::map<int64_t, Value> &constantCache, const TileRewriteContext &ctx) {
  auto &newLoops = data.newLoops;
  const auto &band = data.band;
  const auto &tileSizeValues = data.tileSizeValues;
  const auto &tileSizesInt = data.tileSizesInt;
  int bandSize = static_cast<int>(band.size());
  if (bandSize == 0 || tileSizeValues.empty()) {
    return;
  }

  mlir::Location loc = band[0]->getLoc();
  int tileNum = static_cast<int>(tileSizeValues.size()) / bandSize;

  // Track tile level info for each dimension: {IV, tilesize}
  SmallVector<SmallVector<std::pair<Value, Value>, kSmallVectorSizeFour>, kSmallVectorSizeFour> tileLevelInfo(bandSize);

  // Process each tile level and dimension
  for (int i = 0; i <= tileNum; ++i) {
    for (int j = 0; j < bandSize; ++j) {
      processSingleTileLoop(TileLoopParams{i, j, bandSize, tileNum, newLoops, band, tileSizeValues, tileSizesInt},
                            tileLevelInfo, loc, {constantCache, ctx});
    }
  }
}

// Static helper function to recursively create tail blocks for nested loops
static LogicalResult createTailBlockForBodyStatic(mlir::scf::ForOp forOp, OpBuilder &builder,
                                                  std::map<int64_t, Value> &constantCache) {
  for (auto &op : forOp.getBody()->without_terminator()) {
    if (auto bodyOp = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
      if (failed(createTailBlockStatic(bodyOp, builder, constantCache))) {
        return failure();
      }
    }
  }
  return success();
}

// Static helper function to create tail block for a single loop
static LogicalResult createTailBlockStatic(mlir::scf::ForOp forOp, OpBuilder &builder,
                                           std::map<int64_t, Value> &constantCache) {
  mlir::Location loc = forOp.getLoc();

  auto [staticDiff, dynamicUb, dynamicLb] = getDifferenceUbAndLb(forOp);

  if (staticDiff.has_value()) {
    return createTailBlockStaticImpl(forOp, staticDiff.value(), builder, constantCache);
  }
  if (dynamicUb && dynamicLb) {
    builder.setInsertionPoint(forOp);
    mlir::Value dynamicDiff = builder.create<mlir::arith::SubIOp>(loc, dynamicUb, dynamicLb);
    return createTailBlockDynamicImpl(forOp, dynamicDiff, builder, constantCache);
  }

  builder.setInsertionPoint(forOp);
  return createTailBlockForBodyStatic(forOp, builder, constantCache);
}

// Replace `forOp` with a new scf.for using `newUb` (same lb/step/initArgs), moving body
// and forwarding results. Returns the newly created loop. `forOp` is erased.
static mlir::scf::ForOp rewriteForOpWithNewUb(mlir::scf::ForOp forOp, mlir::Value newUb, OpBuilder &builder) {
  mlir::Location loc = forOp.getLoc();
  builder.setInsertionPoint(forOp);
  auto newLoop =
    builder.create<mlir::scf::ForOp>(loc, forOp.getLowerBound(), newUb, forOp.getStep(), forOp.getInitArgs());
  newLoop.getBody()->getOperations().splice(newLoop.getBody()->begin(), forOp.getBody()->getOperations(),
                                            forOp.getBody()->begin(), std::prev(forOp.getBody()->end()));
  forOp.replaceAllUsesWith(newLoop.getResults());
  forOp.erase();
  return newLoop;
}

// Bundled tail loop bounds to stay under readability-function-size_parameters limit.
struct TailLoopBounds {
  mlir::Value lb;
  mlir::Value ub;
  mlir::Value step;
};

// Emit a continuation tail loop right after `mainLoop` covering [tailLb, tailUb) with step `tailStep`,
// cloning `mainLoop` body into it (IV remapped) and recursively splitting the tail body.
static LogicalResult emitTailContinuationLoop(mlir::scf::ForOp mainLoop, const TailLoopBounds &bounds,
                                              OpBuilder &builder, std::map<int64_t, Value> &constantCache) {
  mlir::Location loc = mainLoop.getLoc();
  builder.setInsertionPointAfter(mainLoop);
  auto tailLoop = builder.create<mlir::scf::ForOp>(loc, bounds.lb, bounds.ub, bounds.step, mainLoop.getInitArgs());
  mlir::IRMapping mapping;
  mapping.map(mainLoop.getInductionVar(), tailLoop.getInductionVar());
  builder.setInsertionPointToStart(tailLoop.getBody());
  for (auto &op : mainLoop.getBody()->without_terminator()) {
    builder.clone(op, mapping);
  }
  return createTailBlockForBodyStatic(tailLoop, builder, constantCache);
}

// Static helper function to create tail block for static bounds
static LogicalResult createTailBlockStaticImpl(mlir::scf::ForOp forOp, int64_t differenceUbAndLb, OpBuilder &builder,
                                               std::map<int64_t, Value> &constantCache) {
  mlir::Location loc = forOp.getLoc();
  mlir::Value origUb = forOp.getUpperBound();
  auto origStepOpt = getConstantIndexValue(forOp.getStep());
  if (!origStepOpt.has_value()) {
    return createTailBlockForBodyStatic(forOp, builder, constantCache);
  }
  int64_t origStep = origStepOpt.value();
  int64_t tailSize = differenceUbAndLb % origStep;
  if (tailSize == 0) {
    return createTailBlockForBodyStatic(forOp, builder, constantCache);
  }

  builder.setInsertionPoint(forOp);
  mlir::Value tailSizeVal = getOrCreateConstantStatic(loc, tailSize, builder, constantCache);
  mlir::Value newUb = builder.create<mlir::arith::SubIOp>(loc, origUb, tailSizeVal);
  int64_t newDifferenceUbAndLb = differenceUbAndLb - tailSize;

  // Branch A: tail-only — rewrite forOp to skip the tail and emit a single tail continuation.
  if (differenceUbAndLb < origStep && (newDifferenceUbAndLb != 0)) {
    mlir::scf::ForOp mainLoop = rewriteForOpWithNewUb(forOp, newUb, builder);
    mlir::Value tailStepVal = getOrCreateConstantStatic(loc, tailSize, builder, constantCache);
    return emitTailContinuationLoop(mainLoop, TailLoopBounds{newUb, origUb, tailStepVal}, builder, constantCache);
  }

  // Branches B/C: process main body first.
  mlir::scf::ForOp currentLoop = (differenceUbAndLb >= origStep) ? rewriteForOpWithNewUb(forOp, newUb, builder) : forOp;
  if (failed(createTailBlockForBodyStatic(currentLoop, builder, constantCache))) {
    return failure();
  }
  bool isEqualToBlock = (newDifferenceUbAndLb == 0) || (newDifferenceUbAndLb == origStep && tailSize == origStep);
  if (differenceUbAndLb < origStep || (newDifferenceUbAndLb == 0) || isEqualToBlock) {
    return success();
  }
  mlir::Value tailStepVal = getOrCreateConstantStatic(loc, tailSize, builder, constantCache);
  return emitTailContinuationLoop(currentLoop, TailLoopBounds{newUb, origUb, tailStepVal}, builder, constantCache);
}

// Static helper function to create tail block for dynamic bounds
static LogicalResult createTailBlockDynamicImpl(mlir::scf::ForOp forOp, mlir::Value /* dynamicBound */,
                                                OpBuilder &builder, std::map<int64_t, Value> &constantCache) {
  mlir::Location loc = forOp.getLoc();
  mlir::Value origLb = forOp.getLowerBound();
  mlir::Value origUb = forOp.getUpperBound();
  auto origStepOpt = getConstantIndexValue(forOp.getStep());
  if (!origStepOpt.has_value()) {
    builder.setInsertionPoint(forOp);
    return createTailBlockForBodyStatic(forOp, builder, constantCache);
  }
  int64_t origStep = origStepOpt.value();
  if (origStep == 1) {
    return createTailBlockForBodyStatic(forOp, builder, constantCache);
  }

  builder.setInsertionPoint(forOp);
  mlir::Value recalculatedDynamicBound = builder.create<mlir::arith::SubIOp>(loc, origUb, origLb);
  mlir::Value stepVal = getOrCreateConstantStatic(loc, origStep, builder, constantCache);
  mlir::Value remainder = builder.create<mlir::arith::RemSIOp>(loc, recalculatedDynamicBound, stepVal);
  mlir::Value newUb = builder.create<mlir::arith::SubIOp>(loc, origUb, remainder);

  mlir::scf::ForOp currentLoop = rewriteForOpWithNewUb(forOp, newUb, builder);
  if (failed(createTailBlockForBodyStatic(currentLoop, builder, constantCache))) {
    return failure();
  }
  auto remainderConst = getConstantIndexValue(remainder);
  if (remainderConst && remainderConst.value() == 0) {
    return success();
  }
  builder.setInsertionPointAfter(currentLoop);
  mlir::Value tailStepValConst = getOrCreateConstantStatic(loc, origStep, builder, constantCache);
  mlir::Value tailDynamicBound = builder.create<mlir::arith::SubIOp>(loc, origUb, origLb);
  mlir::Value tailStepVal = builder.create<mlir::arith::RemSIOp>(loc, tailDynamicBound, tailStepValConst);
  return emitTailContinuationLoop(currentLoop, TailLoopBounds{newUb, origUb, tailStepVal}, builder, constantCache);
}

static llvm::DenseSet<mlir::Operation *> collectEscapingReductionLoops(ArrayRef<mlir::scf::ForOp> band) {
  llvm::DenseSet<mlir::Operation *> escapeReduceLoops;
  if (band.empty()) {
    return escapeReduceLoops;
  }

  mlir::scf::ForOp bandRoot = band.front();
  for (mlir::scf::ForOp loop : band) {
    if (isLoopResultEscapingBand(loop, bandRoot)) {
      escapeReduceLoops.insert(loop.getOperation());
    }
  }
  return escapeReduceLoops;
}

// Bundled params for cloneAndWireTiledLoops to stay under readability-function-size_parameters limit.
struct CloneWireTiledLoopsParams {
  ArrayRef<mlir::scf::ForOp> band;
  MutableArrayRef<mlir::scf::ForOp> tiledLoops;
  unsigned tileSizesNum;
  mutable mlir::scf::ForOp rootScfForOp;
  OpBuilder &builder;
};

static LogicalResult cloneAndWireTiledLoops(const CloneWireTiledLoopsParams &params) {
  const auto &band = params.band;
  const auto &tiledLoops = params.tiledLoops;
  const auto &tileSizesNum = params.tileSizesNum;
  const auto &rootScfForOp = params.rootScfForOp;
  auto &builder = params.builder;
  mlir::IRMapping mapping;
  if (failed(cloneNonPerfectChainIntoPointLoops(band, tiledLoops, tileSizesNum, builder, mapping))) {
    return failure();
  }
  if (failed(cloneComputeIntoInnermostPointLoop(band, tiledLoops, tileSizesNum, rootScfForOp, builder, mapping))) {
    return failure();
  }
  updatePointLoopYieldsFromOriginalLoops(band, tiledLoops, tileSizesNum, mapping, builder);
  forwardIterArgsThroughWrapperLoops(tiledLoops, builder);
  return success();
}

// Bundled params for finalizeRootLoopAfterTiling to stay under readability-function-size_parameters limit.
struct FinalizeRootLoopParams {
  mutable mlir::scf::ForOp rootScfForOp;
  MutableArrayRef<mlir::scf::ForOp> tiledLoops;
  unsigned tileSizesNum;
  unsigned forNum;
  const llvm::DenseSet<mlir::Operation *> &escapeReduceLoops;
  Operation *parallelMapLoop = nullptr;
  bool dropMappedOutermostFirstLevelIterArgs;
  OpBuilder &builder;
};

static LogicalResult finalizeRootLoopAfterTiling(const FinalizeRootLoopParams &params) {
  auto &rootScfForOp = params.rootScfForOp;
  const auto &tiledLoops = params.tiledLoops;
  auto &escapeReduceLoops = params.escapeReduceLoops;
  bool rootEscape = escapeReduceLoops.contains(rootScfForOp.getOperation());
  if (isReductionLoopWithIterArgs(rootScfForOp) && rootEscape) {
    const auto &dropMappedOutermostFirstLevelIterArgs = params.dropMappedOutermostFirstLevelIterArgs;
    if (dropMappedOutermostFirstLevelIterArgs) {
      const auto &parallelMapLoop = params.parallelMapLoop;
      const auto &tileSizesNum = params.tileSizesNum;
      const auto &forNum = params.forNum;
      auto &builder = params.builder;
      Operation *userAnchorLoop = parallelMapLoop ? parallelMapLoop : tiledLoops[0].getOperation();
      if (failed(sinkReduceLoopResultsToMiddleLevel(rootScfForOp, userAnchorLoop, tiledLoops, tileSizesNum, forNum,
                                                    builder))) {
        return failure();
      }
    } else if (rootScfForOp.getNumResults() > 0 && tiledLoops[0]) {
      if (tiledLoops[0].getNumResults() == rootScfForOp.getNumResults()) {
        rootScfForOp.replaceAllUsesWith(tiledLoops[0].getResults());
      } else if (!rootScfForOp.use_empty()) {
        return failure();
      }
    } else if (!rootScfForOp.use_empty()) {
      return failure();
    }
  } else if (rootScfForOp.getNumResults() > 0 && tiledLoops[0]) {
    // Replace original loop's results with outermost tiled loop's results before erasing.
    if (tiledLoops[0].getNumResults() == rootScfForOp.getNumResults()) {
      rootScfForOp.replaceAllUsesWith(tiledLoops[0].getResults());
    } else if (!rootScfForOp.use_empty()) {
      return failure();
    }
  }

  rootScfForOp.erase();
  return success();
}

// Apply tiling to a single loop. The caller is responsible for creating the
// optional `parallelMapLoop` that already wraps the band root. Multi-axis
// parallel dispatch additionally passes `parallelTileLoop` and this axis'
// `parallelTileCoord`, so the first tile wrapper can be folded into that
// precomputed tile coordinate.
static LogicalResult applyTilingToLoop(const ApplyTilingParams &params) {
  const auto &loop = params.loop;
  const auto &tileSizeValues = params.tileSizeValues;
  const auto &tileSizesInt = params.tileSizesInt;
  auto &builder = params.builder;
  auto &constantCache = params.constantCache;
  const auto &parallelMapLoop = params.parallelMapLoop;
  const auto &parallelTileLoop = params.parallelTileLoop;
  const auto &parallelTileCoord = params.parallelTileCoord;
  const auto &useRuntimeTileCounts = params.useRuntimeTileCounts;
  unsigned tileSizesNum = tileSizeValues.size();

  SmallVector<mlir::scf::ForOp, kSmallVectorSizeOne> band{loop};
  // Both serial and forall map scopes delimit the surrounding tile nest.
  Operation *parentLoop = loop->getParentOp();
  while (parentLoop && !isa<scf::ForOp, scf::ForallOp>(parentLoop)) {
    parentLoop = parentLoop->getParentOp();
  }
  unsigned width = tileSizesNum + 1;
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> tiledLoops(width);

  llvm::DenseSet<mlir::Operation *> escapeReduceLoops = collectEscapingReductionLoops(band);
  func::FuncOp funcOp = loop->getParentOfType<func::FuncOp>();
  const bool dropMappedOutermostFirstLevelIterArgs = !parentLoop || parentLoop == parallelMapLoop;
  TileRewriteContext ctx{escapeReduceLoops,
                         parallelMapLoop,
                         parallelTileLoop,
                         parallelTileCoord,
                         getNpuCoreNum(funcOp),
                         useRuntimeTileCounts,
                         dropMappedOutermostFirstLevelIterArgs};
  constructTiledLoopStatic({loop, width, tiledLoops, builder, constantCache});

  // Replace all dummy loops first, before cloning operations, so IV mapping points to final loops.
  constructTiledIndexStatic(TileLoopData{tiledLoops, band, tileSizeValues, tileSizesInt}, builder, constantCache, ctx);

  if (failed(cloneAndWireTiledLoops({band, tiledLoops, tileSizesNum, loop, builder}))) {
    return failure();
  }

  return finalizeRootLoopAfterTiling({loop, tiledLoops, tileSizesNum, 1 /* forNum */, escapeReduceLoops,
                                      parallelMapLoop, ctx.dropMappedOutermostFirstLevelIterArgs, builder});
}

static void clearTemporaryLoopIdentificationAttrs(func::FuncOp funcOp, bool clearPointLoopAttr = true) {
  funcOp.walk([&clearPointLoopAttr](mlir::scf::ForOp loop) {
    if (loop->hasAttr(kTreeNodeIdAttr)) {
      loop->removeAttr(kTreeNodeIdAttr);
    }
    if (loop->hasAttr(kTreeLeafAttr)) {
      loop->removeAttr(kTreeLeafAttr);
    }
    if (clearPointLoopAttr && loop->hasAttr(kParallelAxisAttr)) {
      loop->removeAttr(kParallelAxisAttr);
    }
    if (clearPointLoopAttr && loop->hasAttr(kInnerLoopAttr)) {
      loop->removeAttr(kInnerLoopAttr);
    }
    loop->removeAttr(kDynamicVectorAlignUnitAttr);
    loop->removeAttr(kDynamicVectorCaseMaxTilesAttr);
  });
}

// Emit an error on `funcOp` and clean temporary identification attrs in one go.
// Always returns `failure()` so call sites can `return emitTilingFailure(...)`.
static LogicalResult emitTilingFailure(func::FuncOp funcOp, const Twine &msg) {
  clearTemporaryLoopIdentificationAttrs(funcOp, false /* clearPointLoopAttr */);
  funcOp.emitError() << msg;
  return failure();
}

static LogicalResult findUniqueLoopByTreeNodeId(func::FuncOp funcOp, int64_t nodeId, mlir::scf::ForOp &loop) {
  loop = mlir::scf::ForOp();
  int64_t matchCount = 0;
  funcOp.walk([&nodeId, &matchCount, &loop](mlir::scf::ForOp candidate) {
    auto idAttr = candidate->getAttrOfType<IntegerAttr>(kTreeNodeIdAttr);
    if (!idAttr || idAttr.getInt() != nodeId) {
      return;
    }
    ++matchCount;
    loop = candidate;
  });
  return matchCount == 1 ? success() : failure();
}

// Tile `band` axis by axis. Each axis is re-located by its tree-node id before
// tiling so that earlier axes' transformations remain valid. `parallelTileCoordByDim`
// contains precomputed per-dimension tile coordinates for the unified parallel
// tile loop; empty entries mean the axis is not dispatched by that loop.
// Bundled params for applyDecoupledAxisTiling to stay under readability-function-size_parameters limit.
struct DecoupledAxisParams {
  mutable func::FuncOp funcOp;
  OpBuilder &builder;
  StringRef errLabel;
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<Value> tileSizeValues;
  ArrayRef<unsigned> tileSizesInt;
  Operation *parallelMapLoop = nullptr;
  mutable mlir::scf::ForOp parallelTileLoop;
  ArrayRef<Value> parallelTileCoordByDim;
  bool useRuntimeTileCounts;
};

static LogicalResult applyDecoupledAxisTiling(const DecoupledAxisParams &params, int64_t &nextNodeId) {
  const auto &funcOp = params.funcOp;
  auto &builder = params.builder;
  const auto &errLabel = params.errLabel;
  const auto &band = params.band;
  const auto &tileSizeValues = params.tileSizeValues;
  const auto &tileSizesInt = params.tileSizesInt;
  const auto &parallelMapLoop = params.parallelMapLoop;
  const auto &parallelTileLoop = params.parallelTileLoop;
  const auto &parallelTileCoordByDim = params.parallelTileCoordByDim;
  const auto &useRuntimeTileCounts = params.useRuntimeTileCounts;
  unsigned bandSize = band.size();
  unsigned tileLevels = tileSizeValues.size() / bandSize;

  SmallVector<int64_t, kSmallVectorSizeSix> axisNodeIds;
  axisNodeIds.reserve(bandSize);
  for (unsigned dim = 0; dim < bandSize; ++dim) {
    int64_t axisNodeId = nextNodeId++;
    band[dim]->setAttr(kTreeNodeIdAttr, builder.getI64IntegerAttr(axisNodeId));
    axisNodeIds.push_back(axisNodeId);
  }

  for (unsigned dim = 0; dim < bandSize; ++dim) {
    mlir::scf::ForOp activeAxisLoop;
    if (failed(findUniqueLoopByTreeNodeId(funcOp, axisNodeIds[dim], activeAxisLoop))) {
      return emitTilingFailure(funcOp, "failed to locate unique axis loop for " + Twine(errLabel) + " band");
    }
    activeAxisLoop->removeAttr(kParallelAxisAttr);
    bool hasParallelTileCoord = dim < parallelTileCoordByDim.size() && parallelTileCoordByDim[dim];
    if (hasParallelTileCoord) {
      activeAxisLoop->setAttr(kParallelAxisAttr, builder.getUnitAttr());
    }

    SmallVector<Value, kSmallVectorSizeSix> axisTileValues;
    SmallVector<unsigned, kSmallVectorSizeSix> axisTileSizesInt;
    axisTileValues.reserve(tileLevels);
    axisTileSizesInt.reserve(tileLevels);
    for (unsigned level = 0; level < tileLevels; ++level) {
      size_t idx = static_cast<size_t>(level) * bandSize + dim;
      axisTileValues.push_back(tileSizeValues[idx]);
      axisTileSizesInt.push_back(tileSizesInt[idx]);
    }

    std::map<int64_t, Value> axisConstantCache;
    if (Operation *defOp = axisTileValues.back().getDefiningOp()) {
      builder.setInsertionPointAfter(defOp);
    }

    Value axisParallelTileCoord = hasParallelTileCoord ? parallelTileCoordByDim[dim] : Value();
    if (failed(applyTilingToLoop({activeAxisLoop, axisTileValues, axisTileSizesInt, builder, axisConstantCache,
                                  parallelMapLoop, parallelTileLoop, axisParallelTileCoord, useRuntimeTileCounts}))) {
      return emitTilingFailure(funcOp, "failed to apply " + Twine(errLabel) + " axis tiling");
    }
  }
  return success();
}

// Helper function to check if a scf.for loop is innermost (no nested scf.for inside)
static bool isInnermostScfLoop(mlir::scf::ForOp forOp) {
  Block *body = forOp.getBody();
  if (body == nullptr) {
    return true;
  }

  for (Operation &op : body->without_terminator()) {
    if (isa<mlir::scf::ForOp>(op)) {
      return false;
    }
  }

  return true;
}

// Strip index cast chains so index comparison is stable across trivial cast rewrites.
static Value stripIndexLikeCasts(Value value) {
  Value cur = value;
  while (true) {
    if (auto castOp = cur.getDefiningOp<arith::IndexCastOp>()) {
      cur = castOp.getIn();
      continue;
    }
    if (auto castUIOp = cur.getDefiningOp<arith::IndexCastUIOp>()) {
      cur = castUIOp.getIn();
      continue;
    }
    return cur;
  }
}

struct TransposeOrderPairInfo {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> lhsCommonOrder;
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> rhsCommonOrder;
};

static bool intersectLoopOrdersForTranspose(ArrayRef<mlir::scf::ForOp> lhsOrder, ArrayRef<mlir::scf::ForOp> rhsOrder,
                                            SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> &lhsCommonOrder,
                                            SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> &rhsCommonOrder) {
  if (lhsOrder.size() < kSmallVectorSizeTwo || rhsOrder.size() < kSmallVectorSizeTwo) {
    return false;
  }

  llvm::DenseSet<Operation *> rhsLoops;
  for (mlir::scf::ForOp loop : rhsOrder) {
    rhsLoops.insert(loop.getOperation());
  }

  lhsCommonOrder.clear();
  for (mlir::scf::ForOp loop : lhsOrder) {
    if (rhsLoops.contains(loop.getOperation())) {
      lhsCommonOrder.push_back(loop);
    }
  }

  llvm::DenseSet<Operation *> lhsLoops;
  for (mlir::scf::ForOp loop : lhsOrder) {
    lhsLoops.insert(loop.getOperation());
  }

  rhsCommonOrder.clear();
  for (mlir::scf::ForOp loop : rhsOrder) {
    if (lhsLoops.contains(loop.getOperation())) {
      rhsCommonOrder.push_back(loop);
    }
  }

  return lhsCommonOrder.size() >= kSmallVectorSizeTwo && lhsCommonOrder.size() == rhsCommonOrder.size();
}

static std::optional<TransposeOrderPairInfo> buildTransposeOrderPairAnalysis(ArrayRef<mlir::scf::ForOp> lhsOrder,
                                                                             ArrayRef<mlir::scf::ForOp> rhsOrder) {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> lhsCommonOrder;
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> rhsCommonOrder;
  if (!intersectLoopOrdersForTranspose(lhsOrder, rhsOrder, lhsCommonOrder, rhsCommonOrder)) {
    return std::nullopt;
  }
  size_t commonPrefix = 0;
  while (commonPrefix < lhsCommonOrder.size() && lhsCommonOrder[commonPrefix] == rhsCommonOrder[commonPrefix]) {
    ++commonPrefix;
  }
  if (commonPrefix == lhsCommonOrder.size()) {
    return std::nullopt;
  }
  if (!std::is_permutation(lhsCommonOrder.begin() + commonPrefix, lhsCommonOrder.end(),
                           rhsCommonOrder.begin() + commonPrefix, rhsCommonOrder.end())) {
    return std::nullopt;
  }

  return TransposeOrderPairInfo{std::move(lhsCommonOrder), std::move(rhsCommonOrder)};
}

static void clearBandBroadcastAttrsForTranspose(ArrayRef<mlir::scf::ForOp> band) {
  for (mlir::scf::ForOp loop : band) {
    loop->removeAttr(kBroadcastLoopAttr);
    loop->removeAttr(kNotInnerDimensionBroadcastLoopAttr);
  }
}

static void markActualTransposeLoops(ArrayRef<mlir::scf::ForOp> band, const TransposeOrderPairInfo &info,
                                     UnitAttr transposeAttr) {
  const auto &lhsCommonOrder = info.lhsCommonOrder;
  const auto &rhsCommonOrder = info.rhsCommonOrder;

  llvm::DenseSet<Operation *> permutedLoops;
  for (size_t i = 0; i < lhsCommonOrder.size(); ++i) {
    if (lhsCommonOrder[i] == rhsCommonOrder[i]) {
      continue;
    }
    mlir::scf::ForOp lhsLoop = lhsCommonOrder[i];
    mlir::scf::ForOp rhsLoop = rhsCommonOrder[i];
    permutedLoops.insert(lhsLoop.getOperation());
    permutedLoops.insert(rhsLoop.getOperation());
  }
  for (mlir::scf::ForOp loop : band) {
    if (permutedLoops.contains(loop.getOperation())) {
      loop->setAttr(kTransposeLoopAttr, transposeAttr);
    }
  }
}

// Bundled params for markTransposeOrderPair to stay under readability-function-size_parameters limit.
struct TransposeOrderPairParams {
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<mlir::scf::ForOp> lhsOrder;
  ArrayRef<mlir::scf::ForOp> rhsOrder;
  UnitAttr transposeAttr;
};

static void markTransposeOrderPair(const TransposeOrderPairParams &params) {
  const auto &band = params.band;
  const auto &lhsOrder = params.lhsOrder;
  const auto &rhsOrder = params.rhsOrder;
  const auto &transposeAttr = params.transposeAttr;
  std::optional<TransposeOrderPairInfo> info = buildTransposeOrderPairAnalysis(lhsOrder, rhsOrder);
  if (!info) {
    return;
  }
  clearBandBroadcastAttrsForTranspose(band);
  markActualTransposeLoops(band, *info, transposeAttr);
}

static bool memOpsMayFormTransposePair(Operation *lhs, Operation *rhs) {
  auto isDerivedStore = [](memref::StoreOp store, memref::LoadOp load) {
    return CommonUtils::valueDependsOnTarget(store.getValueToStore(), load.getResult());
  };
  if (auto lhsLoad = dyn_cast<memref::LoadOp>(lhs)) {
    if (auto rhsStore = dyn_cast<memref::StoreOp>(rhs)) {
      return isDerivedStore(rhsStore, lhsLoad);
    }
  }
  if (auto rhsLoad = dyn_cast<memref::LoadOp>(rhs)) {
    if (auto lhsStore = dyn_cast<memref::StoreOp>(lhs)) {
      return isDerivedStore(lhsStore, rhsLoad);
    }
  }
  return true;
}

static SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> extractMemrefLoopOrder(Operation *op,
                                                                                  ArrayRef<mlir::scf::ForOp> band) {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> order;
  auto appendIfMatch = [&band, &order](Value idx) {
    Value strippedIdx = stripIndexLikeCasts(idx);
    for (mlir::scf::ForOp loop : band) {
      if (stripIndexLikeCasts(loop.getInductionVar()) == strippedIdx) {
        order.push_back(loop);
        break;
      }
    }
  };

  if (auto loadOp = dyn_cast<memref::LoadOp>(op)) {
    for (Value idx : loadOp.getIndices()) {
      appendIfMatch(idx);
    }
  } else if (auto storeOp = dyn_cast<memref::StoreOp>(op)) {
    for (Value idx : storeOp.getIndices()) {
      appendIfMatch(idx);
    }
  }
  return order;
}

static void reconcileTransposeAttrsAfterBranchScan(
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> leafBands, UnitAttr transposeAttr) {
  const bool hasTransposeLeaf =
    llvm::any_of(leafBands, [](const SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> &band) {
      return !band.empty() && band.back()->hasAttr(kTransposeLoopAttr);
    });
  if (!hasTransposeLeaf) {
    return;
  }
  for (ArrayRef<mlir::scf::ForOp> band : leafBands) {
    if (band.empty()) {
      continue;
    }
    band.back()->setAttr(kTransposeLoopAttr, transposeAttr);
  }
}

static void markBandTransposeLoops(func::FuncOp funcOp, const LeafBranchBandPlan &plan) {
  SmallVector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>, kSmallVectorSizeFour> leafBands;
  if (!plan.representativeBand.empty()) {
    if (!plan.hasLeafBranching) {
      leafBands.push_back(plan.representativeBand);
    } else {
      ArrayRef<mlir::scf::ForOp> prefix(plan.representativeBand.data(), plan.representativeLeafDim);
      for (const auto &branchBand : plan.branchBands) {
        SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> leafBand(prefix.begin(), prefix.end());
        leafBand.append(branchBand.begin(), branchBand.end());
        leafBands.push_back(std::move(leafBand));
      }
    }
  }
  for (ArrayRef<mlir::scf::ForOp> band : leafBands) {
    for (mlir::scf::ForOp loop : band) {
      loop->removeAttr(kTransposeLoopAttr);
    }
  }

  auto transposeAttr = UnitAttr::get(funcOp.getContext());
  const bool linearBand = !plan.hasLeafBranching;
  for (ArrayRef<mlir::scf::ForOp> band : leafBands) {
    if (band.empty()) {
      continue;
    }

    mlir::scf::ForOp leafLoop = band.back();
    mlir::scf::ForOp scanRoot = leafLoop;
    if (linearBand && band.size() > 1 && isReductionLoop(leafLoop)) {
      scanRoot = band[band.size() - kSmallVectorSizeTwo];
    }
    SmallVector<Operation *, kSmallVectorSizeEight> memOps;
    scanRoot.walk([&memOps](Operation *op) {
      if (isa<memref::LoadOp, memref::StoreOp>(op)) {
        memOps.push_back(op);
      }
    });

    for (size_t i = 0; i < memOps.size(); ++i) {
      SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> lhsOrder = extractMemrefLoopOrder(memOps[i], band);
      for (size_t j = i + 1; j < memOps.size(); ++j) {
        if (!memOpsMayFormTransposePair(memOps[i], memOps[j])) {
          continue;
        }
        SmallVector<mlir::scf::ForOp, kSmallVectorSizeFour> rhsOrder = extractMemrefLoopOrder(memOps[j], band);
        markTransposeOrderPair({band, lhsOrder, rhsOrder, transposeAttr});
      }
    }
  }

  if (plan.hasLeafBranching) {
    reconcileTransposeAttrsAfterBranchScan(leafBands, transposeAttr);
  }
}

// Detect reduction type by scanning all ops inside the loop.
static ReduceDirection getReduceType(mlir::scf::ForOp loop) {
  if (!loop) {
    return ReduceDirection::UNKNOWN;
  }

  ReduceDirection result = ReduceDirection::UNKNOWN;
  loop.getBody()->walk([&result](Operation *op) {
    auto typeAttr = op->getAttrOfType<StringAttr>(kReductionTypeStr);
    if (!typeAttr) {
      return mlir::WalkResult::advance();
    }

    StringRef typeStr = typeAttr.getValue();
    if (typeStr == "all") {
      result = ReduceDirection::ALL;
      return mlir::WalkResult::interrupt();
    }
    if (typeStr == "y") {
      result = ReduceDirection::Y;
      return mlir::WalkResult::advance();
    }
    if (typeStr == "x" && result == ReduceDirection::UNKNOWN) {
      result = ReduceDirection::X;
    }
    return mlir::WalkResult::advance();
  });

  return result;
}

static bool hasPointLoopInAncestorChain(mlir::scf::ForOp loop) {
  for (mlir::scf::ForOp curLoop = loop; curLoop; curLoop = curLoop->getParentOfType<mlir::scf::ForOp>()) {
    if (curLoop->hasAttr(kInnerLoopAttr)) {
      return true;
    }
  }
  return false;
}

static bool isVectorSelectablePointLoop(mlir::scf::ForOp loop) {
  return loop && loop->hasAttr(kInnerLoopAttr) && !loop->hasAttr(kNotInnerDimensionBroadcastLoopAttr);
}

static bool shouldSkipVectorAttrCandidate(mlir::scf::ForOp loop, bool restrictToPointLoops, bool skipDeleteLoops) {
  if (!loop) {
    return true;
  }
  if (restrictToPointLoops && !isVectorSelectablePointLoop(loop)) {
    return true;
  }
  if (skipDeleteLoops && loop->hasAttr(kDeleteLoopAttr)) {
    return true;
  }
  return false;
}

static mlir::scf::ForOp findVectorAttrTargetLoop(mlir::scf::ForOp startLoop, bool skipDeleteLoops) {
  bool restrictToPointLoops = hasPointLoopInAncestorChain(startLoop);

  for (mlir::scf::ForOp curLoop = startLoop; curLoop; curLoop = curLoop->getParentOfType<mlir::scf::ForOp>()) {
    if (shouldSkipVectorAttrCandidate(curLoop, restrictToPointLoops, skipDeleteLoops)) {
      continue;
    }
    return curLoop;
  }

  return {};
}

static void markTransposeLoopChainWithVectorAttr(mlir::scf::ForOp innermostLoop, OpBuilder &builder,
                                                 mlir::scf::ForOp stopLoop = mlir::scf::ForOp()) {
  for (mlir::scf::ForOp curLoop = innermostLoop; curLoop; curLoop = curLoop->getParentOfType<mlir::scf::ForOp>()) {
    if (shouldSkipVectorAttrCandidate(curLoop, false /* restrictToPointLoops */, true /* skipDeleteLoops */)) {
      if (curLoop == stopLoop) {
        break;
      }
      continue;
    }
    if (!stopLoop && !curLoop->hasAttr(kTransposeLoopAttr)) {
      break;
    }

    if (curLoop->hasAttr(kTransposeLoopAttr)) {
      curLoop->removeAttr(kTransposeLoopAttr);
    }
    if (curLoop->hasAttr(kReductionLoopAttr)) {
      curLoop->removeAttr(kReductionLoopAttr);
      ReduceDirection reduceType = getReduceType(curLoop);
      if (reduceType == ReduceDirection::Y) {
        curLoop->setAttr(kReductionYLoopAttr, builder.getUnitAttr());
      } else if (reduceType == ReduceDirection::ALL) {
        curLoop->setAttr(kReductionAllLoopAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
      } else {
        curLoop->setAttr(kReductionXLoopAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
      }
    } else {
      curLoop->setAttr(kVectorAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
    }
    if (curLoop == stopLoop) {
      break;
    }
  }
}

static mlir::scf::ForOp findOutermostTransposeAncestor(mlir::scf::ForOp loop) {
  mlir::scf::ForOp outermost;
  for (mlir::scf::ForOp cur = loop->getParentOfType<mlir::scf::ForOp>(); cur;
       cur = cur->getParentOfType<mlir::scf::ForOp>()) {
    if (cur->hasAttr(kTransposeLoopAttr)) {
      outermost = cur;
    }
  }
  return outermost;
}

static bool hasMultiVecLoopInAncestorChain(mlir::scf::ForOp loop) {
  for (mlir::scf::ForOp cur = loop; cur; cur = cur->getParentOfType<mlir::scf::ForOp>()) {
    if (cur->hasAttr(kMultiVecLoopAttr)) {
      return true;
    }
  }
  return false;
}

// Consume sparse multi-vec markers without requiring every intervening point
// loop to participate. Markers are cleared after all leaf chains are visited so
// a shared leaf-branch prefix remains visible to every peer leaf.
static void markMultiVecLoopChainWithVectorAttr(mlir::scf::ForOp innermostLoop, OpBuilder &builder) {
  for (mlir::scf::ForOp curLoop = innermostLoop; curLoop; curLoop = curLoop->getParentOfType<mlir::scf::ForOp>()) {
    curLoop->removeAttr(kTransposeLoopAttr);
    if (shouldSkipVectorAttrCandidate(curLoop, false /* restrictToPointLoops */, true /* skipDeleteLoops */)) {
      continue;
    }
    if (!curLoop->hasAttr(kMultiVecLoopAttr)) {
      continue;
    }
    curLoop->removeAttr(kBroadcastLoopAttr);
    curLoop->removeAttr(kNotInnerDimensionBroadcastLoopAttr);
    if (curLoop->hasAttr(kVectorAttr) || curLoop->hasAttr(kReductionXLoopAttr) ||
        curLoop->hasAttr(kReductionYLoopAttr) || curLoop->hasAttr(kReductionAllLoopAttr)) {
      continue;
    }
    if (curLoop->hasAttr(kReductionLoopAttr)) {
      curLoop->removeAttr(kReductionLoopAttr);
      ReduceDirection reduceType = getReduceType(curLoop);
      if (reduceType == ReduceDirection::ALL) {
        curLoop->setAttr(kReductionAllLoopAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
      } else {
        curLoop->setAttr(kReductionXLoopAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
      }
    } else {
      curLoop->setAttr(kVectorAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
    }
  }
}

static bool hasReductionVectorAttr(mlir::scf::ForOp loop) {
  return loop && (loop->hasAttr(kReductionLoopAttr) || loop->hasAttr(kReductionXLoopAttr) ||
                  loop->hasAttr(kReductionYLoopAttr) || loop->hasAttr(kReductionAllLoopAttr));
}

static bool isInlineableParallelNonVectorPointLoop(mlir::scf::ForOp loop) {
  if (!loop || !loop->hasAttr(kParallelAxisAttr) || loop.getNumResults() != 0 || !loop.getRegionIterArgs().empty()) {
    return false;
  }
  auto innerAttr = loop->getAttrOfType<IntegerAttr>(kInnerLoopAttr);
  if (!innerAttr || innerAttr.getInt() != 1) {
    return false;
  }
  // A clamped point loop may be empty on a tail tile, so its upper-bound guard
  // must be preserved instead of unconditionally executing the body once.
  if (loop.getUpperBound().getDefiningOp<affine::AffineMinOp>()) {
    return false;
  }
  return !loop->hasAttr(kVectorAttr) && !loop->hasAttr(kMultiVecLoopAttr) && !loop->hasAttr(kTransposeLoopAttr) &&
         !loop->hasAttr(kBroadcastLoopAttr) && !loop->hasAttr(kNotInnerDimensionBroadcastLoopAttr) &&
         !hasReductionVectorAttr(loop);
}

static void inlinePointLoopWithLowerBound(mlir::scf::ForOp loop, OpBuilder &builder) {
  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(loop);
  loop.getInductionVar().replaceAllUsesWith(loop.getLowerBound());

  SmallVector<Operation *, kSmallVectorSizeSixteen> opsToMove;
  std::transform(loop.getBody()->without_terminator().begin(), loop.getBody()->without_terminator().end(),
                 std::back_inserter(opsToMove), [](Operation &op) { return &op; });
  for (Operation *op : opsToMove) {
    op->moveBefore(loop);
  }
  loop.erase();
}

static void inlineParallelNonVectorPointLoops(func::FuncOp funcOp, OpBuilder &builder) {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeEight> loopsToInline;
  funcOp.walk([&loopsToInline](mlir::scf::ForOp loop) {
    if (isInlineableParallelNonVectorPointLoop(loop)) {
      loopsToInline.push_back(loop);
    }
  });

  for (mlir::scf::ForOp loop : loopsToInline) {
    if (isInlineableParallelNonVectorPointLoop(loop)) {
      inlinePointLoopWithLowerBound(loop, builder);
    }
  }
}

static void markBroadcastLoopChainWithVectorAttr(mlir::scf::ForOp vectorTarget, OpBuilder &builder) {
  vectorTarget.walk([&vectorTarget, &builder](mlir::scf::ForOp loop) {
    if (!loop || loop == vectorTarget || hasReductionVectorAttr(loop)) {
      return;
    }
    loop->setAttr(kBroadcastLoopAttr, builder.getI64IntegerAttr(getLoopExtent(loop)));
  });
}

static void markReduceYParentWithVectorAttr(mlir::scf::ForOp loop, OpBuilder &builder) {
  bool restrictToPointLoops = hasPointLoopInAncestorChain(loop);
  for (mlir::scf::ForOp curLoop = loop; curLoop; curLoop = curLoop->getParentOfType<mlir::scf::ForOp>()) {
    if (curLoop->hasAttr(kReductionLoopAttr)) {
      curLoop->removeAttr(kReductionLoopAttr);
      continue;
    }
    if (shouldSkipVectorAttrCandidate(curLoop, restrictToPointLoops, true /* skipDeleteLoops */)) {
      continue;
    }
    curLoop->setAttr(kVectorAttr, builder.getI64IntegerAttr(getLoopExtent(curLoop)));
    break;
  }
}

// Mark all innermost scf.for loops with vector attribute.
static void markInnermostLoopsWithVectorAttr(func::FuncOp funcOp, OpBuilder &builder) {
  funcOp->walk([&builder](mlir::scf::ForOp forOp) {
    if (!isInnermostScfLoop(forOp)) {
      if (forOp->hasAttr(kReductionLoopAttr)) {
        forOp->removeAttr(kReductionLoopAttr);
      }
      return;
    }

    auto reduceType = ReduceDirection::UNKNOWN;
    const bool hasReductionAttr = forOp->hasAttr(kReductionLoopAttr);
    // Multi-dim vec is consumed first, including sparse marked ancestors.
    if (hasMultiVecLoopInAncestorChain(forOp)) {
      markMultiVecLoopChainWithVectorAttr(forOp, builder);
      return;
    }
    if (forOp->hasAttr(kTransposeLoopAttr)) {
      markTransposeLoopChainWithVectorAttr(forOp, builder);
      return;
    }
    // set vector attribute to innermost loops
    if (!hasReductionAttr) {
      if (mlir::scf::ForOp transposeAncestor = findOutermostTransposeAncestor(forOp)) {
        markTransposeLoopChainWithVectorAttr(forOp, builder, transposeAncestor);
        return;
      }
      if (mlir::scf::ForOp vectorTarget = findVectorAttrTargetLoop(forOp, false /* skipDeleteLoops */)) {
        if (vectorTarget->hasAttr(kBroadcastLoopAttr)) {
          markBroadcastLoopChainWithVectorAttr(vectorTarget, builder);
          vectorTarget->removeAttr(kBroadcastLoopAttr);
        }
        vectorTarget->setAttr(kVectorAttr, builder.getI64IntegerAttr(getLoopExtent(vectorTarget)));
      }
      return;
    }

    forOp->removeAttr(kReductionLoopAttr);
    reduceType = getReduceType(forOp);
    if (reduceType == ReduceDirection::X) {
      forOp->setAttr(kReductionXLoopAttr, builder.getI64IntegerAttr(getLoopExtent(forOp)));
    } else if (reduceType == ReduceDirection::Y) {
      forOp->setAttr(kReductionYLoopAttr, builder.getUnitAttr());
    } else if (reduceType == ReduceDirection::ALL) {
      forOp->setAttr(kReductionAllLoopAttr, builder.getI64IntegerAttr(getLoopExtent(forOp)));
    }

    if (reduceType == ReduceDirection::Y) {
      markReduceYParentWithVectorAttr(forOp->getParentOfType<mlir::scf::ForOp>(), builder);
    }
  });
  funcOp.walk([](mlir::scf::ForOp loop) {
    loop->removeAttr(kMultiVecLoopAttr);
    loop->removeAttr(kTransposeLoopAttr);
  });
}

static void applySkipTilingFallback(func::FuncOp funcOp, OpBuilder &builder) {
  clearAllBroadcastLoopAttrs(funcOp);
  markInnermostLoopsWithVectorAttr(funcOp, builder);
  funcOp->setAttr(kBlockDimAttr, builder.getI64IntegerAttr(1));
}

// Set hacc.block_dim attribute to funcOp based on outermost tiled loop's upper bound
static void setBlockDimAttribute(func::FuncOp funcOp, OpBuilder &builder) {
  if (funcOp->hasAttr(kBlockDimAttr)) {
    return;
  }
  // Find the first outermost scf.for loop in the function body
  Block *body = &funcOp.getBody().front();
  mlir::scf::ForOp outermostLoop;

  for (Operation &op : *body) {
    if (auto forOp = dyn_cast<mlir::scf::ForOp>(&op)) {
      outermostLoop = forOp;
      break;
    }
  }

  if (outermostLoop) {
    Value kernelnum = outermostLoop.getUpperBound();
    // Try to get constant value
    if (auto constantKernelnum = getConstantIndexValue(kernelnum)) {
      funcOp->setAttr(kBlockDimAttr, builder.getI64IntegerAttr(constantKernelnum.value()));
    } else {
      funcOp->setAttr(kBlockDimAttr, builder.getI64IntegerAttr(getNpuCoreNum(funcOp)));
    }
  }
}

// Inline loops marked with delete when they are guaranteed to execute exactly once.
static void inlineDeleteMarkedLoops(func::FuncOp funcOp, OpBuilder &builder) {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeEight> loopsToInline;

  funcOp->walk([&loopsToInline](mlir::scf::ForOp forOp) {
    if (!forOp->hasAttr(kDeleteLoopAttr)) {
      return;
    }
    loopsToInline.push_back(forOp);
  });

  // Inline these loops by moving their body operations to their parent block
  for (auto loop : loopsToInline) {
    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(loop);

    Block *loopBody = loop.getBody();

    // Handle iter_args: replace region iter args with loop's init args
    for (auto [regionArg, initArg] : llvm::zip(loop.getRegionIterArgs(), loop.getInitArgs())) {
      regionArg.replaceAllUsesWith(initArg);
    }

    // Replace loop IV with constant 0 (since it only executes once with iv=0)
    Value iv = loop.getInductionVar();
    Value c0 = builder.create<arith::ConstantIndexOp>(loop.getLoc(), 0);
    iv.replaceAllUsesWith(c0);

    // Move all operations from loop body to parent block (except terminator)
    SmallVector<Operation *, kSmallVectorSizeSixteen> opsToMove;
    std::transform(loopBody->without_terminator().begin(), loopBody->without_terminator().end(),
                   std::back_inserter(opsToMove), [](Operation &op) { return &op; });
    std::for_each(opsToMove.begin(), opsToMove.end(), [&loop](Operation *op) { op->moveBefore(loop); });

    // Handle yield operands: these become the loop's results
    auto yieldOp = dyn_cast<mlir::scf::YieldOp>(loopBody->getTerminator());
    if (yieldOp) {
      loop.replaceAllUsesWith(yieldOp.getOperands());
    } else {
      loop.replaceAllUsesWith(ValueRange{});
    }

    // Erase the loop
    loop.erase();
  }
}

// Helper: Build tiling function signature (add tiling key and data memref args)
static void buildTilingFunctionSignature(const TilingSignatureParams &params, SmallVector<Type> &argTypes,
                                         SmallVector<Type> &resTypes) {
  const auto &origTy = params.origTy;
  const auto &ctx = params.ctx;
  auto &builder = params.builder;
  const auto &tilingStructMemrefSize = params.tilingStructMemrefSize;
  argTypes.assign(origTy.getInputs().begin(), origTy.getInputs().end());

  auto i64Ty = builder.getI64Type();
  auto llvmPtrTy = LLVM::LLVMPointerType::get(ctx);
  auto memrefTy = MemRefType::get({tilingStructMemrefSize}, i64Ty);

  argTypes.push_back(llvmPtrTy);
  argTypes.push_back(memrefTy);

  resTypes.clear();
}

// Helper: Create and initialize tiling function (set attrs, write tiling key)
static func::FuncOp createAndInitTilingFunc(func::FuncOp originalKernel, ArrayRef<Type> argTypes,
                                            ArrayRef<Type> resTypes, OpBuilder &builder, int64_t tilingKey) {
  auto *ctx = builder.getContext();
  auto loc = originalKernel.getLoc();

  std::string baseName = originalKernel.getSymName().str();
  std::string name = baseName + "_" + formatTilingKeySuffix(tilingKey) + "_tiling_function";

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(originalKernel);

  auto f = builder.create<func::FuncOp>(loc, name, FunctionType::get(ctx, argTypes, resTypes));
  f.addEntryBlock();

  copyHaccIOAttrsFrom(originalKernel, f);
  f->setAttr(hacc::HACCFuncTypeAttr::name, hacc::HACCFuncTypeAttr::get(ctx, hacc::HACCFuncType::HOST));

  unsigned numArgs = f.getNumArguments();
  unsigned keyIdx = numArgs - kTilingFuncReservedArgCount;
  unsigned tilingDataIdx = numArgs - kTilingDataArgOffset;
  setTilingKeyAndDataArgAttrs(f, keyIdx, tilingDataIdx, ctx);

  // Write tiling key.
  OpBuilder b(&f.getBody().front(), f.getBody().front().end());
  Value tilingKeyPtr = f.getArgument(keyIdx);
  Value strategyValue = b.create<arith::ConstantIntOp>(loc, tilingKey, kI64BitWidth);
  b.create<LLVM::StoreOp>(loc, strategyValue, tilingKeyPtr);

  return f;
}

static void createTilingFuncReturn(func::FuncOp tilingFunc, bool writeDummyTilingData) {
  auto loc = tilingFunc.getLoc();
  OpBuilder b(&tilingFunc.getBody().front(), tilingFunc.getBody().front().end());
  if (writeDummyTilingData) {
    Value idx = b.create<arith::ConstantIndexOp>(loc, 0);
    Value val = b.create<arith::ConstantIntOp>(loc, 1, b.getI64Type());
    b.create<memref::StoreOp>(loc, val, tilingFunc.getArgument(tilingFunc.getNumArguments() - 1), ValueRange{idx});
  }
  b.create<func::ReturnOp>(loc);
}

struct TileSizeStoreContext {
  mutable func::FuncOp tilingFunc;
  mutable func::FuncOp originalKernel;
  OpBuilder &builder;
  Location loc;
  Value dataMem;
  Type i64Type;
  Type indexType;
  int64_t dynamicTileCoreNum;
};

struct BandTileStoreContext {
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<unsigned> tileSizes;
  ArrayRef<int> constraintMaxs;
  ArrayRef<DynamicAxisMapping> dynamicMappings;
  ArrayRef<Value> parallelOuterTiles;
  MutableArrayRef<Value> firstLevelStepI64Cache;
  ArrayRef<char> multiVecAxisMask;
  ArrayRef<int64_t> axisAlignUnits;
  int64_t maxVectorTile;
};

static Value castToI64(const TileSizeStoreContext &ctx, Value value) {
  return ctx.builder.create<arith::IndexCastOp>(ctx.loc, ctx.i64Type, value);
}

static LogicalResult computeDynamicLevelNTile(const TileSizeStoreContext &ctx, const BandTileStoreContext &bandCtx,
                                              size_t tileIdx, int constraintMax, Value &out) {
  const auto &mapping = bandCtx.dynamicMappings[tileIdx];
  if (!mapping.upperBound) {
    ctx.tilingFunc.emitError("dynamic axis upper bound missing for tile index " + std::to_string(tileIdx));
    return failure();
  }
  std::string failureReason;
  Value dim =
    cloneUpperBoundDefinition(mapping.upperBound, ctx.originalKernel, ctx.tilingFunc, ctx.builder, &failureReason);
  if (!dim) {
    auto diag =
      ctx.tilingFunc.emitError("failed to clone dynamic axis upper bound for tile index " + std::to_string(tileIdx));
    if (!failureReason.empty()) {
      diag << ": " << failureReason;
    }
    return failure();
  }
  out = emitDynamicTilePerDim({ctx.loc, ctx.builder, dim, constraintMax, ctx.dynamicTileCoreNum});
  return success();
}

static Value computeStaticTileSizeI64(const TileSizeStoreContext &ctx, unsigned tileSize) {
  return ctx.builder.create<arith::ConstantIntOp>(ctx.loc, static_cast<int64_t>(tileSize), kI64BitWidth);
}

static Value computeDynamicVectorTileSizeI64(const TileSizeStoreContext &ctx, const BandTileStoreContext &bandCtx,
                                             size_t dimIdx) {
  auto firstActive = llvm::find(bandCtx.multiVecAxisMask, static_cast<char>(true));
  if (firstActive == bandCtx.multiVecAxisMask.end() ||
      dimIdx != static_cast<size_t>(firstActive - bandCtx.multiVecAxisMask.begin())) {
    return bandCtx.firstLevelStepI64Cache[dimIdx];
  }

  Value budget = computeStaticTileSizeI64(ctx, static_cast<unsigned>(bandCtx.maxVectorTile));
  for (size_t inner = dimIdx + 1; inner < bandCtx.band.size(); ++inner) {
    if (!bandCtx.multiVecAxisMask[inner]) {
      continue;
    }
    int64_t alignUnit = inner < bandCtx.axisAlignUnits.size() ? std::max<int64_t>(bandCtx.axisAlignUnits[inner], 1) : 1;
    Value align = computeStaticTileSizeI64(ctx, static_cast<unsigned>(alignUnit));
    Value aligned = ctx.builder.create<arith::CeilDivSIOp>(ctx.loc, bandCtx.firstLevelStepI64Cache[inner], align);
    aligned = ctx.builder.create<arith::MulIOp>(ctx.loc, aligned, align);
    budget = ctx.builder.create<arith::DivSIOp>(ctx.loc, budget, aligned);
  }
  return ctx.builder.create<arith::MinSIOp>(ctx.loc, bandCtx.firstLevelStepI64Cache[dimIdx], budget);
}

static Value computeSecondLevelTileSizeI64(const TileSizeStoreContext &ctx, const BandTileStoreContext &bandCtx,
                                           size_t dimIdx, unsigned tileSize) {
  if (!bandCtx.multiVecAxisMask.empty() && bandCtx.maxVectorTile > 0) {
    if (!bandCtx.multiVecAxisMask[dimIdx]) {
      return bandCtx.firstLevelStepI64Cache[dimIdx];
    }
    return computeDynamicVectorTileSizeI64(ctx, bandCtx, dimIdx);
  }
  Value staticTileSizeI64 = computeStaticTileSizeI64(ctx, tileSize);
  Value staticTileSize = ctx.builder.create<arith::IndexCastOp>(ctx.loc, ctx.indexType, staticTileSizeI64);
  Value firstLevelStep =
    ctx.builder.create<arith::IndexCastOp>(ctx.loc, ctx.indexType, bandCtx.firstLevelStepI64Cache[dimIdx]);
  Value minVal = ctx.builder.create<arith::MinSIOp>(ctx.loc, staticTileSize, firstLevelStep);
  return castToI64(ctx, minVal);
}

static bool shouldReuseFirstLevelTile(const BandTileStoreContext &ctx, size_t level, size_t dimIdx) {
  return level > 0 && ctx.maxVectorTile > 0 && dimIdx < ctx.multiVecAxisMask.size() && !ctx.multiVecAxisMask[dimIdx] &&
         ctx.firstLevelStepI64Cache[dimIdx];
}

static LogicalResult storeOneTileSize(const TileSizeStoreContext &ctx, BandTileStoreContext &bandCtx, size_t tileIdx,
                                      size_t memrefOffset) {
  auto &builder = ctx.builder;
  Value idx = builder.create<arith::ConstantIndexOp>(ctx.loc, memrefOffset);
  unsigned tileSize = bandCtx.tileSizes[tileIdx];
  size_t bandSize = bandCtx.band.size();
  size_t level = tileIdx / bandSize;
  size_t dimIdx = tileIdx % bandSize;

  Value stepI64;

  if (level == 0 && dimIdx < bandCtx.parallelOuterTiles.size() && bandCtx.parallelOuterTiles[dimIdx]) {
    stepI64 = castToI64(ctx, bandCtx.parallelOuterTiles[dimIdx]);
  } else if (shouldReuseFirstLevelTile(bandCtx, level, dimIdx)) {
    stepI64 = bandCtx.firstLevelStepI64Cache[dimIdx];
  } else if (tileSize == static_cast<unsigned>(-1)) {
    int constraintMax = (tileIdx < bandCtx.constraintMaxs.size()) ? bandCtx.constraintMaxs[tileIdx] : 0;
    Value step;
    if (level == 0) {
      if (failed(emitLoopTripCountInTilingFunc({ctx.tilingFunc, ctx.originalKernel, bandCtx.band[dimIdx], ctx.builder},
                                               step))) {
        return failure();
      }
    } else {
      if (failed(computeDynamicLevelNTile(ctx, bandCtx, tileIdx, constraintMax, step))) {
        return failure();
      }
    }
    stepI64 = castToI64(ctx, step);
  } else if (level < 1 || !bandCtx.firstLevelStepI64Cache[dimIdx]) {
    stepI64 = computeStaticTileSizeI64(ctx, tileSize);
  } else {
    stepI64 = computeSecondLevelTileSizeI64(ctx, bandCtx, dimIdx, tileSize);
  }

  builder.create<memref::StoreOp>(ctx.loc, stepI64, ctx.dataMem, ValueRange{idx});
  if (level == 0) {
    bandCtx.firstLevelStepI64Cache[dimIdx] = stepI64;
  }
  return success();
}

// Helper: Store tile sizes to memref
static LogicalResult storeTileSizesToMemref(func::FuncOp tilingFunc, func::FuncOp originalKernel,
                                            const BandTilingData &bandData, OpBuilder &builder) {
  auto loc = tilingFunc.getLoc();
  unsigned tilingDataIdx = tilingFunc.getNumArguments() - 1;
  OpBuilder b(&tilingFunc.getBody().front(), tilingFunc.getBody().front().end());
  Value dataMem = tilingFunc.getArgument(tilingDataIdx);
  TileSizeStoreContext storeCtx{tilingFunc,
                                originalKernel,
                                b,
                                loc,
                                dataMem,
                                builder.getI64Type(),
                                builder.getIndexType(),
                                getNpuCoreNum(originalKernel)};
  size_t memrefOffset = 0;

  for (size_t bandIdx = 0; bandIdx < bandData.bands.size(); ++bandIdx) {
    const auto &band = bandData.bands[bandIdx];
    const auto &bandTileSizes = bandData.allBandTileSizes[bandIdx];
    SmallVector<unsigned, kSmallVectorSizeSix> parallelDims;
    collectParallelPrefixDims(band, bandTileSizes, parallelDims);
    SmallVector<Value, kSmallVectorSizeSix> parallelOuterTiles;
    if (failed(
          emitParallelOuterTilesForBand({tilingFunc, originalKernel, band, parallelDims, b}, parallelOuterTiles))) {
      return failure();
    }

    SmallVector<Value, kSmallVectorSizeSix> firstLevelStepI64Cache(band.size(), Value());
    ArrayRef<char> multiVecMask = bandIdx < bandData.allBandMultiVecAxisMasks.size()
                                    ? ArrayRef<char>(bandData.allBandMultiVecAxisMasks[bandIdx])
                                    : ArrayRef<char>();
    ArrayRef<int64_t> alignUnits = bandIdx < bandData.allBandAxisAlignUnits.size()
                                     ? ArrayRef<int64_t>(bandData.allBandAxisAlignUnits[bandIdx])
                                     : ArrayRef<int64_t>();
    BandTileStoreContext bandCtx{band,
                                 bandTileSizes,
                                 bandData.allBandConstraintMaxs[bandIdx],
                                 bandData.allBandDynamicMappings[bandIdx],
                                 parallelOuterTiles,
                                 firstLevelStepI64Cache,
                                 multiVecMask,
                                 alignUnits,
                                 bandData.maxVectorTile};
    for (size_t tileIdx = 0; tileIdx < bandTileSizes.size(); ++tileIdx) {
      if (failed(storeOneTileSize(storeCtx, bandCtx, tileIdx, memrefOffset))) {
        return failure();
      }
      memrefOffset++;
    }
  }

  b.create<func::ReturnOp>(loc);
  return success();
}

struct DynamicTilingFunctionDataParams {
  mutable func::FuncOp originalKernel;
  ArrayRef<LeafBranchBandPlan> leafBranchPlans;
  BandTilingOutput output;
  bool skipTiling;
  bool hasPresetMetadata;
  int64_t tilingKey;
  TilingMetadata *metadata;
  bool enablePto;
};

static LogicalResult prepareDynamicTilingFunctionData(const DynamicTilingFunctionDataParams &params,
                                                      int64_t &tilingStructMemrefSize) {
  auto &bandsToUse = params.output.bandsToUse;
  auto &allBandTileSizes = params.output.allBandTileSizes;
  auto &allBandConstraintMaxs = params.output.allBandConstraintMaxs;
  if (params.skipTiling) {
    bandsToUse.clear();
    return success();
  }

  if (!params.leafBranchPlans.empty()) {
    preprocessLoopAttrsForTileCalculation(params.originalKernel, params.leafBranchPlans.front());
  }
  [[maybe_unused]] auto clearNotInnerBroadcastGuard =
    llvm::make_scope_exit([&kernelRef = params.originalKernel] { clearNotInnerDimensionBroadcastLoopAttr(kernelRef); });
  (void)clearNotInnerBroadcastGuard;
  if (params.hasPresetMetadata) {
    if (params.metadata != nullptr) {
      allBandTileSizes = params.metadata->bandTileSizes;
      allBandConstraintMaxs = params.metadata->bandConstraintMaxs;
    }
  } else {
    size_t levelToTile = 0;
    if (failed(calculateTileSizesForBands(params.originalKernel, true, params.output, levelToTile, params.enablePto))) {
      return failure();
    }
  }
  if (params.metadata && !params.hasPresetMetadata) {
    params.metadata->tilingKey = params.tilingKey;
    params.metadata->bandTileSizes = allBandTileSizes;
    params.metadata->bandConstraintMaxs = allBandConstraintMaxs;
    captureMultiVecMasks(bandsToUse, *params.metadata);
  }

  tilingStructMemrefSize =
    std::accumulate(allBandTileSizes.begin(), allBandTileSizes.end(), int64_t{0},
                    [](int64_t acc, const SmallVector<unsigned, kSmallVectorSizeSix> &bandTileSizes) {
                      return acc + static_cast<int64_t>(bandTileSizes.size());
                    });
  if (tilingStructMemrefSize <= 0) {
    tilingStructMemrefSize = 1;
  }
  return success();
}

// Create default tiling function
static LogicalResult createTilingFuncDefault(const CreateTilingFuncParams &params, func::FuncOp &tilingFunc) {
  auto &originalKernel = params.originalKernel;
  auto &builder = params.builder;
  const auto &isStaticShape = params.isStaticShape;
  const auto &tilingKey = params.tilingKey;
  const auto &metadata = params.metadata;
  auto *mlirCtx = builder.getContext();
  auto origTy = originalKernel.getFunctionType();
  int64_t tilingStructMemrefSize = 1;
  bool hasPresetMetadata = metadata && !metadata->bandTileSizes.empty();
  if (metadata && !hasPresetMetadata) {
    metadata->clear();
  }

  std::vector<LeafBranchBandPlan> leafBranchPlans;
  bool hasUnsupportedTreeShape = false;
  if (failed(buildLeafBranchBandPlans(originalKernel, leafBranchPlans, hasUnsupportedTreeShape))) {
    return failure();
  }
  if (failed(rejectDynamicMultiTopLevelBands(originalKernel, isStaticShape, leafBranchPlans))) {
    return failure();
  }
  std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse;
  collectRepresentativeBands(leafBranchPlans, bandsToUse);
  bool skipTiling = hasUnsupportedTreeShape || leafBranchPlans.size() > 1;

  // Step 1: Dynamic-shape path computes tile metadata to derive tiling struct size.
  std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> allBandTileSizes;
  std::vector<SmallVector<int, kSmallVectorSizeSix>> allBandConstraintMaxs;
  if (!isStaticShape &&
      failed(prepareDynamicTilingFunctionData(
        {originalKernel, leafBranchPlans, BandTilingOutput{bandsToUse, allBandTileSizes, allBandConstraintMaxs},
         skipTiling, hasPresetMetadata, tilingKey, metadata, params.enablePto},
        tilingStructMemrefSize))) {
    return failure();
  }

  // Step 2: Build function signature
  SmallVector<Type> argTypes;
  SmallVector<Type> resTypes;
  mlirCtx->getOrLoadDialect<LLVM::LLVMDialect>();
  buildTilingFunctionSignature({origTy, mlirCtx, builder, tilingStructMemrefSize}, argTypes, resTypes);

  // Step 3: Create and initialize tiling function.
  func::FuncOp f = createAndInitTilingFunc(originalKernel, argTypes, resTypes, builder, tilingKey);

  // Step 4: Static-shape or no-band path doesn't need memref store in create stage.
  if (isStaticShape || bandsToUse.empty()) {
    createTilingFuncReturn(f, !isStaticShape);
    tilingFunc = f;
    return success();
  }

  // Step 5: Build dynamic axis mappings (reuse existing function)
  std::vector<std::vector<DynamicAxisMapping>> allBandDynamicMappings;
  for (size_t bandIdx = 0; bandIdx < bandsToUse.size(); ++bandIdx) {
    const auto &bandTileSizes = allBandTileSizes[bandIdx];
    const auto &curBand = bandsToUse[bandIdx];
    allBandDynamicMappings.push_back(buildDynamicAxisMappingForBand(curBand, bandTileSizes, originalKernel));
  }

  // Step 6: Store tile sizes to memref (with constraint max for dynamic shapes)
  if (failed(storeTileSizesToMemref(
        f, originalKernel,
        BandTilingData{bandsToUse, allBandTileSizes, allBandConstraintMaxs, allBandDynamicMappings,
                       metadata ? ArrayRef<SmallVector<char, kSmallVectorSizeSix>>(metadata->bandMultiVecAxisMasks)
                                : ArrayRef<SmallVector<char, kSmallVectorSizeSix>>(),
                       metadata ? ArrayRef<SmallVector<int64_t, kSmallVectorSizeSix>>(metadata->bandAxisAlignUnits)
                                : ArrayRef<SmallVector<int64_t, kSmallVectorSizeSix>>(),
                       metadata ? metadata->maxVectorTile : 0},
        builder))) {
    return failure();
  }

  tilingFunc = f;
  return success();
}

// Public interface functions
LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape) {
  return createTilingFunctions(originalKernel, builder, out, isStaticShape, static_cast<TilingMetadata *>(nullptr));
}

LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape, TilingMetadata *metadata,
                                    bool enablePto) {
  out.clear();
  func::FuncOp tilingFunc;
  if (failed(createTilingFuncDefault({originalKernel, builder, isStaticShape, kDefaultTilingKey, metadata, enablePto},
                                     tilingFunc))) {
    return failure();
  }
  out[kDefaultTilingKey] = tilingFunc;
  return success();
}

static void collectDynamicVectorCaseBands(func::FuncOp originalKernel,
                                          std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> &bandsToUse) {
  std::vector<LeafBranchBandPlan> plans;
  bool hasUnsupportedTreeShape = false;
  if (succeeded(buildLeafBranchBandPlans(originalKernel, plans, hasUnsupportedTreeShape)) && !hasUnsupportedTreeShape) {
    collectRepresentativeBands(plans, bandsToUse);
  }
}

LogicalResult materializeDynamicSelectorOuterTiles(func::FuncOp originalKernel, func::FuncOp hostTilingFunc,
                                                   const TilingMetadata &metadata, OpBuilder &builder,
                                                   llvm::SmallVectorImpl<Value> &outerTiles) {
  std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands;
  collectDynamicVectorCaseBands(originalKernel, bands);
  if (bands.size() != 1 || metadata.bandTileSizes.size() != 1 ||
      metadata.bandTileSizes.front().size() < bands.front().size()) {
    hostTilingFunc.emitError("dynamic selector expects exactly one representative band");
    return failure();
  }
  const auto &band = bands.front();
  const auto &tileSizes = metadata.bandTileSizes.front();
  SmallVector<unsigned, kSmallVectorSizeSix> parallelDims;
  collectParallelPrefixDims(band, tileSizes, parallelDims);
  SmallVector<Value, kSmallVectorSizeSix> parallelTiles;
  if (failed(
        emitParallelOuterTilesForBand({hostTilingFunc, originalKernel, band, parallelDims, builder}, parallelTiles))) {
    return failure();
  }
  outerTiles.assign(band.size(), Value());
  for (size_t dim = 0; dim < band.size(); ++dim) {
    if (parallelTiles[dim]) {
      outerTiles[dim] = parallelTiles[dim];
    } else if (tileSizes[dim] == static_cast<unsigned>(-1)) {
      if (failed(
            emitLoopTripCountInTilingFunc({hostTilingFunc, originalKernel, band[dim], builder}, outerTiles[dim]))) {
        return failure();
      }
    } else {
      outerTiles[dim] = builder.create<arith::ConstantIndexOp>(hostTilingFunc.getLoc(), tileSizes[dim]);
    }
  }
  return success();
}

LogicalResult createTilingFunctions(func::FuncOp originalKernel, OpBuilder &builder,
                                    DenseMap<int64_t, func::FuncOp> &out, bool isStaticShape,
                                    TilingMetadataMap *metadataByKey, bool enablePto) {
  out.clear();
  if (metadataByKey) {
    metadataByKey->clear();
  }

  TilingMetadata key0Metadata;
  func::FuncOp tilingFunc;
  if (failed(createTilingFuncDefault(
        {originalKernel, builder, isStaticShape, kDefaultTilingKey, metadataByKey ? &key0Metadata : nullptr, enablePto},
        tilingFunc))) {
    return failure();
  }
  std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse;
  if (!isStaticShape && metadataByKey) {
    collectDynamicVectorCaseBands(originalKernel, bandsToUse);
  }

  SmallVector<TilingMetadata, kSmallVectorSizeThree> cases;
  if (!isStaticShape && metadataByKey) {
    cases = buildDynamicVectorCaseMetadata(bandsToUse, key0Metadata, enablePto);
  }
  if (!cases.empty() && cases.front().maxVectorTile > 0) {
    tilingFunc.erase();
    if (failed(createTilingFuncDefault(
          {originalKernel, builder, isStaticShape, kDefaultTilingKey, &cases.front(), enablePto}, tilingFunc))) {
      return failure();
    }
    key0Metadata = cases.front();
  }
  out[kDefaultTilingKey] = tilingFunc;
  if (!metadataByKey) {
    return success();
  }
  if (!key0Metadata.empty()) {
    (*metadataByKey)[kDefaultTilingKey] = key0Metadata;
  }

  for (size_t i = 1; i < cases.size(); ++i) {
    TilingMetadata metadata = cases[i];
    func::FuncOp caseTilingFunc;
    if (failed(createTilingFuncDefault(
          {originalKernel, builder, isStaticShape, metadata.tilingKey, &metadata, enablePto}, caseTilingFunc))) {
      return failure();
    }
    out[metadata.tilingKey] = caseTilingFunc;
    (*metadataByKey)[metadata.tilingKey] = std::move(metadata);
  }
  return success();
}

// Helper: Build dynamic axis mapping for a single band
static std::vector<DynamicAxisMapping> buildDynamicAxisMappingForBand(ArrayRef<mlir::scf::ForOp> band,
                                                                      ArrayRef<unsigned> bandTileSizes,
                                                                      func::FuncOp originalKernel) {
  std::vector<DynamicAxisMapping> bandDynamicMapping;

  for (size_t tileIdx = 0; tileIdx < bandTileSizes.size(); ++tileIdx) {
    unsigned tileSize = bandTileSizes[tileIdx];
    if (tileSize == static_cast<unsigned>(-1)) {
      // Dynamic tile size: trace back to memref argument
      size_t axisIdx = tileIdx % band.size();
      mlir::scf::ForOp forOp = band[axisIdx];
      Value upperBound = forOp.getUpperBound();

      auto [argIndex, dimIndex] = traceDynamicUpperBound(upperBound, originalKernel);
      if (argIndex >= 0 && dimIndex >= 0) {
        bandDynamicMapping.push_back({static_cast<unsigned>(argIndex), static_cast<unsigned>(dimIndex), upperBound});
      } else {
        // Keep the real upper bound for create-side cloning. Do not invent a
        // memref.dim fallback; callers that need direct memref mapping should fail explicitly.
        bandDynamicMapping.push_back({UINT_MAX, UINT_MAX, upperBound});
      }
    } else {
      // Static tile size
      bandDynamicMapping.push_back({UINT_MAX, UINT_MAX, Value()});
    }
  }

  return bandDynamicMapping;
}

static void initializeEmptyMultiVecMasks(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                         TilingMetadata &metadata) {
  metadata.bandMultiVecAxisMasks.clear();
  metadata.bandMultiVecAxisMasks.reserve(bands.size());
  for (const auto &band : bands) {
    metadata.bandMultiVecAxisMasks.emplace_back(band.size(), static_cast<char>(false));
  }
}

static void captureMultiVecMasks(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                 TilingMetadata &metadata) {
  initializeEmptyMultiVecMasks(bands, metadata);
  for (size_t bandIdx = 0; bandIdx < bands.size(); ++bandIdx) {
    for (size_t axisIdx = 0; axisIdx < bands[bandIdx].size(); ++axisIdx) {
      metadata.bandMultiVecAxisMasks[bandIdx][axisIdx] =
        static_cast<char>(bands[bandIdx][axisIdx]->hasAttr(kMultiVecLoopAttr));
    }
  }
}

static bool isZeroBasedUnitStepLoop(mlir::scf::ForOp loop) {
  std::optional<int64_t> lb = getConstantIndexValue(loop.getLowerBound());
  std::optional<int64_t> step = getConstantIndexValue(loop.getStep());
  return lb && step && *lb == 0 && *step == 1;
}

struct DynamicVectorCaseContext {
  ArrayRef<mlir::scf::ForOp> band;
  ArrayRef<unsigned> baseTileSizes;
  SmallVector<int64_t, kSmallVectorSizeSix> alignUnits;
  size_t bandSize = 0;
  size_t target = 0;
  size_t maxVectorRank = 0;
  int64_t maxTile = 0;
  SmallVector<int64_t, kSmallVectorSizeThree> maxTiles;
};

static bool initializeDynamicVectorCaseContext(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse,
                                               const TilingMetadata &baseMetadata, DynamicVectorCaseContext &ctx) {
  if (bandsToUse.size() != 1 || baseMetadata.bandTileSizes.size() != 1 || baseMetadata.bandConstraintMaxs.size() != 1) {
    return false;
  }
  ctx.band = bandsToUse.front();
  ctx.baseTileSizes = baseMetadata.bandTileSizes.front();
  ctx.bandSize = ctx.band.size();
  if (ctx.bandSize == 0 || ctx.baseTileSizes.size() != ctx.bandSize * kSmallVectorSizeTwo ||
      baseMetadata.bandMultiVecAxisMasks.size() != 1 ||
      baseMetadata.bandMultiVecAxisMasks.front().size() != ctx.bandSize ||
      std::any_of(ctx.band.begin(), ctx.band.end(),
                  [](mlir::scf::ForOp loop) { return loop->hasAttr(kTransposeLoopAttr); }) ||
      (ctx.band.back()->hasAttr(kReductionLoopAttr) && getReduceType(ctx.band.back()) == ReduceDirection::Y)) {
    return false;
  }
  auto targetIt = llvm::find(baseMetadata.bandMultiVecAxisMasks.front(), static_cast<char>(true));
  if (targetIt == baseMetadata.bandMultiVecAxisMasks.front().end()) {
    return false;
  }
  ctx.target = static_cast<size_t>(targetIt - baseMetadata.bandMultiVecAxisMasks.front().begin());
  ctx.maxTile = ctx.baseTileSizes[ctx.bandSize + ctx.target];
  ctx.maxTiles = getDynamicVectorCaseMaxTiles(ctx.band[ctx.target], ctx.maxTile);
  ctx.maxTile = ctx.maxTiles.front();
  llvm::transform(ctx.band, std::back_inserter(ctx.alignUnits), [](mlir::scf::ForOp loop) {
    auto attr = loop->getAttrOfType<IntegerAttr>(kDynamicVectorAlignUnitAttr);
    return attr ? attr.getInt() : 0;
  });
  return ctx.maxTile > 1 && ctx.alignUnits[ctx.target] > 0;
}

static bool canExtendDynamicVectorCase(const DynamicVectorCaseContext &ctx, size_t axis) {
  // Representative bands may cross supported non-perfect or leaf-branch edges.
  // Match static multi-vector expansion instead of requiring a strict perfect edge.
  return ctx.target - axis < ctx.maxVectorRank && ctx.alignUnits[axis] > 0 && isZeroBasedUnitStepLoop(ctx.band[axis]) &&
         !ctx.band[axis]->hasAttr(kNotInnerDimensionBroadcastLoopAttr) &&
         !ctx.band[axis]->hasAttr(kReductionLoopAttr) && axis + 1 < ctx.bandSize;
}

static TilingMetadata buildDynamicVectorKey0(const DynamicVectorCaseContext &ctx, const TilingMetadata &baseMetadata,
                                             int64_t &nextAxis, bool &reachedDynamic) {
  constexpr unsigned dynamicTile = static_cast<unsigned>(-1);
  TilingMetadata key0 = baseMetadata;
  key0.tilingKey = kDefaultTilingKey;
  key0.maxVectorTile = ctx.maxTile;
  key0.bandAxisAlignUnits.assign(1, ctx.alignUnits);
  key0.bandMultiVecAxisMasks.front().assign(ctx.bandSize, static_cast<char>(false));
  key0.bandMultiVecAxisMasks.front()[ctx.target] = static_cast<char>(true);

  int64_t remaining = ctx.maxTile;
  int64_t targetAlign = ctx.alignUnits[ctx.target];
  int64_t targetAligned =
    ceilDivPositive(std::max<int64_t>(ctx.baseTileSizes[ctx.target], 1), targetAlign) * targetAlign;
  reachedDynamic = ctx.baseTileSizes[ctx.target] == dynamicTile;
  bool canContinue = reachedDynamic || targetAligned <= remaining;
  if (!reachedDynamic && targetAligned <= remaining) {
    key0.bandTileSizes.front()[ctx.bandSize + ctx.target] = ctx.baseTileSizes[ctx.target];
    remaining /= targetAligned;
  }

  nextAxis = static_cast<int64_t>(ctx.target) - 1;
  while (!reachedDynamic && canContinue && nextAxis >= 0) {
    size_t axis = static_cast<size_t>(nextAxis);
    if (!canExtendDynamicVectorCase(ctx, axis) || remaining < kSmallVectorSizeTwo) {
      break;
    }
    key0.bandMultiVecAxisMasks.front()[axis] = static_cast<char>(true);
    if (ctx.baseTileSizes[axis] == dynamicTile) {
      key0.bandTileSizes.front()[ctx.bandSize + axis] = static_cast<unsigned>(ctx.maxTile);
      reachedDynamic = true;
      --nextAxis;
      break;
    }
    int64_t aligned =
      ceilDivPositive(std::max<int64_t>(ctx.baseTileSizes[axis], 1), ctx.alignUnits[axis]) * ctx.alignUnits[axis];
    --nextAxis;
    if (aligned > remaining) {
      key0.bandTileSizes.front()[ctx.bandSize + axis] = static_cast<unsigned>(ctx.maxTile);
      break;
    }
    key0.bandTileSizes.front()[ctx.bandSize + axis] = ctx.baseTileSizes[axis];
    remaining /= aligned;
  }
  return key0;
}

static void appendOuterDynamicVectorCases(const DynamicVectorCaseContext &ctx, int64_t nextAxis, bool reachedDynamic,
                                          SmallVectorImpl<TilingMetadata> &cases) {
  constexpr unsigned dynamicTile = static_cast<unsigned>(-1);
  TilingMetadata previous = cases.back();
  for (int64_t key = 1; reachedDynamic && key <= kSmallVectorSizeTwo && nextAxis >= 0; ++key, --nextAxis) {
    if (static_cast<size_t>(key) >= ctx.maxTiles.size()) {
      break;
    }
    size_t axis = static_cast<size_t>(nextAxis);
    if (!canExtendDynamicVectorCase(ctx, axis)) {
      break;
    }
    TilingMetadata metadata = previous;
    metadata.tilingKey = key;
    metadata.maxVectorTile = ctx.maxTiles[static_cast<size_t>(key)];
    metadata.selectorOuterTileIndices.clear();
    metadata.selectorAlignUnits.clear();
    for (size_t inner = axis + 1; inner < ctx.bandSize; ++inner) {
      if (previous.bandMultiVecAxisMasks.front()[inner]) {
        metadata.selectorOuterTileIndices.push_back(static_cast<unsigned>(inner));
        metadata.selectorAlignUnits.push_back(ctx.alignUnits[inner]);
      }
    }
    metadata.selectorMinTile = kSmallVectorSizeTwo;
    metadata.bandMultiVecAxisMasks.front()[axis] = static_cast<char>(true);
    metadata.bandTileSizes.front()[ctx.bandSize + axis] =
      ctx.baseTileSizes[axis] == dynamicTile ? static_cast<unsigned>(metadata.maxVectorTile) : ctx.baseTileSizes[axis];
    cases.push_back(metadata);
    previous = std::move(metadata);
  }
}

static SmallVector<TilingMetadata, kSmallVectorSizeThree> buildDynamicVectorCaseMetadata(
  ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse, const TilingMetadata &baseMetadata,
  bool enablePto) {
  SmallVector<TilingMetadata, kSmallVectorSizeThree> cases;
  DynamicVectorCaseContext ctx;
  if (!initializeDynamicVectorCaseContext(bandsToUse, baseMetadata, ctx)) {
    cases.push_back(baseMetadata);
    return cases;
  }
  ctx.maxVectorRank = enablePto ? kMaxPtoVectorRank : ctx.bandSize;
  int64_t nextAxis = 0;
  bool reachedDynamic = false;
  cases.push_back(buildDynamicVectorKey0(ctx, baseMetadata, nextAxis, reachedDynamic));
  appendOuterDynamicVectorCases(ctx, nextAxis, reachedDynamic, cases);
  return cases;
}

// Emit per-dim dynamic tile-size: min(constraintMax, dim) if constraintMax > 0,
// else ceildiv(dim, dynamicTileCoreNum).
static Value emitDynamicTilePerDim(const DynamicTilePerDimParams &params) {
  const auto &loc = params.loc;
  auto &builder = params.builder;
  const auto &dim = params.dim;
  const auto &constraintMax = params.constraintMax;
  const auto &dynamicTileCoreNum = params.dynamicTileCoreNum;
  if (constraintMax > 0) {
    Value constraintMaxVal = builder.create<arith::ConstantIndexOp>(loc, constraintMax);
    Value cmp = builder.create<arith::CmpIOp>(loc, arith::CmpIPredicate::slt, constraintMaxVal, dim);
    return builder.create<arith::SelectOp>(loc, cmp, constraintMaxVal, dim);
  }
  Value coreNum = builder.create<arith::ConstantIndexOp>(loc, dynamicTileCoreNum);
  return builder.create<arith::CeilDivSIOp>(loc, dim, coreNum);
}

// Helper: Compute dynamic tile size value (ceildiv(dim, coreNum))
static LogicalResult computeDynamicTileSizeValue(const DynamicAxisMapping &mapping, int constraintMax,
                                                 const KernelBuildContext &kbc, Value &result) {
  auto &originalKernel = kbc.originalKernel;
  const auto &loc = kbc.loc;
  auto &builder = kbc.builder;
  if (mapping.inputMemrefIndex == UINT_MAX || mapping.dimIndex == UINT_MAX ||
      mapping.inputMemrefIndex >= originalKernel.getNumArguments()) {
    return failure();
  }
  Value memrefArg = originalKernel.getArgument(mapping.inputMemrefIndex);
  if (!isa<MemRefType>(memrefArg.getType())) {
    return failure();
  }
  Value dimIndexVal = builder.create<arith::ConstantIndexOp>(loc, mapping.dimIndex);
  Value dim = builder.create<memref::DimOp>(loc, memrefArg, dimIndexVal);
  result = emitDynamicTilePerDim({loc, builder, dim, constraintMax, getNpuCoreNum(originalKernel)});
  return success();
}

struct StaticTileValueParams {
  unsigned tileSize;
  ArrayRef<DynamicAxisMapping> dynamicMappings;
  ArrayRef<int> constraintMaxs;
  size_t tileIdx;
};

static LogicalResult materializeStaticTileValue(const KernelBuildContext &kbc, const StaticTileValueParams &params,
                                                Value &tileSizeValue) {
  if (params.tileSize != static_cast<unsigned>(-1)) {
    tileSizeValue = kbc.builder.create<arith::ConstantIndexOp>(kbc.loc, static_cast<int64_t>(params.tileSize));
    return success();
  }
  const auto &mapping = params.dynamicMappings[params.tileIdx];
  int constraintMax = (params.tileIdx < params.constraintMaxs.size()) ? params.constraintMaxs[params.tileIdx] : 0;
  return computeDynamicTileSizeValue(mapping, constraintMax, kbc, tileSizeValue);
}

// Helper: Prepare tile sizes for static shape
static LogicalResult prepareTileSizesForStaticShape(
  const KernelBuildContext &kbc, const BandTilingOutput &bandData,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues) {
  auto &originalKernel = kbc.originalKernel;
  const auto &bandsToUse = bandData.bandsToUse;
  const auto &allBandTileSizes = bandData.allBandTileSizes;
  const auto &allBandConstraintMaxs = bandData.allBandConstraintMaxs;
  if (bandsToUse.size() != allBandTileSizes.size() || bandsToUse.size() != allBandConstraintMaxs.size()) {
    originalKernel.emitError("inconsistent band metadata when preparing static tile values");
    return failure();
  }

  // Build dynamic axis mappings for all bands.
  std::vector<std::vector<DynamicAxisMapping>> allBandDynamicMappings;
  for (size_t bandIdx = 0; bandIdx < bandsToUse.size(); ++bandIdx) {
    const auto &bandTileSizes = allBandTileSizes[bandIdx];
    const auto &curBand = bandsToUse[bandIdx];
    allBandDynamicMappings.push_back(buildDynamicAxisMappingForBand(curBand, bandTileSizes, originalKernel));
  }

  // Compute tile size values (with constraint max for dynamic axes)
  for (size_t bandIdx = 0; bandIdx < bandsToUse.size(); ++bandIdx) {
    const auto &bandTileSizes = allBandTileSizes[bandIdx];
    const auto &bandConstraintMaxs = allBandConstraintMaxs[bandIdx];
    const auto &bandDynamicMapping = allBandDynamicMappings[bandIdx];
    SmallVector<Value, kSmallVectorSizeSix> tileSizeValues;

    for (size_t tileIdx = 0; tileIdx < bandTileSizes.size(); ++tileIdx) {
      unsigned tileSize = bandTileSizes[tileIdx];
      Value tileSizeValue;
      if (failed(materializeStaticTileValue(kbc, {tileSize, bandDynamicMapping, bandConstraintMaxs, tileIdx},
                                            tileSizeValue))) {
        originalKernel.emitError("Failed to compute dynamic tile size for band " + std::to_string(bandIdx) + " tile " +
                                 std::to_string(tileIdx));
        return failure();
      }

      tileSizeValues.push_back(tileSizeValue);
    }

    allTileSizeValues.push_back(tileSizeValues);
  }

  return success();
}

struct DynamicApplyTileValueContext {
  mlir::Location loc;
  OpBuilder &builder;
  Value tileSizesMemref;
  ArrayRef<unsigned> tileSizes;
  ArrayRef<unsigned> parallelDims;
  ArrayRef<char> multiVecMask;
  int64_t maxVectorTile;
  size_t bandSize;
  size_t memrefOffset;
};

static Value materializeDynamicApplyTileValue(const DynamicApplyTileValueContext &ctx, ArrayRef<Value> priorValues,
                                              size_t tileIdx) {
  size_t dimIdx = tileIdx % ctx.bandSize;
  unsigned tileSize = ctx.tileSizes[tileIdx];
  if (tileIdx < ctx.bandSize && tileSize != static_cast<unsigned>(-1) &&
      llvm::find(ctx.parallelDims, static_cast<unsigned>(dimIdx)) == ctx.parallelDims.end()) {
    return ctx.builder.create<arith::ConstantIndexOp>(ctx.loc, tileSize);
  }

  auto firstActive = llvm::find(ctx.multiVecMask, static_cast<char>(true));
  bool hasMultiVec = ctx.maxVectorTile > 0 && firstActive != ctx.multiVecMask.end();
  if (tileIdx >= ctx.bandSize && hasMultiVec && dimIdx != static_cast<size_t>(firstActive - ctx.multiVecMask.begin())) {
    return priorValues[dimIdx];
  }
  if (tileIdx >= ctx.bandSize && !hasMultiVec && tileSize != static_cast<unsigned>(-1)) {
    if (std::optional<int64_t> firstTile = getConstantIndexValue(priorValues[dimIdx])) {
      return ctx.builder.create<arith::ConstantIndexOp>(ctx.loc, std::min<int64_t>(*firstTile, tileSize));
    }
  }

  Value idx = ctx.builder.create<arith::ConstantIndexOp>(ctx.loc, ctx.memrefOffset + tileIdx);
  Value loaded = ctx.builder.create<memref::LoadOp>(ctx.loc, ctx.tileSizesMemref, ValueRange{idx});
  return ctx.builder.create<arith::IndexCastOp>(ctx.loc, ctx.builder.getIndexType(), loaded);
}

// Helper: Prepare tile sizes from memref (dynamic shape)
static LogicalResult prepareTileSizesFromMemref(
  const PrepareTileSizesFromMemrefParams &params,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues) {
  auto &originalKernel = params.originalKernel;
  const auto &bands = params.bands;
  const auto &loc = params.loc;
  const auto &allBandTileSizesInt = params.allBandTileSizesInt;
  const auto &allBandMultiVecAxisMasks = params.allBandMultiVecAxisMasks;
  const auto &maxVectorTile = params.maxVectorTile;
  auto args = originalKernel.getArguments();
  if (args.empty()) {
    originalKernel.emitError("originalKernel must have at least one argument (tileSizesMemref)");
    return failure();
  }

  Value tileSizesMemref = args.back();
  auto memrefType = dyn_cast<MemRefType>(tileSizesMemref.getType());
  if (!memrefType || memrefType.getRank() != 1 || !memrefType.getElementType().isInteger(kI64BitWidth)) {
    std::string typeStr;
    llvm::raw_string_ostream os(typeStr);
    os << tileSizesMemref.getType();
    originalKernel.emitError("Last argument (tileSizesMemref) must be memref<?xi64>, got: " + typeStr);
    return failure();
  }

  size_t memrefOffset = 0;

  if (bands.size() != allBandTileSizesInt.size()) {
    originalKernel.emitError("inconsistent band metadata when loading tile sizes from memref");
    return failure();
  }

  for (size_t bandIdx = 0; bandIdx < bands.size(); ++bandIdx) {
    const auto &band = bands[bandIdx];
    const auto &bandTileSizes = allBandTileSizesInt[bandIdx];
    size_t bandSize = band.size();
    size_t bandTileSizesCount = bandTileSizes.size();
    if (bandSize == 0 || bandTileSizesCount == 0 || bandTileSizesCount % bandSize != 0) {
      originalKernel.emitError("invalid dynamic tile metadata for band " + std::to_string(bandIdx));
      return failure();
    }

    SmallVector<Value, kSmallVectorSizeSix> tileSizeValues;
    tileSizeValues.reserve(bandTileSizesCount);
    SmallVector<unsigned, kSmallVectorSizeSix> parallelDims;
    collectParallelPrefixDims(band, bandTileSizes, parallelDims);
    ArrayRef<char> multiVecMask =
      bandIdx < allBandMultiVecAxisMasks.size() ? ArrayRef<char>(allBandMultiVecAxisMasks[bandIdx]) : ArrayRef<char>();
    DynamicApplyTileValueContext tileCtx{loc,          params.builder, tileSizesMemref, bandTileSizes, parallelDims,
                                         multiVecMask, maxVectorTile,  bandSize,        memrefOffset};

    for (size_t i = 0; i < bandTileSizesCount; ++i) {
      tileSizeValues.push_back(materializeDynamicApplyTileValue(tileCtx, tileSizeValues, i));
    }

    allTileSizeValues.push_back(tileSizeValues);
    memrefOffset += bandTileSizesCount;
  }

  return success();
}

static bool hasValidMultiVecMaskLayout(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                       ArrayRef<SmallVector<char, kSmallVectorSizeSix>> masks) {
  if (masks.empty()) {
    return true;
  }
  if (masks.size() != bands.size()) {
    return false;
  }
  for (auto [band, mask] : llvm::zip_equal(bands, masks)) {
    if (mask.size() != band.size()) {
      return false;
    }
  }
  return true;
}

static bool hasUsableCachedTilingMetadata(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                          const TilingMetadata &metadata) {
  if (metadata.empty() || metadata.bandTileSizes.size() != bands.size() ||
      metadata.bandConstraintMaxs.size() != bands.size() ||
      !hasValidMultiVecMaskLayout(bands, metadata.bandMultiVecAxisMasks)) {
    return false;
  }
  for (size_t bandIdx = 0; bandIdx < bands.size(); ++bandIdx) {
    size_t bandSize = bands[bandIdx].size();
    if (bandSize == 0 || metadata.bandTileSizes[bandIdx].empty() ||
        metadata.bandTileSizes[bandIdx].size() % bandSize != 0 ||
        metadata.bandTileSizes[bandIdx].size() != metadata.bandConstraintMaxs[bandIdx].size()) {
      return false;
    }
  }
  return true;
}

static void applyMetadataMultiVecMasks(ArrayRef<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bands,
                                       ArrayRef<SmallVector<char, kSmallVectorSizeSix>> masks) {
  if (masks.empty()) {
    return;
  }
  for (size_t bandIdx = 0; bandIdx < bands.size(); ++bandIdx) {
    const auto &band = bands[bandIdx];
    const auto &mask = masks[bandIdx];
    for (size_t loopIdx = 0; loopIdx < band.size(); ++loopIdx) {
      mlir::scf::ForOp loop = band[loopIdx];
      if (mask[loopIdx]) {
        loop->setAttr(kMultiVecLoopAttr, UnitAttr::get(loop.getContext()));
      } else {
        loop->removeAttr(kMultiVecLoopAttr);
      }
    }
  }
}

static LogicalResult wrapFunctionBodyWithFor(func::FuncOp func, OpBuilder &builder) {
  Location loc = func.getLoc();

  if (!func.getBody().hasOneBlock()) {
    func.emitError("wrapFunctionBodyWithFor currently supports only single-block functions");
    return failure();
  }

  Block &entryBlock = func.getBody().front();
  Operation *terminator = entryBlock.getTerminator();
  if (terminator == nullptr) {
    func.emitError("entry block has no terminator");
    return failure();
  }

  llvm::SmallVector<Operation *, kSmallVectorSizeSixteen> opsToMove;
  llvm::SmallPtrSet<Operation *, 16> movedOps;
  for (Operation &op : entryBlock.without_terminator()) {
    // Keep view metadata outside only when its operands stay outside.
    bool isMetadata = isa<arith::ConstantOp, memref::CollapseShapeOp, memref::ExpandShapeOp,
                          memref::SubViewOp, memref::CastOp, memref::ReinterpretCastOp>(op);
    bool dependsOnMovedOp = llvm::any_of(op.getOperands(), [&](Value operand) {
      return movedOps.contains(operand.getDefiningOp());
    });
    if (isMetadata && !dependsOnMovedOp) {
      continue;
    }
    opsToMove.push_back(&op);
    movedOps.insert(&op);
  }
  builder.setInsertionPoint(terminator);

  Value lb = builder.create<arith::ConstantIndexOp>(loc, 0);
  Value ub = builder.create<arith::ConstantIndexOp>(loc, 1);
  Value step = builder.create<arith::ConstantIndexOp>(loc, 1);
  auto forOp = builder.create<scf::ForOp>(loc, lb, ub, step);
  Block *forBody = forOp.getBody();
  Operation *forTerminator = forBody->getTerminator();
  for (Operation *op : opsToMove) {
    op->moveBefore(forTerminator);
  }
  return success();
}

static LogicalResult prepareLeafBranchPlansForApply(func::FuncOp originalKernel, OpBuilder &builder,
                                                    std::vector<LeafBranchBandPlan> &leafBranchPlans,
                                                    bool isStaticShape, bool &shouldReturnEarly) {
  shouldReturnEarly = false;
  bool hasUnsupportedTreeShape = false;
  if (failed(buildLeafBranchBandPlans(originalKernel, leafBranchPlans, hasUnsupportedTreeShape))) {
    return failure();
  }
  if (failed(rejectDynamicMultiTopLevelBands(originalKernel, isStaticShape, leafBranchPlans))) {
    return failure();
  }

  // Remaining unsupported shapes and static multiple top-level bands keep stage-1 skip behavior.
  if (hasUnsupportedTreeShape || leafBranchPlans.size() > 1) {
    applySkipTilingFallback(originalKernel, builder);
    shouldReturnEarly = true;
    return success();
  }

  if (leafBranchPlans.empty()) {
    if (failed(wrapFunctionBodyWithFor(originalKernel, builder))) {
      return failure();
    }
    markInnermostLoopsWithVectorAttr(originalKernel, builder);

    if (failed(buildLeafBranchBandPlans(originalKernel, leafBranchPlans, hasUnsupportedTreeShape))) {
      return failure();
    }

    if (hasUnsupportedTreeShape || leafBranchPlans.size() > 1) {
      applySkipTilingFallback(originalKernel, builder);
      shouldReturnEarly = true;
      return success();
    }
  }

  return success();
}

static LogicalResult prepareTileMetadataForApply(
  const PrepareTileMetadataParams &params, const BuildContext &bc,
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> &allTileSizeValues) {
  auto &originalKernel = params.originalKernel;
  const auto &isStaticShape = params.isStaticShape;
  auto &bandOutput = params.bandOutput;
  const auto &metadata = params.metadata;
  auto &builder = bc.builder;
  const auto &loc = bc.loc;
  auto &bandsToUse = bandOutput.bandsToUse;
  auto &allBandTileSizesInt = bandOutput.allBandTileSizes;
  auto &allBandConstraintMaxs = bandOutput.allBandConstraintMaxs;
  bool usedCachedMetadata = !isStaticShape && metadata && hasUsableCachedTilingMetadata(bandsToUse, *metadata);
  if (usedCachedMetadata) {
    allBandTileSizesInt = metadata->bandTileSizes;
    allBandConstraintMaxs = metadata->bandConstraintMaxs;
    applyMetadataMultiVecMasks(bandsToUse, metadata->bandMultiVecAxisMasks);
  }

  if (!usedCachedMetadata) {
    // Always calculate tile sizes first to get unsigned values (with constraint max for dynamic axes)
    size_t levelToTile = 0;
    if (failed(calculateTileSizesForBands(originalKernel, true,
                                          BandTilingOutput{bandsToUse, allBandTileSizesInt, allBandConstraintMaxs},
                                          levelToTile, params.enablePto))) {
      return failure();
    }
  }

  // Then prepare Value representations based on shape type.
  allTileSizeValues.clear();
  allTileSizeValues.reserve(bandsToUse.size());

  if (isStaticShape) {
    // Static shape: materialize Value tile sizes from the already solved tile metadata.
    if (failed(prepareTileSizesForStaticShape(KernelBuildContext{originalKernel, loc, builder, bc.constantCache},
                                              BandTilingOutput{bandsToUse, allBandTileSizesInt, allBandConstraintMaxs},
                                              allTileSizeValues))) {
      return failure();
    }
    return success();
  }

  // Dynamic shape: load tile sizes from memref (but we already have unsigned values)
  return prepareTileSizesFromMemref(
    {originalKernel, bandsToUse, loc, builder, allBandTileSizesInt,
     usedCachedMetadata ? ArrayRef<SmallVector<char, kSmallVectorSizeSix>>(metadata->bandMultiVecAxisMasks)
                        : ArrayRef<SmallVector<char, kSmallVectorSizeSix>>(),
     usedCachedMetadata ? metadata->maxVectorTile : 0},
    allTileSizeValues);
}

static LogicalResult applySingleLinearBandDecoupled(const SingleLinearBandParams &params, int64_t &nextNodeId) {
  const auto &originalKernel = params.originalKernel;
  auto &builder = params.builder;
  const auto &bandIdx = params.bandIdx;
  const auto &band = params.band;
  const auto &tileSizeValues = params.tileSizeValues;
  const auto &tileSizesInt = params.tileSizesInt;
  const auto &useRuntimeTileCounts = params.useRuntimeTileCounts;
  if (band.empty() || tileSizeValues.size() != tileSizesInt.size() || tileSizeValues.size() % band.size() != 0) {
    return emitTilingFailure(originalKernel, "invalid linear-band tiling metadata for band " + Twine(bandIdx));
  }

  auto bandSize = static_cast<unsigned>(band.size());
  auto tileLevels = static_cast<unsigned>(tileSizeValues.size() / bandSize);
  if (tileLevels == 0) {
    return emitTilingFailure(originalKernel, "empty tile levels for linear band " + Twine(bandIdx));
  }

  SmallVector<unsigned, kSmallVectorSizeSix> parallelDims;
  collectParallelPrefixDims(band, tileSizesInt, parallelDims);
  int64_t parallelUseCore = 0;
  Operation *parallelMapLoop = nullptr;
  mlir::scf::ForOp parallelTileLoop;
  SmallVector<Value, kSmallVectorSizeSix> parallelTileCoordByDim;
  int64_t extraCores = createParallelMapAndTileLoop(
    {originalKernel, band, tileSizeValues, tileSizesInt, parallelDims, useRuntimeTileCounts, builder},
    {parallelMapLoop, parallelTileLoop, parallelTileCoordByDim, parallelUseCore});

  // Decouple linear chain tiling by axis (outer->inner):
  // i{j{k}} -> i1,i2,i3{j1,j2,j3{k1,k2,k3}}.
  if (failed(applyDecoupledAxisTiling({originalKernel, builder, "linear", band, tileSizeValues, tileSizesInt,
                                       parallelMapLoop, parallelTileLoop, parallelTileCoordByDim, useRuntimeTileCounts},
                                      nextNodeId))) {
    return failure();
  }

  emitStaticDispatchTail(parallelTileLoop, extraCores);
  return success();
}

static void buildLeafBranchTileSlices(const LeafBranchTileSlicesInput &in, const LeafBranchTileSlicesOutput &out) {
  auto &plan = in.plan;
  const auto &band = in.band;
  const auto &tileSizeValues = in.tileSizeValues;
  const auto &tileSizesInt = in.tileSizesInt;
  const auto &bandSize = in.bandSize;
  const auto &tileLevels = in.tileLevels;
  auto &prefixBand = out.prefixBand;
  auto &prefixTileValues = out.prefixTileValues;
  auto &prefixTileSizesInt = out.prefixTileSizesInt;
  // Shared prefix axes are tiled first (e.g. i1,i2,i3), then each leaf axis is tiled independently.
  for (unsigned dim = 0; dim < plan.representativeLeafDim; ++dim) {
    prefixBand.push_back(band[dim]);
  }

  prefixTileValues.reserve(tileLevels * plan.representativeLeafDim);
  prefixTileSizesInt.reserve(tileLevels * plan.representativeLeafDim);
  for (unsigned level = 0; level < tileLevels; ++level) {
    for (unsigned dim = 0; dim < plan.representativeLeafDim; ++dim) {
      size_t idx = static_cast<size_t>(level) * bandSize + dim;
      prefixTileValues.push_back(tileSizeValues[idx]);
      prefixTileSizesInt.push_back(tileSizesInt[idx]);
    }
  }
}

static LogicalResult collectAndTagLeafBranchLoops(const CollectTagLeafBranchParams &params, int64_t &nextNodeId,
                                                  SmallVector<int64_t, kSmallVectorSizeSix> &branchRootNodeIds) {
  const auto &originalKernel = params.originalKernel;
  auto &builder = params.builder;
  const auto &bandIdx = params.bandIdx;
  auto &plan = params.plan;
  const auto &band = params.band;
  mlir::scf::ForOp representativeLeaf = band[plan.representativeLeafDim];
  auto branchPoint = representativeLeaf->getParentOfType<mlir::scf::ForOp>();
  if (!branchPoint) {
    return emitTilingFailure(originalKernel, "failed to locate leaf-branch parent loop for band " + Twine(bandIdx));
  }

  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> branchRoots;
  collectDirectChildLoopsInOrder(branchPoint, branchRoots);
  if (branchRoots.size() < kSmallVectorSizeTwo || branchRoots.size() != plan.branchBands.size() ||
      llvm::find(branchRoots, representativeLeaf) == branchRoots.end()) {
    return emitTilingFailure(originalKernel, "invalid leaf-branch structure for band " + Twine(bandIdx));
  }

  branchRootNodeIds.clear();
  branchRootNodeIds.reserve(branchRoots.size());
  for (auto [branchIdx, branchRoot] : llvm::enumerate(branchRoots)) {
    const auto &branchBand = plan.branchBands[branchIdx];
    for (auto [dim, branchLoop] : llvm::enumerate(branchBand)) {
      size_t representativeDim = plan.representativeLeafDim + dim;
      bool usesMultiVec = representativeDim < band.size() && band[representativeDim]->hasAttr(kMultiVecLoopAttr);
      if (usesMultiVec) {
        branchLoop->setAttr(kMultiVecLoopAttr, builder.getUnitAttr());
      } else {
        branchLoop->removeAttr(kMultiVecLoopAttr);
      }
    }
    int64_t nodeId = nextNodeId++;
    branchRoot->setAttr(kTreeNodeIdAttr, builder.getI64IntegerAttr(nodeId));
    branchBand.back()->setAttr(kTreeLeafAttr, builder.getUnitAttr());
    branchRootNodeIds.push_back(nodeId);
  }
  return success();
}

static void buildBranchTileValues(const ApplyLeafBandsParams &params, unsigned branchSize,
                                  SmallVectorImpl<Value> &branchTileValues,
                                  SmallVectorImpl<unsigned> &branchTileSizesInt) {
  branchTileValues.clear();
  branchTileSizesInt.clear();
  branchTileValues.reserve(params.tileLevels * branchSize);
  branchTileSizesInt.reserve(params.tileLevels * branchSize);
  for (unsigned level = 0; level < params.tileLevels; ++level) {
    for (unsigned dim = 0; dim < branchSize; ++dim) {
      size_t idx =
        static_cast<size_t>(level) * params.bandSize + params.plan.representativeLeafDim + static_cast<size_t>(dim);
      branchTileValues.push_back(params.tileSizeValues[idx]);
      branchTileSizesInt.push_back(params.tileSizesInt[idx]);
    }
  }
}

static LogicalResult applyLeafBandsByNodeId(const ApplyLeafBandsParams &params) {
  auto &originalKernel = params.originalKernel;
  auto &builder = params.builder;
  const auto &bandIdx = params.bandIdx;
  for (auto [branchIdx, nodeId] : llvm::enumerate(params.branchRootNodeIds)) {
    mlir::scf::ForOp activeRoot;
    if (failed(findUniqueLoopByTreeNodeId(originalKernel, nodeId, activeRoot))) {
      return emitTilingFailure(originalKernel, "failed to locate unique branch loop by temporary node id");
    }
    if (branchIdx >= params.plan.branchBands.size()) {
      return emitTilingFailure(originalKernel, "invalid branch metadata for band " + Twine(bandIdx));
    }
    SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> activeBand;
    if (failed(collectSingleChain(activeRoot, activeBand)) ||
        activeBand.size() != params.plan.branchBands[branchIdx].size()) {
      return emitTilingFailure(originalKernel, "failed to rebuild branch chain for band " + Twine(bandIdx));
    }

    SmallVector<Value, kSmallVectorSizeSix> branchTileValues;
    SmallVector<unsigned, kSmallVectorSizeSix> branchTileSizesInt;
    buildBranchTileValues(params, activeBand.size(), branchTileValues, branchTileSizesInt);
    if (failed(applyDecoupledAxisTiling({originalKernel,
                                         builder,
                                         "branch",
                                         activeBand,
                                         branchTileValues,
                                         branchTileSizesInt,
                                         nullptr,
                                         mlir::scf::ForOp(),
                                         {},
                                         params.useRuntimeTileCounts},
                                        params.nextNodeId))) {
      return emitTilingFailure(originalKernel, "Failed to apply branch tiling for band " + Twine(bandIdx));
    }
  }
  return success();
}

static LogicalResult applySingleLeafBranchBandDecoupled(const SingleLeafBranchBandParams &params, int64_t &nextNodeId) {
  const auto &originalKernel = params.originalKernel;
  auto &builder = params.builder;
  const auto &bandIdx = params.bandIdx;
  const auto &plan = params.plan;
  const auto &band = params.band;
  const auto &tileSizeValues = params.tileSizeValues;
  const auto &tileSizesInt = params.tileSizesInt;
  const auto &useRuntimeTileCounts = params.useRuntimeTileCounts;
  if (band.empty() || plan.representativeLeafDim == 0 || plan.representativeLeafDim >= band.size() ||
      tileSizeValues.size() != tileSizesInt.size() || tileSizeValues.size() % band.size() != 0) {
    return emitTilingFailure(originalKernel, "invalid leaf-branch tiling metadata for band " + Twine(bandIdx));
  }

  auto bandSize = static_cast<unsigned>(band.size());
  auto tileLevels = static_cast<unsigned>(tileSizeValues.size() / bandSize);
  if (tileLevels == 0) {
    return emitTilingFailure(originalKernel, "empty tile levels for leaf-branch band " + Twine(bandIdx));
  }

  SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix> prefixBand;
  SmallVector<Value, kSmallVectorSizeSix> prefixTileValues;
  SmallVector<unsigned, kSmallVectorSizeSix> prefixTileSizesInt;
  buildLeafBranchTileSlices({plan, band, tileSizeValues, tileSizesInt, bandSize, tileLevels},
                            {prefixBand, prefixTileValues, prefixTileSizesInt});

  int64_t prefixParallelUseCore = 0;
  SmallVector<unsigned, kSmallVectorSizeSix> prefixParallelDims;
  collectParallelPrefixDims(prefixBand, prefixTileSizesInt, prefixParallelDims);
  Operation *prefixParallelMapLoop = nullptr;
  mlir::scf::ForOp prefixParallelTileLoop;
  SmallVector<Value, kSmallVectorSizeSix> prefixParallelTileCoordByDim;
  int64_t extraCores = createParallelMapAndTileLoop(
    {originalKernel, prefixBand, prefixTileValues, prefixTileSizesInt, prefixParallelDims, useRuntimeTileCounts,
     builder},
    {prefixParallelMapLoop, prefixParallelTileLoop, prefixParallelTileCoordByDim, prefixParallelUseCore});

  SmallVector<int64_t, kSmallVectorSizeSix> branchRootNodeIds;
  if (failed(
        collectAndTagLeafBranchLoops({originalKernel, builder, bandIdx, plan, band}, nextNodeId, branchRootNodeIds))) {
    return failure();
  }

  if (failed(applyDecoupledAxisTiling(
        {originalKernel, builder, "shared-prefix", prefixBand, prefixTileValues, prefixTileSizesInt,
         prefixParallelMapLoop, prefixParallelTileLoop, prefixParallelTileCoordByDim, useRuntimeTileCounts},
        nextNodeId))) {
    return failure();
  }

  if (failed(applyLeafBandsByNodeId({originalKernel, builder, bandIdx, plan, branchRootNodeIds, tileSizeValues,
                                     tileSizesInt, bandSize, tileLevels, useRuntimeTileCounts, nextNodeId}))) {
    return failure();
  }
  emitStaticDispatchTail(prefixParallelTileLoop, extraCores);
  return success();
}

static LogicalResult applyAllBandsWithPlans(func::FuncOp originalKernel, OpBuilder &builder,
                                            const std::vector<LeafBranchBandPlan> &leafBranchPlans,
                                            const BandApplyData &bandData, bool useRuntimeTileCounts) {
  const auto &bandsToUse = bandData.bandsToUse;
  const auto &allTileSizeValues = bandData.allTileSizeValues;
  const auto &allBandTileSizesInt = bandData.allBandTileSizesInt;
  if (bandsToUse.size() != leafBranchPlans.size()) {
    originalKernel.emitError("representative bands and leaf-branch plans mismatch");
    return failure();
  }

  int64_t nextNodeId = 0;
  for (size_t bandIdx = 0; bandIdx < bandsToUse.size(); ++bandIdx) {
    const auto &band = bandsToUse[bandIdx];
    const auto &tileSizeValues = allTileSizeValues[bandIdx];
    const auto &tileSizesInt = allBandTileSizesInt[bandIdx];
    const LeafBranchBandPlan &plan = leafBranchPlans[bandIdx];

    LogicalResult status =
      plan.hasLeafBranching
        ? applySingleLeafBranchBandDecoupled(
            {originalKernel, builder, bandIdx, plan, band, tileSizeValues, tileSizesInt, useRuntimeTileCounts},
            nextNodeId)
        : applySingleLinearBandDecoupled(
            {originalKernel, builder, bandIdx, band, tileSizeValues, tileSizesInt, useRuntimeTileCounts}, nextNodeId);
    if (failed(status)) {
      return failure();
    }

    clearTemporaryLoopIdentificationAttrs(originalKernel, false /* clearPointLoopAttr */);
  }

  return success();
}

static void runApplyPostProcessing(func::FuncOp originalKernel, OpBuilder &builder) {
  // Step 5: Post-processing - mark attributes.
  clearTemporaryLoopIdentificationAttrs(originalKernel, false /* clearPointLoopAttr */);
  inlineDeleteMarkedLoops(originalKernel, builder);
  sinkMultiVecPointLoops(originalKernel);
  markInnermostLoopsWithVectorAttr(originalKernel, builder);
  inlineParallelNonVectorPointLoops(originalKernel, builder);
  clearNotInnerDimensionBroadcastLoopAttr(originalKernel);
  clearTemporaryLoopIdentificationAttrs(originalKernel);
  setBlockDimAttribute(originalKernel, builder);
  clearValuelessBroadcastLoopAttr(originalKernel);
}

LogicalResult applyTilingFromTilingFunc(func::FuncOp originalKernel, OpBuilder &builder, bool isStaticShape) {
  return applyTilingFromTilingFunc(originalKernel, builder, isStaticShape, nullptr);
}

LogicalResult applyTilingFromTilingFunc(func::FuncOp originalKernel, OpBuilder &builder, bool isStaticShape,
                                        const TilingMetadata *metadata, bool enablePto) {
  auto loc = originalKernel.getLoc();

  std::vector<LeafBranchBandPlan> leafBranchPlans;
  bool shouldReturnEarly = false;
  if (failed(
        prepareLeafBranchPlansForApply(originalKernel, builder, leafBranchPlans, isStaticShape, shouldReturnEarly))) {
    return failure();
  }
  if (shouldReturnEarly) {
    if (!isStaticShape) return success();
    // Serial reduction_y inherits the width of its selected vector ancestor.
    SmallVector<std::pair<scf::ForOp, int64_t>> axes, fixedAxes;
    SmallVector<StringRef> attrs;
    originalKernel.walk<WalkOrder::PreOrder>([&](scf::ForOp loop) {
      for (auto name : {kVectorAttr, kReductionXLoopAttr, kReductionAllLoopAttr}) {
        if (auto width = loop->getAttrOfType<IntegerAttr>(name)) {
          // A nested vector has its own shape. Keep it whole while fitting its vector ancestor.
          if (llvm::any_of(axes, [&](auto axis) { return axis.first->isProperAncestor(loop); })) {
            fixedAxes.emplace_back(loop, width.getInt());
          } else {
            axes.emplace_back(loop, width.getInt());
            attrs.push_back(name);
          }
          break;
        }
      }
    });
    auto limit = getMaxSingleAxisVectorLength(originalKernel, axes, fixedAxes, enablePto);
    if (failed(limit)) return originalKernel.emitError("no aligned fallback vector width fits UB");
    for (auto [axis, name] : llvm::zip(axes, attrs)) {
      if (axis.second > *limit) axis.first->setAttr(name, builder.getI64IntegerAttr(*limit));
    }
    return success();
  }

  std::vector<SmallVector<mlir::scf::ForOp, kSmallVectorSizeSix>> bandsToUse;
  collectRepresentativeBands(leafBranchPlans, bandsToUse);

  if (!leafBranchPlans.empty()) {
    preprocessLoopAttrsForTileCalculation(originalKernel, leafBranchPlans.front());
  }
  [[maybe_unused]] auto clearNotInnerBroadcastGuard =
    llvm::make_scope_exit([&originalKernel] { clearNotInnerDimensionBroadcastLoopAttr(originalKernel); });
  (void)clearNotInnerBroadcastGuard;

  // Setup builder.
  OpBuilder::InsertionGuard guard(builder);
  Block *body = &originalKernel.getBody().front();
  builder.setInsertionPointToStart(body);

  std::vector<SmallVector<unsigned, kSmallVectorSizeSix>> allBandTileSizesInt;
  std::vector<SmallVector<int, kSmallVectorSizeSix>> allBandConstraintMaxs;
  std::vector<SmallVector<Value, kSmallVectorSizeSix>> allTileSizeValues;
  std::map<int64_t, Value> constantCache;
  if (failed(prepareTileMetadataForApply(
        {originalKernel, isStaticShape, BandTilingOutput{bandsToUse, allBandTileSizesInt, allBandConstraintMaxs},
         metadata, enablePto},
        BuildContext{loc, builder, constantCache}, allTileSizeValues))) {
    return failure();
  }

  if (failed(applyAllBandsWithPlans(originalKernel, builder, leafBranchPlans,
                                    BandApplyData{bandsToUse, allTileSizeValues, allBandTileSizesInt},
                                    !isStaticShape))) {
    return failure();
  }

  runApplyPostProcessing(originalKernel, builder);
  return success();
}

static bool isAncestorOp(mlir::Operation *maybeAncestor, mlir::Operation *op) {
  for (mlir::Operation *p = op->getParentOp(); p != nullptr; p = p->getParentOp()) {
    if (p == maybeAncestor) {
      return true;
    }
  }
  return false;
}

static mlir::LogicalResult verifyBandIsNestedChain(llvm::ArrayRef<mlir::scf::ForOp> band) {
  for (size_t i = 0; i + 1 < band.size(); ++i) {
    if ((band[i] == nullptr) || (band[i + 1] == nullptr)) {
      return mlir::failure();
    }
    mlir::scf::ForOp loopI = band[i];
    mlir::scf::ForOp loopI1 = band[i + 1];
    if (!isAncestorOp(loopI.getOperation(), loopI1.getOperation())) {
      // not a chain from outer to inner
      return mlir::failure();
    }
  }
  return mlir::success();
}

static void collectChainComputeOps(llvm::ArrayRef<mlir::scf::ForOp> band,
                                   llvm::SmallVectorImpl<mlir::Operation *> &ops) {
  ops.clear();
  if (band.empty()) {
    return;
  }

  // NOTE: We only collect ops from the innermost layer!
  // Middle layer ops (pre/post) are already handled by cloneNonPerfectChainIntoPointLoops.
  // If we collect them here, they will be cloned twice, causing SSA dominance errors.

  // innermost layer: collect all ops in its body except terminator
  mlir::scf::ForOp innerLoop = band.back();
  mlir::Block *innerBody = innerLoop.getBody();
  std::transform(innerBody->without_terminator().begin(), innerBody->without_terminator().end(),
                 std::back_inserter(ops), [](mlir::Operation &op) { return &op; });
}
static mlir::LogicalResult cloneComputeIntoInnermostPointLoop(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                              llvm::ArrayRef<mlir::scf::ForOp> tiledLoops,
                                                              unsigned tileSizesNum, mlir::scf::ForOp rootScfForOp,
                                                              mlir::OpBuilder &builder, mlir::IRMapping &mapping) {
  unsigned forNum = band.size();
  if (tiledLoops.size() < tileSizesNum + forNum) {
    return mlir::failure();
  }

  // innermost point loop: last point (idx = tileSizesNum + forNum - 1)
  mlir::scf::ForOp innermostPoint = tiledLoops[tileSizesNum + forNum - 1];
  if (!innermostPoint) {
    return mlir::failure();
  }

  // 1) collect the list of ops to clone
  llvm::SmallVector<mlir::Operation *, kSmallVectorSizeThirtyTwo> computeOps;
  collectChainComputeOps(band, computeOps);
  if (computeOps.empty()) {
    return mlir::success();
  }

  // 2) establish mapping: original band each layer iv -> new point each layer iv
  //    (plus region iter args / results for loops with iter_args).
  initIVMapping(band, tiledLoops, tileSizesNum, mapping);

  // 3) set insertion point.
  mlir::OpBuilder::InsertionGuard g(builder);
  builder.setInsertionPoint(rootScfForOp.getOperation());

  // 4) clone in order (mapping will automatically replace the cloned value with the subsequent op)
  for (mlir::Operation *op : computeOps) {
    builder.clone(*op, mapping);
  }

  return mlir::success();
}

static void splitOpsAroundChildLoop(mlir::scf::ForOp parent, mlir::Operation *childLoopOp,
                                    llvm::SmallVectorImpl<mlir::Operation *> &preOps,
                                    llvm::SmallVectorImpl<mlir::Operation *> &postOps) {
  preOps.clear();
  postOps.clear();

  bool seenChild = false;
  for (mlir::Operation &op : parent.getBody()->without_terminator()) {
    if (&op == childLoopOp) {  // child loop dont clone
      seenChild = true;
      continue;
    }
    if (!seenChild) {
      preOps.push_back(&op);
    } else {
      postOps.push_back(&op);
    }
  }
}

static bool isReductionLoopWithIterArgs(mlir::scf::ForOp loop) {
  return loop && loop->hasAttr(kReductionLoopAttr) && loop.getNumResults() > 0;
}

static bool isLoopResultEscapingBand(mlir::scf::ForOp loop, mlir::scf::ForOp bandRoot) {
  if (!isReductionLoopWithIterArgs(loop) || !bandRoot) {
    return false;
  }
  for (Value res : loop.getResults()) {
    for (Operation *user : res.getUsers()) {
      // Escapes if any user is outside the band root region.
      if (!bandRoot->isAncestor(user)) {
        return true;
      }
    }
  }
  return false;
}

static unsigned getMiddleLevelLoopIndex(unsigned tileSizesNum, unsigned bandSize, unsigned dim) {
  if (bandSize == 0) {
    return tileSizesNum + dim;
  }
  unsigned tileNum = tileSizesNum / bandSize;
  if (tileNum <= 1) {
    return tileSizesNum + dim;
  }
  return (tileNum - 1) * bandSize + dim;
}

// Helper function to initialize the induction variable and region iter args mapping
static void initIVMapping(llvm::ArrayRef<mlir::scf::ForOp> band, llvm::ArrayRef<mlir::scf::ForOp> tiledLoops,
                          unsigned tileSizesNum, mlir::IRMapping &mapping) {
  for (unsigned i = 0; i < band.size(); ++i) {
    mlir::scf::ForOp loop = band[i];

    // Map IVs to point loops. Reduction loops keep their original bounds at point level.
    unsigned pointIdx = tileSizesNum + i;
    unsigned targetIdx = pointIdx;

    mlir::scf::ForOp tiledLoop = tiledLoops[targetIdx];
    if (!loop || !tiledLoop) {
      continue;
    }

    // Map IV
    Value origIV = loop.getInductionVar();
    Value tiledIV = tiledLoop.getInductionVar();
    if (!mapping.contains(origIV)) {
      mapping.map(origIV, tiledIV);
    }

    // Map region iter args (for loops with iter_args)
    for (auto [origArg, tiledArg] : llvm::zip(loop.getRegionIterArgs(), tiledLoop.getRegionIterArgs())) {
      if (!mapping.contains(origArg)) {
        mapping.map(origArg, tiledArg);
      }
    }

    // Map loop results to corresponding tiled loop results.
    unsigned resultIdx = tileSizesNum + i;
    if (resultIdx >= tiledLoops.size()) {
      continue;
    }
    mlir::scf::ForOp resultLoop = tiledLoops[resultIdx];
    if (!resultLoop) {
      continue;
    }
    for (auto [origRes, tiledRes] : llvm::zip(loop.getResults(), resultLoop.getResults())) {
      if (!mapping.contains(origRes)) {
        mapping.map(origRes, tiledRes);
      }
    }
  }
}

static void replaceLoopYield(mlir::scf::ForOp loop, llvm::ArrayRef<mlir::Value> newOperands, mlir::OpBuilder &builder) {
  auto *body = loop.getBody();
  if (body == nullptr) {
    return;
  }

  auto *terminator = body->getTerminator();
  if (terminator == nullptr) {
    return;
  }

  OpBuilder::InsertionGuard guard(builder);
  // CRITICAL: Erase terminator first, then set insertion point to end
  // Setting insertion point to a terminator that will be erased causes issues
  terminator->erase();
  builder.setInsertionPointToEnd(body);
  builder.create<mlir::scf::YieldOp>(loop.getLoc(), newOperands);
}

static mlir::scf::ForOp getUniqueChildLoop(mlir::scf::ForOp loop) {
  mlir::scf::ForOp childLoop;
  for (Operation &op : loop.getBody()->without_terminator()) {
    auto childFor = dyn_cast<mlir::scf::ForOp>(op);
    if (!childFor) {
      continue;
    }
    if (childLoop) {
      return {};
    }
    childLoop = childFor;
  }
  return childLoop;
}

static bool isMultiVecPointLoop(mlir::scf::ForOp loop) {
  return loop && loop->hasAttr(kInnerLoopAttr) && loop->hasAttr(kMultiVecLoopAttr);
}

// Drop the chain-marker attribute (e.g. `kTransposeLoopAttr` or
// `kMultiVecLoopAttr`) on `loop` and any nested point loops also part of the
// chain. Used to abort the sink for one chain when an op can't be safely
// hoisted across a downstream point loop.
static void clearPointLoopChain(mlir::scf::ForOp loop, llvm::StringRef chainAttr,
                                llvm::function_ref<bool(mlir::scf::ForOp)> isPointLoop) {
  for (mlir::scf::ForOp cur = loop; cur && isPointLoop(cur);) {
    mlir::scf::ForOp parentLoop = cur;
    cur->removeAttr(chainAttr);
    cur = mlir::scf::ForOp();
    for (mlir::scf::ForOp innerLoop = getUniqueChildLoop(parentLoop); innerLoop;
         innerLoop = getUniqueChildLoop(innerLoop)) {
      if (isPointLoop(innerLoop)) {
        cur = innerLoop;
        break;
      }
    }
  }
}

static mlir::scf::ForOp findNextContiguousPointLoop(mlir::scf::ForOp pointLoop,
                                                    llvm::function_ref<bool(mlir::scf::ForOp)> isPointLoop,
                                                    mlir::scf::ForOp &nextPointParent) {
  for (mlir::scf::ForOp loop = getUniqueChildLoop(pointLoop); loop; loop = getUniqueChildLoop(loop)) {
    if (isPointLoop(loop)) {
      return loop;
    }
    if (loop->hasAttr(kInnerLoopAttr)) {
      return {};
    }
    nextPointParent = loop;
  }
  return {};
}

// Walk down `pointLoop`'s unique-child chain to locate the nearest matching
// inner point loop. If their bodies allow it (no iter_args / no side-effecting
// non-load ops in between), hoist the independent ops up past `pointLoop` and
// re-nest so `pointLoop` and the next point loop sit back-to-back. Returns
// `true` when one sink step actually happened, `false` otherwise.
static bool sinkPointLoopOnce(mlir::scf::ForOp pointLoop, llvm::StringRef chainAttr,
                              llvm::function_ref<bool(mlir::scf::ForOp)> isPointLoop) {
  mlir::scf::ForOp nextPointParent;
  mlir::scf::ForOp nextPointLoop = findNextContiguousPointLoop(pointLoop, isPointLoop, nextPointParent);
  if (!nextPointLoop || !nextPointParent) {
    return false;
  }

  for (mlir::scf::ForOp loop : {pointLoop, nextPointParent, nextPointLoop}) {
    if (loop.getNumResults() != 0 || !loop.getRegionIterArgs().empty()) {
      return false;
    }
  }

  SmallVector<Operation *, kSmallVectorSizeEight> hoistOps;
  llvm::SmallDenseSet<Value, kSmallVectorSizeEight> dependentValues;
  dependentValues.insert(pointLoop.getInductionVar());
  for (Operation &op : pointLoop.getBody()->without_terminator()) {
    bool dependsOnPointLoop =
      llvm::any_of(op.getOperands(), [&dependentValues](Value operand) { return dependentValues.contains(operand); });
    if (!dependsOnPointLoop) {
      hoistOps.push_back(&op);
      continue;
    }

    if (op.getNumRegions() != 0 || (!isa<memref::LoadOp>(op) && !mlir::isMemoryEffectFree(&op))) {
      clearPointLoopChain(pointLoop, chainAttr, isPointLoop);
      return false;
    }

    for (Value result : op.getResults()) {
      dependentValues.insert(result);
    }
  }
  if (hoistOps.empty()) {
    return false;
  }

  Operation *insertBefore = pointLoop.getOperation();
  for (Operation *op : hoistOps) {
    op->moveBefore(insertBefore);
  }

  nextPointLoop->moveBefore(pointLoop.getBody()->getTerminator());
  pointLoop->moveBefore(nextPointParent.getBody()->getTerminator());
  return true;
}

// Sink only contiguous multi-vec point loops. A non-marked point loop is a
// semantic gap and must keep the original nesting order.
static void sinkPointLoopsByPredicate(func::FuncOp funcOp, llvm::StringRef chainAttr,
                                      llvm::function_ref<bool(mlir::scf::ForOp)> isPointLoop) {
  SmallVector<mlir::scf::ForOp, kSmallVectorSizeEight> pointLoops;
  funcOp.walk([&isPointLoop, &pointLoops](mlir::scf::ForOp loop) {
    if (isPointLoop(loop)) {
      pointLoops.push_back(loop);
    }
  });

  for (mlir::scf::ForOp pointLoop : pointLoops) {
    while (isPointLoop(pointLoop) && sinkPointLoopOnce(pointLoop, chainAttr, isPointLoop)) {
    }
  }
}

static void sinkMultiVecPointLoops(func::FuncOp funcOp) {
  sinkPointLoopsByPredicate(funcOp, kMultiVecLoopAttr, isMultiVecPointLoop);
}

static void updatePointLoopYieldsFromOriginalLoops(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                   llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                   unsigned tileSizesNum, mlir::IRMapping &mapping,
                                                   mlir::OpBuilder &builder) {
  for (unsigned i = 0; i < band.size(); ++i) {
    mlir::scf::ForOp origLoop = band[i];
    if (!origLoop || origLoop.getNumResults() == 0) {
      continue;
    }

    // Update the point loop's yield; wrapper loops will forward results outward.
    unsigned targetIdx = tileSizesNum + i;

    mlir::scf::ForOp targetLoop = tiledLoops[targetIdx];
    auto *origBody = origLoop.getBody();

    if ((origBody == nullptr) || !targetLoop) {
      continue;
    }

    auto yieldOp = dyn_cast<mlir::scf::YieldOp>(origBody->getTerminator());
    if (!yieldOp) {
      continue;
    }

    SmallVector<Value> newOperands;
    newOperands.reserve(yieldOp.getNumOperands());
    std::transform(
      yieldOp.getOperands().begin(), yieldOp.getOperands().end(), std::back_inserter(newOperands),
      [&mapping](Value operand) { return (operand && mapping.contains(operand)) ? mapping.lookup(operand) : operand; });

    if (newOperands.size() != targetLoop.getNumResults()) {
      continue;
    }

    replaceLoopYield(targetLoop, newOperands, builder);
  }
}

static void forwardIterArgsToChildLoop(mlir::scf::ForOp loop, mlir::OpBuilder &builder) {
  if (!loop || loop.getNumResults() == 0) {
    return;
  }

  mlir::scf::ForOp childLoop;
  for (Operation &op : loop.getBody()->without_terminator()) {
    if (auto forOp = dyn_cast<mlir::scf::ForOp>(op)) {
      if (childLoop) {
        return;  // More than one child loop.
      }
      childLoop = forOp;
      continue;
    }
    return;  // Non-loop op present, skip.
  }

  if (!childLoop || childLoop.getNumResults() != loop.getNumResults()) {
    return;
  }

  // Convert ResultRange to SmallVector<Value> for replaceLoopYield
  SmallVector<Value> childResults(childLoop.getResults().begin(), childLoop.getResults().end());
  replaceLoopYield(loop, childResults, builder);
}

static void forwardIterArgsThroughWrapperLoops(llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                               mlir::OpBuilder &builder) {
  for (mlir::scf::ForOp loop : tiledLoops) {
    forwardIterArgsToChildLoop(loop, builder);
  }
}

static LogicalResult collectReduceResultUserOps(mlir::scf::ForOp rootLoop, Operation *userAnchorLoop,
                                                llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet) {
  Block *sourceBlock = userAnchorLoop->getBlock();
  SmallVector<Value, kSmallVectorSizeEight> worklist(rootLoop.getResults().begin(), rootLoop.getResults().end());

  for (size_t i = 0; i < worklist.size(); ++i) {
    Value v = worklist[i];
    for (Operation *user : v.getUsers()) {
      if (user == rootLoop.getOperation()) {
        continue;
      }
      if (user->getBlock() != sourceBlock || user->isBeforeInBlock(userAnchorLoop) || isa<func::ReturnOp>(user)) {
        return failure();
      }
      if (opSet.insert(user).second) {
        worklist.append(user->result_begin(), user->result_end());
      }
    }
  }

  return success();
}

static void collectOpsInOrderAfter(Operation *startOp,
                                   const llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet,
                                   SmallVectorImpl<Operation *> &opsInOrder) {
  for (Operation *op = startOp->getNextNode(); op != nullptr; op = op->getNextNode()) {
    if (opSet.count(op) != 0u) {
      opsInOrder.push_back(op);
    }
  }
}

static void moveOpsAfterLoop(mlir::scf::ForOp destLoop, ArrayRef<Operation *> ops, OpBuilder &builder) {
  Block *destBlock = destLoop->getBlock();

  OpBuilder::InsertionGuard guard(builder);
  auto insertIt = std::next(destLoop->getIterator());
  for (Operation *op : ops) {
    op->moveBefore(destBlock, insertIt);
    insertIt = std::next(op->getIterator());
  }
}

static void replaceUsesInOps(ValueRange oldResults, ValueRange newResults, ArrayRef<Operation *> ops) {
  for (auto [oldRes, newRes] : llvm::zip(oldResults, newResults)) {
    for (Operation *op : ops) {
      op->replaceUsesOfWith(oldRes, newRes);
    }
  }
}

static bool isTriviallyRecreatableConst(Operation *op) { return isa<arith::ConstantOp, arith::ConstantIndexOp>(op); }

static LogicalResult ensureNoExternalUsers(const llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet) {
  for (Operation *op : opSet) {
    for (Value res : op->getResults()) {
      for (Operation *user : res.getUsers()) {
        if (opSet.count(user) == 0u) {
          llvm::errs() << "Sink failed. External user found: " << *user << "\n";
          return failure();
        }
      }
    }
  }
  return success();
}

// Collect operand dependencies for ops to be moved. For constant-like defs after the outer loop,
// mark them for recreation instead of moving.
static LogicalResult collectOperandClosure(Operation *outerLoopOp,
                                           llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &opSet,
                                           llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &recreateOps,
                                           const llvm::DenseSet<Value> &ignoreValues) {
  bool changed = true;
  while (changed) {
    changed = false;
    SmallVector<Operation *, kSmallVectorSizeSixteen> currentOps(opSet.begin(), opSet.end());
    for (Operation *op : currentOps) {
      for (Value operand : op->getOperands()) {
        if (ignoreValues.contains(operand)) {
          continue;
        }
        Operation *defOp = operand.getDefiningOp();
        if (defOp == nullptr) {
          continue;  // Block argument.
        }
        if (defOp->getBlock() != outerLoopOp->getBlock()) {
          return failure();
        }
        if (defOp->isBeforeInBlock(outerLoopOp)) {
          continue;  // Dominates moved ops from outer scope.
        }
        if (isTriviallyRecreatableConst(defOp)) {
          recreateOps.insert(defOp);
          continue;
        }
        if (opSet.insert(defOp).second) {
          changed = true;
        }
      }
    }
  }

  // Ensure moved ops won't leave behind users outside the move set.
  return ensureNoExternalUsers(opSet);
}

static void recreateConstantsForMovedOps(ArrayRef<Operation *> movedOps,
                                         const llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> &recreateOps,
                                         mlir::OpBuilder &builder) {
  if (movedOps.empty() || recreateOps.empty()) {
    return;
  }

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(movedOps.front());

  DenseMap<Value, Value> constMap;
  auto getRecreated = [&constMap, &builder](Value v) -> Value {
    auto it = constMap.find(v);
    if (it != constMap.end()) {
      return it->second;
    }
    Value recreated = recreateConstantOrSelf(v, builder);
    constMap[v] = recreated;
    return recreated;
  };

  for (Operation *op : movedOps) {
    for (OpOperand &operand : op->getOpOperands()) {
      Value v = operand.get();
      Operation *defOp = v.getDefiningOp();
      if ((defOp == nullptr) || (recreateOps.count(defOp) == 0u)) {
        continue;
      }
      operand.set(getRecreated(v));
    }
  }
}

static LogicalResult sinkReduceLoopResultsToMiddleLevel(mlir::scf::ForOp rootLoop, Operation *userAnchorLoop,
                                                        llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                        unsigned tileSizesNum, unsigned bandSize,
                                                        mlir::OpBuilder &builder) {
  if (!isReductionLoopWithIterArgs(rootLoop)) {
    return success();
  }
  if (tiledLoops.empty()) {
    return failure();
  }

  if (!userAnchorLoop) {
    return failure();
  }

  unsigned middleIdx = getMiddleLevelLoopIndex(tileSizesNum, bandSize, 0);
  if (middleIdx >= tiledLoops.size() || !tiledLoops[middleIdx]) {
    return failure();
  }

  mlir::scf::ForOp middleLoop = tiledLoops[middleIdx];
  auto rootResults = rootLoop.getResults();
  if (rootResults.empty()) {
    return success();
  }
  if (rootResults.size() != middleLoop.getNumResults()) {
    return failure();
  }

  llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> opSet;
  if (failed(collectReduceResultUserOps(rootLoop, userAnchorLoop, opSet))) {
    return failure();
  }

  if (opSet.empty()) {
    return success();
  }

  llvm::SmallSet<Operation *, kSmallVectorSizeSixteen> recreateOps;
  llvm::DenseSet<Value> ignoreValues;
  ignoreValues.insert(rootResults.begin(), rootResults.end());
  if (failed(collectOperandClosure(userAnchorLoop, opSet, recreateOps, ignoreValues))) {
    return failure();
  }

  SmallVector<Operation *, kSmallVectorSizeSixteen> opsInOrder;
  collectOpsInOrderAfter(userAnchorLoop, opSet, opsInOrder);
  moveOpsAfterLoop(middleLoop, opsInOrder, builder);
  recreateConstantsForMovedOps(opsInOrder, recreateOps, builder);
  replaceUsesInOps(rootResults, middleLoop.getResults(), opsInOrder);

  return rootLoop.use_empty() ? success() : failure();
}

// Helper function to clone ops to point loop
static void cloneOpsToPointLoop(mlir::scf::ForOp pointLoop, llvm::ArrayRef<mlir::Operation *> ops, bool insertAtStart,
                                mlir::OpBuilder &builder, mlir::IRMapping &mapping) {
  mlir::OpBuilder::InsertionGuard g(builder);

  if (insertAtStart) {
    builder.setInsertionPointToStart(pointLoop.getBody());
  } else {
    // If terminator exists, insert before it; otherwise insert at end
    auto *terminator = pointLoop.getBody()->getTerminator();
    if (terminator != nullptr) {
      builder.setInsertionPoint(terminator);
    } else {
      builder.setInsertionPointToEnd(pointLoop.getBody());
    }
  }

  for (mlir::Operation *op : ops) {
    builder.clone(*op, mapping);
  }
}

// Helper function to clone non-perfect chain into point loops
static mlir::LogicalResult cloneNonPerfectChainIntoPointLoops(llvm::ArrayRef<mlir::scf::ForOp> band,
                                                              llvm::MutableArrayRef<mlir::scf::ForOp> tiledLoops,
                                                              unsigned tileSizesNum, mlir::OpBuilder &builder,
                                                              mlir::IRMapping &mapping) {
  unsigned forNum = band.size();
  if (forNum == 0) {
    return mlir::success();
  }

  if (tiledLoops.size() < tileSizesNum + forNum) {
    return mlir::failure();
  }

  initIVMapping(band, tiledLoops, tileSizesNum, mapping);

  for (unsigned i = 0; i + 1 < forNum; ++i) {
    llvm::SmallVector<mlir::Operation *, kSmallVectorSizeSixteen> pre;
    llvm::SmallVector<mlir::Operation *, kSmallVectorSizeSixteen> post;
    mlir::scf::ForOp parentLoop = band[i];
    mlir::scf::ForOp childLoop = band[i + 1];
    splitOpsAroundChildLoop(parentLoop, childLoop.getOperation(), pre, post);

    // put into the parent loop of tile level 0 (index=i) by default
    mlir::scf::ForOp parentTile0 = tiledLoops[tileSizesNum + i];
    if (!parentTile0) {
      return mlir::failure();
    }

    // pre: put into the beginning of the body (before the child loop op)
    if (!pre.empty()) {
      cloneOpsToPointLoop(parentTile0, pre, true /* insertAtStart */, builder, mapping);
    }

    // post: put into the end of the body (before the yield)
    if (!post.empty()) {
      cloneOpsToPointLoop(parentTile0, post, false /* insertAtStart */, builder, mapping);
    }
  }

  return mlir::success();
}

}  // namespace autotiling
}  // namespace mlir
