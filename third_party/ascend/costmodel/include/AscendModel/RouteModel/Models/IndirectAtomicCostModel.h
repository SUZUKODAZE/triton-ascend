//===- IndirectAtomicCostModel.h - Indirect atomic pricing ----------------===//
//
// Independent cost model + parameter asset for indirect (loaded_index) atomics.
// Indirect atomics lower to __builtin_indirect_atomic (vf_mode=SIMT, per-lane)
// and are priced per element, unlike direct atomics. Kept separate from
// AtomicMemoryCostModel: shared address/mask analysis, independent cost/params.
//
// Zero-regression: cost() returns nullopt when no parameter asset is loaded, so
// the legacy atomic pricing stays authoritative until calibrated.
//
//===----------------------------------------------------------------------===//

#ifndef ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H
#define ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H

#include "AscendModel/RouteModel/StageCostModels.h"
#include "AscendModel/RouteModel/StageRouteCostModel.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>

namespace mlir::ascend {

/// One calibrated indirect-atomic slot: linear (startup + elements/rate) or a
/// measured body curve keyed by logical element count.
struct IndirectAtomicSlot {
  double operationStartupCycles = 0.0;
  double logicalElementsPerCycle = 0.0;
  std::map<int64_t, double> bodySystemCyclesByLogicalElements;
};

/// Independent parameter asset for IndirectAtomicCostModel. Loaded from its own
/// `atomic_indirect` sub-profile (schema_version 1), analogous to
/// IndirectMemoryParameters for indirect load/store.
class IndirectAtomicParameters {
public:
  IndirectAtomicSlot defaultSlot;
  /// Physical program count at which the per-element body was measured. The
  /// cost is scaled by (atomic.physicalProgramCount / referenceProgramCount).
  int64_t referenceProgramCount = 0;
  /// perElem[op][dtype] = scatter (loaded_index) slot.
  std::unordered_map<std::string,
                     std::unordered_map<std::string, IndirectAtomicSlot>>
      perElem;
  /// Keyed by "<op>.<dtype>.loaded_index".
  std::unordered_map<std::string, IndirectAtomicSlot> resultUsed;

  static llvm::Expected<std::shared_ptr<const IndirectAtomicParameters>>
  load(llvm::StringRef path);

  /// Lazily load from $TRITON_ASCEND_ATOMIC_INDIRECT_PROFILE. Returns nullptr
  /// when unset/unreadable so callers fall back to legacy atomic pricing.
  static std::shared_ptr<const IndirectAtomicParameters> get();
};

class IndirectAtomicCostModel {
public:
  /// Price one indirect atomic workload into system cycles, or nullopt to
  /// fall back to the legacy atomic path.
  static std::optional<double>
  cost(const AtomicWorkload &atomic,
       llvm::ArrayRef<AddressPatternSummary> addressPatterns, StageMode mode,
       int64_t superblockFactor, const StageModeProfile &profile);
};

} // namespace mlir::ascend

#endif // ASCENDMODEL_ROUTEMODEL_MODELS_INDIRECTATOMICCOSTMODEL_H
