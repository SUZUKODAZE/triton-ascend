//===- IndirectAtomicCostModel.cpp - Indirect atomic pricing --------------===//

#include "AscendModel/RouteModel/Models/IndirectAtomicCostModel.h"

#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#include <cstdlib>
#include <iterator>

namespace mlir::ascend {

namespace {

double interpolateBody(const std::map<int64_t, double> &curve, double elements,
                       double fallback) {
  if (curve.empty() || elements <= 0.0)
    return fallback;
  const int64_t point = static_cast<int64_t>(elements);
  auto upper = curve.lower_bound(point);
  if (upper == curve.begin())
    return upper->second;
  if (upper == curve.end())
    return std::prev(upper)->second;
  if (upper->first == point)
    return upper->second;
  const auto lower = std::prev(upper);
  const double fraction = (elements - static_cast<double>(lower->first)) /
                          static_cast<double>(upper->first - lower->first);
  return lower->second + fraction * (upper->second - lower->second);
}

bool parseSlot(const llvm::json::Object *object, IndirectAtomicSlot &slot) {
  if (!object)
    return false;
  if (auto v = object->getNumber("operation_startup_system_cycles"))
    slot.operationStartupCycles = *v;
  if (auto v = object->getNumber("logical_elements_per_system_cycle"))
    slot.logicalElementsPerCycle = *v;
  if (const llvm::json::Object *body =
          object->getObject("body_system_cycles_by_logical_elements")) {
    for (const auto &kv : *body) {
      int64_t key = 0;
      if (!llvm::to_integer(std::string(kv.first.str()), key))
        continue;
      double value = 0.0;
      if (auto number = kv.second.getAsNumber())
        value = *number;
      slot.bodySystemCyclesByLogicalElements[key] = value;
    }
  }
  return true;
}

double slotCycles(const IndirectAtomicSlot &slot, double elements) {
  const double linear = slot.logicalElementsPerCycle > 0.0
                            ? slot.operationStartupCycles +
                                  elements / slot.logicalElementsPerCycle
                            : 0.0;
  return interpolateBody(slot.bodySystemCyclesByLogicalElements, elements,
                         linear);
}

} // namespace

llvm::Expected<std::shared_ptr<const IndirectAtomicParameters>>
IndirectAtomicParameters::load(llvm::StringRef path) {
  auto buffer = llvm::MemoryBuffer::getFile(path);
  if (!buffer)
    return llvm::createStringError(buffer.getError(),
                                   "cannot read indirect atomic parameters '%s'",
                                   path.str().c_str());
  auto parsed = llvm::json::parse(buffer.get()->getBuffer());
  if (!parsed)
    return parsed.takeError();
  auto *root = parsed->getAsObject();
  if (!root)
    return llvm::createStringError(std::errc::invalid_argument,
                                   "indirect atomic parameters: not an object");
  auto *parameters = root->getObject("parameters");
  if (!parameters)
    return llvm::createStringError(
        std::errc::invalid_argument,
        "indirect atomic parameters: missing 'parameters'");

  auto result = std::make_shared<IndirectAtomicParameters>();
  if (auto v = parameters->getInteger("reference_program_count"))
    result->referenceProgramCount = *v;
  if (auto *def = parameters->getObject("default"))
    parseSlot(def, result->defaultSlot);

  if (const llvm::json::Object *perElem =
          parameters->getObject("per_elem_ind")) {
    for (const auto &op : *perElem) {
      const llvm::json::Object *dtypes = op.second.getAsObject();
      if (!dtypes)
        continue;
      auto &byDtype = result->perElem[std::string(op.first.str())];
      for (const auto &dt : *dtypes) {
        IndirectAtomicSlot slot;
        if (parseSlot(dt.second.getAsObject(), slot))
          byDtype[std::string(dt.first.str())] = std::move(slot);
      }
    }
  }

  if (const llvm::json::Object *resultUsed =
          parameters->getObject("result_used")) {
    for (const auto &kv : *resultUsed) {
      IndirectAtomicSlot slot;
      if (parseSlot(kv.second.getAsObject(), slot))
        result->resultUsed[std::string(kv.first.str())] = std::move(slot);
    }
  }

  return std::shared_ptr<const IndirectAtomicParameters>(std::move(result));
}

std::shared_ptr<const IndirectAtomicParameters>
IndirectAtomicParameters::get() {
  static std::shared_ptr<const IndirectAtomicParameters> cached =
      []() -> std::shared_ptr<const IndirectAtomicParameters> {
    std::string path;
    const char *env = std::getenv("TRITON_ASCEND_ATOMIC_INDIRECT_PROFILE");
    if (env && *env)
      path = env;
#ifdef TRITON_ASCEND_ATOMIC_INDIRECT_PROFILE_PATH
    else
      path = TRITON_ASCEND_ATOMIC_INDIRECT_PROFILE_PATH;
#endif
    if (path.empty())
      return {};
    auto loaded = IndirectAtomicParameters::load(path);
    if (!loaded) {
      llvm::consumeError(loaded.takeError());
      return {};
    }
    return *loaded;
  }();
  return cached;
}

std::optional<double> IndirectAtomicCostModel::cost(
    const AtomicWorkload &atomic,
    llvm::ArrayRef<AddressPatternSummary> addressPatterns, StageMode mode,
    int64_t superblockFactor, const StageModeProfile &profile) {
  (void)addressPatterns;
  (void)mode;
  (void)superblockFactor;
  (void)profile;

  auto parameters = IndirectAtomicParameters::get();
  if (!parameters)
    return std::nullopt;

  // profileKey() is "<op>.<dtype>".
  const std::string key = atomic.profileKey();
  const size_t dot = key.rfind('.');
  if (dot == std::string::npos)
    return std::nullopt;
  const std::string op = key.substr(0, dot);
  const std::string dtype = key.substr(dot + 1);

  auto opIt = parameters->perElem.find(op);
  if (opIt == parameters->perElem.end())
    return std::nullopt;
  auto dtIt = opIt->second.find(dtype);
  if (dtIt == opIt->second.end())
    return std::nullopt;

  const double elements = atomic.logicalElements * atomic.activeElementRatio;
  double cycles = slotCycles(dtIt->second, elements);

  if (atomic.resultUsed) {
    auto used = parameters->resultUsed.find(op + "." + dtype + ".loaded_index");
    if (used != parameters->resultUsed.end())
      cycles += slotCycles(used->second, elements);
  }
  // NOTE: measured atomic time is largely parallel across programs
  // (grid1~1.3us -> grid56~2.4us, only ~1.8x, not x56). Scaling the body
  // linearly by P/P_ref therefore undershoots at low P. Keep the per-program
  // body (validated at P=56); grid dependence is carried by the launch
  // envelope plus a small contention term (open follow-up). Do not scale here.
  return cycles;
}

} // namespace mlir::ascend
