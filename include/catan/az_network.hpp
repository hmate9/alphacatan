#pragma once

// Policy/value network for Catan: a graph-aware entity transformer.
//
// Tokens: one summary token, 19 hexes, 54 intersections (each carrying its three
// incident paths), 4 players (observer-relative) and one global token. Attention gets a learned per-head
// bias for every board relation (hex-hex, hex-corner, corner-corner), so the fixed island geometry is built in.
// Policy logits come from the token an action refers to: settlements and cities
// from intersection tokens, roads from their two endpoint tokens plus a path embedding, robber moves from hex
// tokens, everything else from the summary token. Heads: per-seat win logits,
// final VP per seat, and (auxiliary) the opponents' hidden development cards.

#ifdef CATAN_ENABLE_TORCH

#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "catan/az_search.hpp"
#include "catan/json.hpp"

namespace torch::inductor {
class AOTIModelPackageLoader;
}

namespace catan_ai {

struct AzNetConfig {
  int width = 128;
  int layers = 4;
  int heads = 4;
  int ff_multiplier = 4;
  int head_hidden = 256;
  std::string Name() const;
};

JsonValue AzNetConfigJson(const AzNetConfig& config);
AzNetConfig AzNetConfigFromJson(const JsonValue& json);
AzNetConfig AzNetPreset(const std::string& name);

struct AzNetOutput {
  torch::Tensor logits;        // [B, kNumActions] dense logits
  torch::Tensor value_logits;  // [B, kAzSeats], absent seats masked
  torch::Tensor vp;            // [B, kAzSeats] final VP / 10
  torch::Tensor hidden;        // [B, kHiddenSize]
  // [B, 11 * kAzSeats] win logits per seat after each dice sum 2..12, for a
  // position about to roll (see AzSelfPlayConfig::value_luck_head).
  torch::Tensor roll;
  // Auxiliary (training only): the board at the end of the game, logits per
  // intersection [B, kNumVertices, 1 + 2 * kAzSeats] and per path
  // [B, kNumEdges, 1 + kAzSeats] (AzSample::future).
  torch::Tensor future_vertex, future_edge;
};

class AzNetImpl : public torch::nn::Module {
 public:
  explicit AzNetImpl(const AzNetConfig& config);
  AzNetOutput Forward(const torch::Tensor& observations, bool auxiliary = true);
  const AzNetConfig& Config() const { return config_; }

 private:
  AzNetConfig config_;
  torch::nn::Linear encode_hex_{nullptr}, encode_vertex_{nullptr}, encode_player_{nullptr},
      encode_global_{nullptr};
  torch::Tensor token_identity_, summary_token_, relation_bias_, relation_, edge_ends_, edge_embed_;
  torch::nn::LayerNorm input_norm_{nullptr}, output_norm_{nullptr};
  std::vector<torch::nn::LayerNorm> attention_norms_, feedforward_norms_;
  std::vector<torch::nn::Linear> qkv_, projection_, expand_, contract_;
  // Policy heads: token projection + summary projection -> GELU -> logits.
  torch::nn::Linear vertex_in_{nullptr}, vertex_ctx_{nullptr}, vertex_out_{nullptr};
  torch::nn::Linear edge_in_{nullptr}, edge_ctx_{nullptr}, edge_out_{nullptr};
  torch::nn::Linear hex_in_{nullptr}, hex_ctx_{nullptr}, hex_out_{nullptr};
  torch::nn::Sequential other_{nullptr}, value_{nullptr}, vp_{nullptr}, hidden_{nullptr};
  // Roll head: per dice sum, the hex tokens carrying that number (summed) plus
  // the summary; the seven has a learned token in their place.
  torch::nn::Linear roll_in_{nullptr}, roll_ctx_{nullptr}, roll_out_{nullptr};
  torch::Tensor roll_seven_;
  // Value and VP also read every board, player and global token (see Forward).
  torch::nn::Linear pool_in_{nullptr}, pool_ctx_{nullptr}, pool_mix_{nullptr}, pool_value_{nullptr}, pool_vp_{nullptr};
  torch::nn::Linear future_vertex_in_{nullptr}, future_vertex_ctx_{nullptr}, future_vertex_out_{nullptr};
  torch::nn::Linear future_edge_in_{nullptr}, future_edge_ctx_{nullptr}, future_edge_out_{nullptr};
};
TORCH_MODULE(AzNet);

// Log-softmax over each decision's legal actions, flattened to rows.
// `flat_index` = decision * kNumActions + action for every legal row.
torch::Tensor AzGatherLogits(const torch::Tensor& dense_logits, const torch::Tensor& flat_index);

std::int64_t AzParameterCount(AzNet& net);
void SaveAzNet(const std::filesystem::path& path, AzNet& net, const JsonValue& metadata);
// `missing` receives the parameters the checkpoint lacks (the roll head of older
// checkpoints, left at its initial weights).
AzNet LoadAzNet(const std::filesystem::path& path, const torch::Device& device, JsonValue* metadata = nullptr,
                std::vector<std::string>* missing = nullptr);
// The same function with more blocks: the new ones follow the old and add
// nothing yet (their output layers start at zero), so training goes on from
// the smaller network's full strength.
AzNet DeepenAzNet(AzNet& source, int layers);
AzNet CloneAzNet(AzNet& source, const torch::Device& device);

class AzModelPublisher {
 public:
  void Publish(std::shared_ptr<AzNet> net);
  std::shared_ptr<AzNet> Latest() const;
  std::int64_t Version() const { return version_.load(); }

 private:
  mutable std::mutex mutex_;
  std::shared_ptr<AzNet> net_;
  std::atomic<std::int64_t> version_{0};
};

struct AzEvaluatorStats {
  std::int64_t batches = 0;
  std::int64_t evaluations = 0;
  std::int64_t rows = 0;
  double seconds = 0.0;
};

class AzTorchEvaluator : public AzEvaluator {
 public:
  AzTorchEvaluator(const torch::Device& device, bool bf16);
  ~AzTorchEvaluator() override;
  void Follow(const AzModelPublisher* publisher) { publisher_ = publisher; }
  void SetNetwork(std::shared_ptr<AzNet> net);
  // Runs the network through an AOTInductor package (tools/az_compile.py
  // export) instead of eager LibTorch: fused bf16 kernels, about 2x the
  // evaluations per second. The package fixes the network shape and takes the
  // weights as inputs; they come from the followed publisher or SetNetwork and
  // are converted to bf16 whenever they change.
  void UseCompiled(const std::string& package);
  void Evaluate(AzEvalBatch& batch) override;
  const AzEvaluatorStats& Stats() const { return stats_; }

 private:
  void LoadCompiledWeights(AzNet& net);

  torch::Device device_;
  bool bf16_;
  const AzModelPublisher* publisher_ = nullptr;
  std::shared_ptr<AzNet> net_;
  std::int64_t version_ = -1;
  AzEvaluatorStats stats_;
  std::vector<std::int64_t> flat_index_;
  std::unique_ptr<torch::inductor::AOTIModelPackageLoader> compiled_;
  std::vector<std::string> compiled_names_;  // weight input order
  std::vector<torch::Tensor> compiled_weights_;
  bool compiled_stale_ = true;
};

}  // namespace catan_ai

#endif
