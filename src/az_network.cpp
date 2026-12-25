#include "catan/az_network.hpp"

#include <chrono>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>

#include <torch/csrc/inductor/aoti_package/model_package_loader.h>

#include "catan/torch_util.hpp"

namespace catan_ai {
namespace {

using G = GameState;

constexpr int kSummaryToken = 0;
constexpr int kHexToken = 1;
constexpr int kVertexToken = kHexToken + kNumHexes;
constexpr int kPlayerToken = kVertexToken + kNumVertices;
constexpr int kGlobalToken = kPlayerToken + kMaxPlayers;
constexpr int kTokens = kGlobalToken + 1;
constexpr int kRelations = 12;
// Actions scored from the summary token: steal .. discard.
constexpr int kOtherActions = kNumActions - kActSteal;

torch::nn::Linear MakeLinear(int in, int out, double gain = 1.0) {
  torch::nn::Linear layer(torch::nn::LinearOptions(in, out));
  torch::nn::init::xavier_uniform_(layer->weight, gain);
  torch::nn::init::zeros_(layer->bias);
  return layer;
}

torch::nn::LayerNorm MakeNorm(int width) {
  return torch::nn::LayerNorm(torch::nn::LayerNormOptions({width}));
}

torch::Tensor SplitHeads(const torch::Tensor& x, int heads) {
  const auto b = x.size(0), t = x.size(1), w = x.size(2);
  return x.view({b, t, heads, w / heads}).transpose(1, 2);
}

// Relation type between every pair of tokens.
torch::Tensor BuildRelations() {
  const Topology& board = Board();
  std::vector<std::int64_t> rel(static_cast<std::size_t>(kTokens * kTokens), 0);
  auto set = [&](int a, int b, int type) { rel[static_cast<std::size_t>(a * kTokens + b)] = type; };
  for (int a = 0; a < kTokens; ++a) {
    for (int b = 0; b < kTokens; ++b) {
      const bool board_a = a >= kHexToken && a < kPlayerToken;
      const bool board_b = b >= kHexToken && b < kPlayerToken;
      if (!board_a || !board_b) set(a, b, 11);
    }
    set(a, a, 1);
  }
  for (int h = 0; h < kNumHexes; ++h) {
    for (const int n : board.hex_neighbors[static_cast<std::size_t>(h)]) set(kHexToken + h, kHexToken + n, 2);
    for (const int v : board.hex_vertices[static_cast<std::size_t>(h)]) {
      set(kHexToken + h, kVertexToken + v, 3);
      set(kVertexToken + v, kHexToken + h, 4);
    }
  }
  // Intersections on a common hex (5), two steps apart (6), adjacent (7).
  for (int h = 0; h < kNumHexes; ++h) {
    for (const int a : board.hex_vertices[static_cast<std::size_t>(h)]) {
      for (const int c : board.hex_vertices[static_cast<std::size_t>(h)]) {
        if (a != c) set(kVertexToken + a, kVertexToken + c, 5);
      }
    }
  }
  for (int v = 0; v < kNumVertices; ++v) {
    for (const int w : board.vertex_neighbors[static_cast<std::size_t>(v)]) {
      for (const int u : board.vertex_neighbors[static_cast<std::size_t>(w)]) {
        if (u != v) set(kVertexToken + v, kVertexToken + u, 6);
      }
    }
  }
  for (int v = 0; v < kNumVertices; ++v) {
    for (const int w : board.vertex_neighbors[static_cast<std::size_t>(v)]) set(kVertexToken + v, kVertexToken + w, 7);
  }
  return torch::tensor(rel, torch::kInt64).view({kTokens, kTokens});
}

}  // namespace

std::string AzNetConfig::Name() const {
  return "w" + std::to_string(width) + "-l" + std::to_string(layers) + "-h" + std::to_string(heads);
}

JsonValue AzNetConfigJson(const AzNetConfig& config) {
  return JsonValue::Object{{"width", config.width},
                           {"layers", config.layers},
                           {"heads", config.heads},
                           {"ffMultiplier", config.ff_multiplier},
                           {"headHidden", config.head_hidden}};
}

AzNetConfig AzNetConfigFromJson(const JsonValue& json) {
  const auto& object = JsonObjectAt(json, "network config");
  AzNetConfig config;
  config.width = static_cast<int>(JsonNumber(object, "width", config.width));
  config.layers = static_cast<int>(JsonNumber(object, "layers", config.layers));
  config.heads = static_cast<int>(JsonNumber(object, "heads", config.heads));
  config.ff_multiplier = static_cast<int>(JsonNumber(object, "ffMultiplier", config.ff_multiplier));
  config.head_hidden = static_cast<int>(JsonNumber(object, "headHidden", config.head_hidden));
  return config;
}

AzNetConfig AzNetPreset(const std::string& name) {
  if (name == "tiny") return {.width = 64, .layers = 2, .heads = 4, .head_hidden = 128};
  if (name == "small") return {.width = 128, .layers = 4, .heads = 4, .head_hidden = 256};
  if (name == "medium") return {.width = 192, .layers = 6, .heads = 6, .head_hidden = 384};
  if (name == "large") return {.width = 256, .layers = 8, .heads = 8, .head_hidden = 512};
  throw std::invalid_argument("unknown network preset: " + name + " (tiny, small, medium, large)");
}

AzNetImpl::AzNetImpl(const AzNetConfig& config) : config_(config) {
  const int w = config_.width;
  if (w <= 0 || config_.heads <= 0 || w % config_.heads != 0) {
    throw std::invalid_argument("network width must be a positive multiple of heads");
  }
  encode_hex_ = register_module("encode_hex", MakeLinear(G::kHexFeatures, w));
  encode_vertex_ = register_module("encode_vertex", MakeLinear(G::kVertexFeatures, w));
  encode_player_ = register_module("encode_player", MakeLinear(G::kPlayerFeatures, w));
  encode_global_ = register_module("encode_global", MakeLinear(G::kGlobalFeatures, w));
  token_identity_ = register_parameter("token_identity", torch::empty({1, kTokens, w}));
  torch::nn::init::normal_(token_identity_, 0.0, 0.02);
  summary_token_ = register_parameter("summary_token", torch::zeros({1, 1, w}));
  relation_bias_ = register_parameter("relation_bias", torch::zeros({kRelations, config_.heads}));
  relation_ = register_buffer("relation", BuildRelations());
  std::vector<std::int64_t> ends;
  for (int e = 0; e < kNumEdges; ++e) {
    for (const int v : Board().edge_vertices[static_cast<std::size_t>(e)]) ends.push_back(kVertexToken + v);
  }
  edge_ends_ = register_buffer("edge_ends", torch::tensor(ends, torch::kInt64));
  edge_embed_ = register_parameter("edge_embed", torch::empty({kNumEdges, w}));
  torch::nn::init::normal_(edge_embed_, 0.0, 0.02);
  input_norm_ = register_module("input_norm", MakeNorm(w));
  output_norm_ = register_module("output_norm", MakeNorm(w));
  const double residual_gain = 1.0 / std::sqrt(2.0 * std::max(1, config_.layers));
  for (int layer = 0; layer < config_.layers; ++layer) {
    const std::string prefix = "block" + std::to_string(layer) + "_";
    attention_norms_.push_back(register_module(prefix + "attention_norm", MakeNorm(w)));
    feedforward_norms_.push_back(register_module(prefix + "feedforward_norm", MakeNorm(w)));
    qkv_.push_back(register_module(prefix + "qkv", MakeLinear(w, 3 * w)));
    projection_.push_back(register_module(prefix + "projection", MakeLinear(w, w, residual_gain)));
    expand_.push_back(register_module(prefix + "expand", MakeLinear(w, config_.ff_multiplier * w)));
    contract_.push_back(register_module(prefix + "contract", MakeLinear(config_.ff_multiplier * w, w, residual_gain)));
  }
  vertex_in_ = register_module("vertex_in", MakeLinear(w, w));
  vertex_ctx_ = register_module("vertex_ctx", MakeLinear(w, w));
  vertex_out_ = register_module("vertex_out", MakeLinear(w, 2, 0.01));
  edge_in_ = register_module("edge_in", MakeLinear(w, w));
  edge_ctx_ = register_module("edge_ctx", MakeLinear(w, w));
  edge_out_ = register_module("edge_out", MakeLinear(w, 1, 0.01));
  hex_in_ = register_module("hex_in", MakeLinear(w, w));
  hex_ctx_ = register_module("hex_ctx", MakeLinear(w, w));
  hex_out_ = register_module("hex_out", MakeLinear(w, 1, 0.01));
  const int hidden = config_.head_hidden;
  other_ = register_module("other", torch::nn::Sequential(MakeLinear(w, hidden), torch::nn::GELU(),
                                                          MakeLinear(hidden, kOtherActions, 0.01)));
  value_ = register_module("value", torch::nn::Sequential(MakeLinear(w, hidden), torch::nn::GELU(),
                                                          MakeLinear(hidden, kAzSeats, 0.01)));
  vp_ = register_module("vp", torch::nn::Sequential(MakeLinear(w, hidden), torch::nn::GELU(),
                                                    MakeLinear(hidden, kAzSeats, 0.01)));
  hidden_ = register_module("hidden", torch::nn::Sequential(MakeLinear(w, hidden), torch::nn::GELU(),
                                                            MakeLinear(hidden, G::kHiddenSize, 0.01)));
  roll_in_ = register_module("roll_in", MakeLinear(w, w));
  roll_ctx_ = register_module("roll_ctx", MakeLinear(w, w));
  roll_out_ = register_module("roll_out", MakeLinear(w, kAzSeats, 0.01));
  roll_seven_ = register_parameter("roll_seven", torch::zeros({1, 1, w}));
  // The pooled branch starts at zero output: a network from before it keeps
  // its value until the branch learns.
  pool_in_ = register_module("pool_in", MakeLinear(w, w));
  pool_ctx_ = register_module("pool_ctx", MakeLinear(w, w));
  pool_mix_ = register_module("pool_mix", MakeLinear((kMaxPlayers + 3) * w, hidden));
  pool_value_ = register_module("pool_value", MakeLinear(hidden, kAzSeats));
  pool_vp_ = register_module("pool_vp", MakeLinear(hidden, kAzSeats));
  torch::nn::init::zeros_(pool_value_->weight);
  torch::nn::init::zeros_(pool_vp_->weight);
  future_vertex_in_ = register_module("future_vertex_in", MakeLinear(w, w));
  future_vertex_ctx_ = register_module("future_vertex_ctx", MakeLinear(w, w));
  future_vertex_out_ = register_module("future_vertex_out", MakeLinear(w, 1 + 2 * kAzSeats, 0.01));
  future_edge_in_ = register_module("future_edge_in", MakeLinear(w, w));
  future_edge_ctx_ = register_module("future_edge_ctx", MakeLinear(w, w));
  future_edge_out_ = register_module("future_edge_out", MakeLinear(w, 1 + kAzSeats, 0.01));
}

AzNetOutput AzNetImpl::Forward(const torch::Tensor& obs, bool auxiliary) {
  TORCH_CHECK(obs.dim() == 2 && obs.size(1) == G::kObservationSize, "observation shape mismatch");
  const int w = config_.width;
  const int heads = config_.heads;
  const auto b = obs.size(0);
  auto slice = [&](int offset, int count, int width) {
    return obs.narrow(1, offset, count * width).reshape({b, count, width});
  };
  const auto tokens = torch::cat({summary_token_.expand({b, 1, w}).to(obs.scalar_type()),
                                  encode_hex_(slice(G::kHexOffset, kNumHexes, G::kHexFeatures)),
                                  encode_vertex_(slice(G::kVertexOffset, kNumVertices, G::kVertexFeatures)),
                                  encode_player_(slice(G::kPlayerOffset, kMaxPlayers, G::kPlayerFeatures)),
                                  encode_global_(slice(G::kGlobalOffset, 1, G::kGlobalFeatures))},
                                 1);
  auto x = input_norm_(tokens + token_identity_);
  // [1, H, T, T] additive attention bias from board relations.
  const auto bias = relation_bias_.index_select(0, relation_.view({-1}))
                        .view({kTokens, kTokens, heads})
                        .permute({2, 0, 1})
                        .unsqueeze(0);
  // A contiguous mask keeps SDPA on the memory-efficient kernel; a strided
  // one silently falls back to the (14x slower) math implementation.
  const auto contiguous_bias = bias.contiguous();
  for (int layer = 0; layer < config_.layers; ++layer) {
    const auto parts = qkv_[static_cast<std::size_t>(layer)](attention_norms_[static_cast<std::size_t>(layer)](x)).chunk(3, -1);
    const auto q = SplitHeads(parts[0], heads);
    const auto attended = at::scaled_dot_product_attention(q, SplitHeads(parts[1], heads), SplitHeads(parts[2], heads),
                                                           contiguous_bias.to(q.scalar_type()), 0.0, false);
    x = x + projection_[static_cast<std::size_t>(layer)](attended.transpose(1, 2).reshape_as(x));
    x = x + contract_[static_cast<std::size_t>(layer)](
                torch::gelu(expand_[static_cast<std::size_t>(layer)](feedforward_norms_[static_cast<std::size_t>(layer)](x))));
  }
  x = output_norm_(x);
  const auto summary = x.select(1, kSummaryToken);
  auto head = [&](torch::nn::Linear& in, torch::nn::Linear& ctx, torch::nn::Linear& out, int offset, int count) {
    const auto items = x.narrow(1, offset, count);
    return out(torch::gelu(in(items) + ctx(summary).unsqueeze(1)));
  };
  const auto vertex = head(vertex_in_, vertex_ctx_, vertex_out_, kVertexToken, kNumVertices);  // [B,54,2]
  // A path is scored from its two endpoint intersections plus a learned path embedding.
  const auto ends = x.index_select(1, edge_ends_).view({b, kNumEdges, 2, w}).sum(2);
  const auto edge =
      edge_out_(torch::gelu(edge_in_(ends) + edge_embed_.to(ends.scalar_type()) + edge_ctx_(summary).unsqueeze(1)))
          .squeeze(-1);
  const auto hex = head(hex_in_, hex_ctx_, hex_out_, kHexToken, kNumHexes).squeeze(-1);
  AzNetOutput output;
  output.logits = torch::cat({vertex.select(2, 0), vertex.select(2, 1), edge, hex, other_->forward(summary)}, 1)
                      .to(torch::kFloat);
  const auto players_onehot = obs.narrow(1, G::kGlobalOffset + 12, 3);
  const auto player_count = (players_onehot.argmax(1) + 2).unsqueeze(1);
  const auto seats = torch::arange(kAzSeats, player_count.options()).unsqueeze(0);
  // Value and VP: the summary token, plus a pooled reading of every other
  // token (the mean over hexes, the mean over intersections, each player and
  // the global token). One summary token is a narrow path for sums over the
  // board, such as what each seat produces.
  const auto read = torch::gelu(pool_in_(x.narrow(1, kHexToken, kTokens - 1)) + pool_ctx_(summary).unsqueeze(1));
  const auto board_view = torch::gelu(pool_mix_(torch::cat(
      {read.narrow(1, 0, kNumHexes).mean(1), read.narrow(1, kNumHexes, kNumVertices).mean(1),
       read.narrow(1, kNumHexes + kNumVertices, kMaxPlayers + 1).reshape({b, (kMaxPlayers + 1) * w})},
      1)));
  output.value_logits =
      (value_->forward(summary) + pool_value_(board_view)).to(torch::kFloat).masked_fill(seats >= player_count, -1e9);
  output.vp = (vp_->forward(summary) + pool_vp_(board_view)).to(torch::kFloat);
  if (auxiliary) {
    output.hidden = hidden_->forward(summary).to(torch::kFloat);
    output.future_vertex =
        head(future_vertex_in_, future_vertex_ctx_, future_vertex_out_, kVertexToken, kNumVertices).to(torch::kFloat);
    output.future_edge = future_edge_out_(torch::gelu(future_edge_in_(ends) + edge_embed_.to(ends.scalar_type()) +
                                                      future_edge_ctx_(summary).unsqueeze(1)))
                             .to(torch::kFloat);
  }
  // What a sum changes is what its hexes produce: pool the hex tokens by number
  // (hex features 6..15 are the number one-hot for 2-6 and 8-12).
  const auto hex_tokens = x.narrow(1, kHexToken, kNumHexes);
  const auto numbers = slice(G::kHexOffset, kNumHexes, G::kHexFeatures).narrow(2, 6, 10).transpose(1, 2);
  const auto pooled = torch::bmm(numbers.to(hex_tokens.scalar_type()), hex_tokens);  // [B, 10, w]
  const auto by_sum = torch::cat({pooled.narrow(1, 0, 5), roll_seven_.expand({b, 1, w}).to(hex_tokens.scalar_type()),
                                  pooled.narrow(1, 5, 5)},
                                 1);
  output.roll = roll_out_(torch::gelu(roll_in_(by_sum) + roll_ctx_(summary).unsqueeze(1)))
                    .reshape({b, 11 * kAzSeats})
                    .to(torch::kFloat);
  return output;
}

torch::Tensor AzGatherLogits(const torch::Tensor& dense_logits, const torch::Tensor& flat_index) {
  return dense_logits.reshape({-1}).index_select(0, flat_index);
}

std::int64_t AzParameterCount(AzNet& net) {
  std::int64_t total = 0;
  for (const auto& p : net->parameters()) total += p.numel();
  return total;
}

void SaveAzNet(const std::filesystem::path& path, AzNet& net, const JsonValue& metadata) {
  const auto temporary = path.string() + ".tmp";
  torch::serialize::OutputArchive archive;
  net->save(archive);
  archive.save_to(temporary);
  std::filesystem::rename(temporary, path);
  JsonValue::Object meta = std::get<JsonValue::Object>(metadata.storage());
  meta["network"] = AzNetConfigJson(net->Config());
  WriteTextFile(path.string() + ".json", JsonValue(meta).Dump());
}

namespace {
// Module::load, but a parameter, buffer or submodule the archive lacks is
// listed in `missing` instead of throwing.
void LoadTolerant(torch::nn::Module& module, torch::serialize::InputArchive& archive, const std::string& prefix,
                  std::vector<std::string>& missing) {
  for (auto& item : module.named_parameters(/*recurse=*/false)) {
    if (!archive.try_read(item.key(), item.value())) missing.push_back(prefix + item.key());
  }
  for (auto& item : module.named_buffers(/*recurse=*/false)) {
    if (!archive.try_read(item.key(), item.value(), /*is_buffer=*/true)) missing.push_back(prefix + item.key());
  }
  for (const auto& child : module.named_children()) {
    torch::serialize::InputArchive child_archive;
    if (archive.try_read(child.key(), child_archive)) {
      LoadTolerant(*child.value(), child_archive, prefix + child.key() + ".", missing);
    } else {
      missing.push_back(prefix + child.key());
    }
  }
}
}  // namespace

AzNet LoadAzNet(const std::filesystem::path& path, const torch::Device& device, JsonValue* metadata,
                std::vector<std::string>* missing_out) {
  const auto parsed = ParseJson(ReadTextFile(path.string() + ".json"));
  if (!parsed) throw std::runtime_error("bad network metadata: " + path.string() + ".json");
  const auto& object = JsonObjectAt(*parsed, "network metadata");
  const auto it = object.find("network");
  if (it == object.end()) throw std::runtime_error("network metadata lacks the network shape");
  AzNet net(AzNetConfigFromJson(it->second));
  torch::serialize::InputArchive archive;
  archive.load_from(path.string(), device);
  std::unordered_map<std::string, std::vector<std::int64_t>> shapes;
  for (const auto& item : net->named_parameters()) shapes[item.key()] = item.value().sizes().vec();
  // Checkpoints from before the roll head lack it: it keeps its initial weights.
  std::vector<std::string> missing;
  LoadTolerant(*net, archive, "", missing);
  for (const std::string& key : missing) {
    if (key.rfind("roll", 0) != 0 && key.rfind("future", 0) != 0 && key.rfind("pool", 0) != 0) {
      throw std::runtime_error(path.string() + " lacks " + key);
    }
  }
  if (missing_out) *missing_out = missing;
  // Networks from before hidden steals (opponents' hands as public input)
  // have other input and target sizes and are not supported.
  for (const auto& item : net->named_parameters()) {
    if (item.value().sizes().vec() != shapes[item.key()]) {
      throw std::runtime_error(path.string() + " does not fit this engine (parameter " + item.key() +
                               "): it was trained on an older observation; train a new network");
    }
  }
  net->to(device);
  net->eval();
  if (metadata) *metadata = *parsed;
  return net;
}

AzNet DeepenAzNet(AzNet& source, int layers) {
  AzNetConfig config = source->Config();
  if (layers < config.layers) throw std::invalid_argument("a network can only be given more layers");
  const int old_layers = config.layers;
  config.layers = layers;
  AzNet copy(config);
  torch::NoGradGuard no_grad;
  auto from = source->named_parameters();
  for (auto& item : copy->named_parameters()) {
    if (const auto* found = from.find(item.key())) item.value().copy_(*found);
  }
  auto to = copy->named_parameters();
  for (int layer = old_layers; layer < layers; ++layer) {
    const std::string prefix = "block" + std::to_string(layer) + "_";
    for (const char* name : {"projection.weight", "projection.bias", "contract.weight", "contract.bias"}) to[prefix + name].zero_();
  }
  auto from_buffers = source->named_buffers();
  for (auto& item : copy->named_buffers()) item.value().copy_(from_buffers[item.key()]);
  copy->eval();
  return copy;
}

AzNet CloneAzNet(AzNet& source, const torch::Device& device) {
  AzNet copy(source->Config());
  torch::NoGradGuard no_grad;
  auto from = source->named_parameters();
  for (auto& item : copy->named_parameters()) item.value().copy_(from[item.key()]);
  auto from_buffers = source->named_buffers();
  for (auto& item : copy->named_buffers()) item.value().copy_(from_buffers[item.key()]);
  copy->to(device);
  copy->eval();
  return copy;
}

void AzModelPublisher::Publish(std::shared_ptr<AzNet> net) {
  std::lock_guard<std::mutex> lock(mutex_);
  net_ = std::move(net);
  version_.fetch_add(1);
}

std::shared_ptr<AzNet> AzModelPublisher::Latest() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return net_;
}

AzTorchEvaluator::AzTorchEvaluator(const torch::Device& device, bool bf16) : device_(device), bf16_(bf16) {}

AzTorchEvaluator::~AzTorchEvaluator() = default;

void AzTorchEvaluator::SetNetwork(std::shared_ptr<AzNet> net) {
  net_ = std::move(net);
  compiled_stale_ = true;
}

void AzTorchEvaluator::UseCompiled(const std::string& package) {
  const int index = device_.is_cuda() ? (device_.has_index() ? device_.index() : 0) : -1;
  // Loading unpacks the package and parses its metadata; concurrent loads from
  // several worker threads race inside LibTorch.
  static std::mutex load_mutex;
  std::lock_guard<std::mutex> lock(load_mutex);
  compiled_ = std::make_unique<torch::inductor::AOTIModelPackageLoader>(package, "model", false, 1,
                                                                        static_cast<c10::DeviceIndex>(index));
  const auto metadata = compiled_->get_metadata();
  const auto it = metadata.find("weight_names");
  if (it == metadata.end()) throw std::runtime_error(package + " was not exported by tools/az_compile.py export");
  compiled_names_.clear();
  std::stringstream names(it->second);
  for (std::string name; std::getline(names, name, ',');) compiled_names_.push_back(name);
  compiled_stale_ = true;
}

void AzTorchEvaluator::LoadCompiledWeights(AzNet& net) {
  std::unordered_map<std::string, torch::Tensor> tensors;
  for (const auto& item : net->named_parameters()) tensors[item.key()] = item.value();
  compiled_weights_.clear();
  for (const auto& name : compiled_names_) {
    const auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("compiled model expects weight " + name + ", not in the network");
    compiled_weights_.push_back(it->second.detach().to(device_, torch::kBFloat16).contiguous());
  }
  compiled_stale_ = false;
}

void AzTorchEvaluator::Evaluate(AzEvalBatch& batch) {
  if (batch.Size() == 0) return;
  const auto start = std::chrono::steady_clock::now();
  if (publisher_ && publisher_->Version() != version_) {
    version_ = publisher_->Version();
    const auto latest = publisher_->Latest();
    if (compiled_) {
      net_ = latest;  // only read for weights
    } else {
      // Every thread runs its own replica of the published weights.
      net_ = std::make_shared<AzNet>(CloneAzNet(*latest, device_));
    }
    compiled_stale_ = true;
  }
  if (!net_) throw std::logic_error("evaluator has no network");
  torch::NoGradGuard no_grad;
  if (compiled_ && compiled_stale_) LoadCompiledWeights(*net_);
  const int decisions = batch.Size();
  const long rows = batch.Rows();
  flat_index_.resize(static_cast<std::size_t>(rows));
  for (int d = 0; d < decisions; ++d) {
    const int offset = batch.row_offsets[static_cast<std::size_t>(d)];
    for (int r = 0; r < batch.counts[static_cast<std::size_t>(d)]; ++r) {
      flat_index_[static_cast<std::size_t>(offset + r)] =
          static_cast<std::int64_t>(d) * kNumActions + batch.action_ids[static_cast<std::size_t>(offset + r)];
    }
  }
  const auto observations = CopyToDevice(
      torch::from_blob(batch.observations.data(), {decisions, kAzObservationSize}, torch::kFloat), device_);
  const auto index = CopyToDevice(torch::from_blob(flat_index_.data(), {rows}, torch::kInt64), device_);
  AzNetOutput output;
  if (compiled_) {
    void* stream = nullptr;
    if (device_.is_cuda()) {
      c10::impl::VirtualGuardImpl guard(device_.type());
      stream = guard.getStream(device_.has_index() ? device_ : guard.getDevice()).native_handle();
    }
    std::vector<torch::Tensor> inputs;
    inputs.reserve(compiled_weights_.size() + 1);
    inputs.push_back(observations.to(torch::kBFloat16));
    inputs.insert(inputs.end(), compiled_weights_.begin(), compiled_weights_.end());
    auto outputs = compiled_->run(inputs, stream);
    output.logits = outputs.at(0).to(torch::kFloat);
    output.value_logits = outputs.at(1).to(torch::kFloat);
    output.vp = outputs.at(2).to(torch::kFloat);
    if (outputs.size() > 3) output.roll = outputs.at(3).to(torch::kFloat);  // packages exported with the roll head
  } else {
    ScopedAutocast autocast(device_, bf16_ ? std::optional<at::ScalarType>(at::kBFloat16) : std::nullopt);
    output = (*net_)->Forward(observations, /*auxiliary=*/false);
  }
  const auto logits = AzGatherLogits(output.logits, index);
  const auto values = torch::softmax(output.value_logits, -1);
  std::vector<torch::Tensor> parts{logits, values.reshape({-1}), output.vp.reshape({-1})};
  const bool has_roll = output.roll.defined();
  if (has_roll) {
    // Win probability per seat after each dice sum; absent seats as in the value head.
    const auto absent = (output.value_logits < -1e8).unsqueeze(1);
    parts.push_back(torch::softmax(output.roll.view({decisions, 11, kAzSeats}).masked_fill(absent, -1e9), -1).reshape({-1}));
  }
  const auto packed = torch::cat(parts).to(torch::kCPU).contiguous();
  const float* data = packed.data_ptr<float>();
  const long seats = static_cast<long>(decisions) * kAzSeats;
  batch.logits.assign(data, data + rows);
  batch.values.assign(data + rows, data + rows + seats);
  batch.vps.assign(data + rows + seats, data + rows + 2 * seats);
  if (has_roll) batch.roll_values.assign(data + rows + 2 * seats, data + rows + 13 * seats);
  else batch.roll_values.clear();
  for (long i = 0; i < rows + (has_roll ? 13 : 2) * seats; ++i) {
    if (!std::isfinite(data[i])) throw std::runtime_error("network produced a non-finite output");
  }
  ++stats_.batches;
  stats_.evaluations += decisions;
  stats_.rows += rows;
  stats_.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace catan_ai
