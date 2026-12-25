#pragma once

// AlphaZero training pipeline for Catan: batched self-play worker threads, a
// replay buffer, a learner, periodic arena evaluation in the background,
// checkpoints with resume, and JSONL/console telemetry.

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "catan/az_selfplay.hpp"
#include "catan/json.hpp"

namespace catan_ai {

struct AzTrainConfig {
  std::string run_dir = "runs/alphazero";
  std::string preset = "small";
  int width = 0, layers = 0, heads = 0, head_hidden = 0;  // 0 = preset

  AzSelfPlayConfig selfplay;
  int workers = 0;  // 0 = automatic
  int games_per_worker = 128;
  std::string device = "auto";
  bool bf16 = true;
  // AOTInductor package for self-play inference (tools/az_compile.py export);
  // empty = eager LibTorch.
  std::string compiled_model;

  // About 6 KB per position: 750k positions is ~2.7k full games and ~4.5 GB.
  int replay_capacity = 750000;
  int min_replay = 20000;
  double replay_ratio = 2.0;
  int batch_size = 512;
  double learning_rate = 5e-4;
  double weight_decay = 0.01;
  int warmup_steps = 500;
  // Geometric decay from learning_rate to lr_final over lr_decay_steps
  // learner steps starting at lr_decay_start, then constant at lr_final
  // (lr_decay_steps 0 = constant learning rate). The start is an absolute step
  // so a resumed run keeps its schedule.
  double lr_final = 0.0;
  std::int64_t lr_decay_steps = 0;
  std::int64_t lr_decay_start = 0;
  // A second network trained on exactly the batches the main one sees, never
  // used for self-play: shows whether another size would learn more from the
  // same data before paying for its slower self-play. `shadow` in
  // eval-opponents plays it against three copies of the main network. To
  // promote it, start a run with --init-from <run>/checkpoints/shadow.pt.
  std::string shadow_preset;  // empty = off
  int shadow_layers = 0;      // 0 = the preset's
  double shadow_lr = 5e-4;
  // The shadow's first steps learn the played network's outputs on the batch
  // (policy, value, VP, roll head) instead of the batch's targets: a larger
  // network reaches the played one's level before it learns from results.
  std::int64_t shadow_distill_steps = 0;
  // The shadow trains on this many rows of each batch, evenly spaced (0 = all
  // of them): a shadow larger than the main network may not fit in memory
  // with the full batch.
  int shadow_batch = 0;
  // The main network plays but does not train (no gradient memory): only the
  // shadow learns. For bringing up a shadow too large to train next to it.
  bool freeze_main = false;
  // The learner sees every sample in a random one of the 12 board orientations
  // (catan/symmetry.hpp). --search-symmetry (AzSearchConfig::random_symmetry)
  // makes self-play search evaluate in random orientations too; turn it on
  // once the network has been trained this way.
  bool symmetry = false;
  // Self-play, snapshots and evaluations use an exponential moving average of
  // the learner's weights with this decay per step (0 = the learner's weights).
  // The 1v1 networks use it (docs/training.md); the 4-player one did not.
  double ema_decay = 0.0;
  // Sparse value sampling: at most this share of a batch is value samples from
  // the once-only queue; a step also runs whenever that many are waiting.
  double value_batch_share = 0.5;
  double grad_clip = 1.0;
  double value_weight = 1.0;
  double vp_weight = 0.25;
  double hidden_weight = 0.1;
  double roll_weight = 0.5;  // roll head (AzSelfPlayConfig::value_luck_head)
  // Policy gradient on value samples whose move was drawn from the policy
  // (0 = off): the clipped surrogate of proximal policy optimisation, with
  // the luck-adjusted value target minus the learner's value as the move's
  // advantage, pg_clip the bound on the probability ratio to the acting
  // network and pg_entropy an entropy bonus in the advantage's units.
  double pg_weight = 0.0;
  double pg_clip = 0.2;
  double pg_entropy = 0.001;
  double policy_weight = 1.0;  // the searched targets' cross-entropy
  // Auxiliary target: the board at the end of the game, per intersection and
  // per path (0 = off; AzSample::future).
  double future_weight = 0.0;
  int publish_interval = 25;

  double log_interval_seconds = 30.0;
  double checkpoint_interval_minutes = 10.0;
  int snapshot_interval_steps = 5000;
  bool save_replay = true;

  int eval_interval_steps = 5000;
  int eval_base_seeds = 32;
  int eval_simulations = 0;
  std::string eval_opponents = "heuristic,previous,initial";
  // Command run after each evaluation to benchmark its snapshot against the
  // outside bots (tools/external_eval.py); it gets --run-dir, --step and
  // --checkpoint appended. Empty = off.
  std::string external_eval;

  double max_hours = 0.0;
  std::int64_t max_steps = 0;
  std::int64_t max_games = 0;
  std::uint64_t seed = 1;
  std::string init_from;
  // Train against this checkpoint, which never changes, instead of in
  // self-play (AzSelfPlayConfig::frozen_opponent): how much a network that
  // only has to beat this one can win shows what it leaves open. The network
  // must have the run's shape when --compiled-model is used. `frozen` in
  // eval-opponents plays it.
  std::string frozen_opponent;
};

JsonValue AzTrainConfigJson(const AzTrainConfig& config);
void AzTrainConfigFromJson(const JsonValue& json, AzTrainConfig& config);
void ApplyAzTrainOverride(AzTrainConfig& config, const std::string& key, const std::string& value);

void SaveAzSamples(const std::filesystem::path& path, const std::vector<AzSample>& samples, std::size_t first = 0);
std::vector<AzSample> LoadAzSamples(const std::filesystem::path& path);

int RunAzTrainCommand(int argc, char** argv);
int RunAzEvalCommand(int argc, char** argv);
int RunAzBenchCommand(int argc, char** argv);
int RunPlayCommand(int argc, char** argv);
int RunWatchCommand(int argc, char** argv);
int RunBridgeCommand(int argc, char** argv);
int RunDumpCommand(int argc, char** argv);
int RunInitCommand(int argc, char** argv);
int RunExplainCommand(int argc, char** argv);
int RunPositionCommand(int argc, char** argv);
int RunTargetsCommand(int argc, char** argv);
// Self-play library generator (src/az_library.cpp).
int RunLibraryCommand(int argc, char** argv);
// catan_agent az-calibration: the network's win predictions against outcomes (src/az_calibration.cpp).
int RunCalibrationCommand(int argc, char** argv);
// catan_agent az-diag: view gap of search leaves and dice luck in value targets (src/az_diag.cpp).
int RunDiagCommand(int argc, char** argv);
// catan_agent az-truth: a search's advice against playouts (src/az_diag.cpp).
int RunTruthCommand(int argc, char** argv);
int RunBeliefCommand(int argc, char** argv);
int RunCompareCommand(int argc, char** argv);  // az_compare.cpp
int RunDeepenCommand(int argc, char** argv);  // az-deepen: a network with more layers and the same play
int RunNoiseCommand(int argc, char** argv);    // az_noise.cpp

}  // namespace catan_ai
