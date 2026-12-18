// Read-only evaluation experiment; never trains or writes a model checkpoint.
// Compile as one translation unit, linking the same Torch/SDL libraries as 2048_ai.
#include "../../../training.cpp"
#include "../../../training_visualization.cpp"

#include <charconv>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace search_probe {
using namespace ai2048;

volatile std::sig_atomic_t interrupted = 0;
void signal_handler(int) { interrupted = 1; }

struct Options {
    std::string model = "2048_model.pt";
    std::string log = "build/runs/efficiency-20261012-2311/search_probe.log";
    std::string csv = "build/runs/efficiency-20261012-2311/search_probe.csv";
    int episodes = 500;
    std::uint32_t seed = 4000000;
    int delay_ms = 0;
};

std::int64_t nonnegative_integer(const std::string& value, const std::string& option) {
    std::int64_t result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || result < 0)
        throw std::invalid_argument(option + " requires a nonnegative integer");
    return result;
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        auto value = [&]() {
            if (++index >= argc) throw std::invalid_argument("Missing value for " + option);
            return std::string(argv[index]);
        };
        if (option == "--model") options.model = value();
        else if (option == "--log") options.log = value();
        else if (option == "--csv") options.csv = value();
        else if (option == "--seed") {
            const auto number = nonnegative_integer(value(), option);
            if (number > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("Seed is too large");
            options.seed = static_cast<std::uint32_t>(number);
        } else if (option == "--episodes" || option == "--delay-ms") {
            const auto number = nonnegative_integer(value(), option);
            if (number > std::numeric_limits<int>::max()) throw std::invalid_argument(option + " is too large");
            if (option == "--episodes") options.episodes = static_cast<int>(number);
            else options.delay_ms = static_cast<int>(number);
        } else throw std::invalid_argument("Unknown option: " + option);
    }
    if (options.episodes <= 0) throw std::invalid_argument("--episodes must be positive");
    if (options.model.empty() || options.log.empty() || options.csv.empty())
        throw std::invalid_argument("Model and output paths cannot be empty");
    if (static_cast<std::uint64_t>(options.seed) + options.episodes - 1 >
        std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("Evaluation seed range would wrap");
    const auto model = std::filesystem::absolute(options.model).lexically_normal();
    const auto log = std::filesystem::absolute(options.log).lexically_normal();
    const auto csv = std::filesystem::absolute(options.csv).lexically_normal();
    if (model == log || model == csv || log == csv)
        throw std::invalid_argument("Model, log, and CSV must be distinct paths");
    return options;
}

class Reporter {
public:
    explicit Reporter(const std::string& path) : log_(path) {
        if (!log_) throw std::runtime_error("Cannot write log: " + path);
    }
    void line(const std::string& text) {
        std::cout << text << std::endl;
        log_ << text << std::endl;
    }
private:
    std::ofstream log_;
};

// One player move, followed by the exact random-spawn distribution. All
// nonterminal spawn outcomes for every legal root action share one network batch.
// The frozen DQN supplies V(s) = max_legal Q(s,a), with terminal V(s) = 0.
class BatchedExpectimax {
public:
    explicit BatchedExpectimax(DQNTrainer& trainer, torch::Device device)
        : trainer_(trainer), device_(device) {}

    int select(const GameEngine& game) {
        torch::NoGradGuard guard;
        struct Leaf {
            int root_action;
            double probability;
            ActionMask legal;
            State state;
        };
        std::vector<Leaf> leaves;
        leaves.reserve(kActionCount * kInputSize * 2);
        std::array<double, kActionCount> values;
        values.fill(-std::numeric_limits<double>::infinity());
        const auto root_legal = game.valid_actions();
        GameEngine analysis(0);
        for (int action = 0; action < kActionCount; ++action) {
            if (!root_legal[action]) continue;
            analysis.set_board(game.board());
            if (!analysis.move(static_cast<Direction>(action)))
                throw std::logic_error("Root legal-action mask disagrees with deterministic move");
            values[action] = analysis.score() / 100.0;
            const Board after_board = analysis.board();
            const State after_state = analysis.state();
            std::array<std::pair<int, int>, kInputSize> empty{};
            int empty_count = 0;
            for (int row = 0; row < kGridSize; ++row)
                for (int column = 0; column < kGridSize; ++column)
                    if (after_board[row][column] == 0) empty[empty_count++] = {row, column};
            if (!empty_count) throw std::logic_error("Successful 2048 moves must leave a spawn cell");
            for (int cell = 0; cell < empty_count; ++cell) {
                const auto [row, column] = empty[cell];
                for (int tile : {2, 4}) {
                    auto board = after_board;
                    board[row][column] = tile;
                    analysis.set_board(board);
                    const auto legal = analysis.valid_actions();
                    // Terminal outcomes retain probability mass but add zero value.
                    if (std::none_of(legal.begin(), legal.end(), [](bool allowed) { return allowed; })) continue;
                    auto state = after_state;
                    state[row * kGridSize + column] = (tile == 2 ? 1.0f : 2.0f) / 17.0f;
                    leaves.push_back({action, (tile == 2 ? 0.9 : 0.1) / empty_count, legal, state});
                }
            }
        }
        if (!leaves.empty()) {
            auto inputs = torch::empty({static_cast<std::int64_t>(leaves.size()), kInputSize}, torch::kFloat32);
            auto* input_data = inputs.data_ptr<float>();
            for (std::size_t row = 0; row < leaves.size(); ++row)
                std::copy(leaves[row].state.begin(), leaves[row].state.end(), input_data + row * kInputSize);
            const auto outputs = trainer_.policy_network()->forward(inputs.to(device_))
                                     .to(torch::kCPU).contiguous();
            const auto* q_values = outputs.data_ptr<float>();
            for (std::size_t row = 0; row < leaves.size(); ++row) {
                float best = -std::numeric_limits<float>::infinity();
                for (int action = 0; action < kActionCount; ++action) {
                    const float value = q_values[row * kActionCount + action];
                    if (!std::isfinite(value)) throw std::runtime_error("Non-finite frozen leaf Q value");
                    if (leaves[row].legal[action]) best = std::max(best, value);
                }
                values[leaves[row].root_action] += trainer_.config().gamma * leaves[row].probability * best;
            }
            ++batches_;
            leaf_states_ += static_cast<std::int64_t>(leaves.size());
        }
        int best_action = -1;
        for (int action = 0; action < kActionCount; ++action) {
            if (root_legal[action] && (best_action < 0 || values[action] > values[best_action]))
                best_action = action;
        }
        if (best_action < 0) throw std::invalid_argument("Cannot search a terminal board");
        return best_action;
    }

    std::int64_t batches() const { return batches_; }
    std::int64_t leaf_states() const { return leaf_states_; }
private:
    DQNTrainer& trainer_;
    torch::Device device_;
    std::int64_t batches_ = 0;
    std::int64_t leaf_states_ = 0;
};

int run(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);
    torch::set_num_threads(1);
    const torch::Device device(torch::kCPU);
    DQNTrainer trainer({}, device);
    if (!trainer.load(options.model)) throw std::runtime_error("Checkpoint not found: " + options.model);
    trainer.policy_network()->eval();
    for (auto& parameter : trainer.policy_network()->parameters()) parameter.requires_grad_(false);

    Reporter reporter(options.log);
    std::ofstream csv(options.csv);
    if (!csv) throw std::runtime_error("Cannot write CSV: " + options.csv);
    csv << "episode,seed,score,max_tile,steps,truncated,elapsed_seconds\n";
    TrainingVisualization visualization;
    if (!visualization.init()) throw std::runtime_error("Cannot initialize visible evaluation windows");
    BatchedExpectimax search(trainer, device);
    reporter.line("Frozen-model one-move expectimax | model=" + options.model +
                  " | games=" + std::to_string(options.episodes) + " | seed=" + std::to_string(options.seed) +
                  " | gamma=" + std::to_string(trainer.config().gamma));
    reporter.line("No learning or model saves. Game and neural-network windows are visible.");
    EvaluationResult result;
    std::int64_t moves = 0;
    int best_score = 0, max_tile_ever = 0;
    bool stopped = false;
    auto last_frame = std::chrono::steady_clock::time_point::min();
    const auto started = std::chrono::steady_clock::now();
    for (int episode = 0; episode < options.episodes; ++episode) {
        const auto seed = options.seed + static_cast<std::uint32_t>(episode);
        GameEngine game(seed);
        EpisodeMetrics metrics;
        metrics.episode = episode + 1;
        const auto game_started = std::chrono::steady_clock::now();
        while (!game.game_over() && metrics.steps < trainer.config().max_episode_steps) {
            if (interrupted || visualization.poll_events().quit) { stopped = true; break; }
            const auto state = game.state();
            const auto legal = game.valid_actions();
            const int action = search.select(game);
            const auto now = std::chrono::steady_clock::now();
            if (last_frame == std::chrono::steady_clock::time_point::min() ||
                now - last_frame >= std::chrono::milliseconds(33)) {
                auto status = trainer.status();
                status.episodes = episode + 1;
                status.total_steps = moves;
                status.evaluation = true;
                status.epsilon = 0;
                status.action = action;
                status.model_path = options.model;
                visualization.render(game, status, trainer.snapshot(state, legal));
                last_frame = now;
                if (options.delay_ms) std::this_thread::sleep_for(std::chrono::milliseconds(options.delay_ms));
            }
            if (!game.step(action).moved) throw std::logic_error("Expectimax selected an invalid action");
            ++metrics.steps;
            ++moves;
        }
        if (stopped) break;
        metrics.score = game.score();
        metrics.max_tile = game.max_tile();
        metrics.truncated = !game.game_over();
        result.games.push_back(metrics);
        best_score = std::max(best_score, metrics.score);
        max_tile_ever = std::max(max_tile_ever, metrics.max_tile);
        const double game_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - game_started).count();
        std::ostringstream line;
        line << "Ep " << metrics.episode << " | Score: " << metrics.score << " | MaxTile: " << metrics.max_tile
             << " | Best: " << best_score << " | MaxTileEver: " << max_tile_ever << " | Moves: " << metrics.steps
             << " | Elapsed: " << std::fixed << std::setprecision(3) << game_seconds << " s"
             << (metrics.truncated ? " | TRUNCATED" : "");
        reporter.line(line.str());
        csv << metrics.episode << ',' << seed << ',' << metrics.score << ',' << metrics.max_tile << ','
            << metrics.steps << ',' << metrics.truncated << ',' << std::setprecision(9) << game_seconds << '\n';
        csv.flush();
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::ostringstream summary;
    summary << (stopped ? "Evaluation stopped" : "Evaluation complete")
            << " | games=" << result.games.size() << '/' << options.episodes
            << " | mean_score=" << std::fixed << std::setprecision(2) << result.mean_score()
            << " | median_score=" << result.median_score() << " | truncated=" << result.truncated_count()
            << " | Best=" << best_score << " | MaxTileEver=" << max_tile_ever;
    reporter.line(summary.str());
    for (int tile : {128, 256, 512, 1024, 2048, 4096})
        reporter.line("Tile >= " + std::to_string(tile) + ": " + std::to_string(result.tile_count(tile)) +
                      '/' + std::to_string(result.games.size()));
    std::ostringstream speed;
    speed << "Elapsed: " << std::fixed << std::setprecision(2) << seconds << " s | Moves: " << moves
          << " | Moves/s: " << (seconds > 0 ? moves / seconds : 0)
          << " | Network batches: " << search.batches() << " | Leaf states: " << search.leaf_states();
    reporter.line(speed.str());
    return 0;
}
}  // namespace search_probe

int main(int argc, char** argv) {
    try {
        return search_probe::run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
}
