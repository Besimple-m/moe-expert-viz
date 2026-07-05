#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "nlohmann/json.hpp"

#include <algorithm>
#include <cerrno>
#include <clocale>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

void quiet_llama_log(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

struct TensorCopy {
    ggml_type type = GGML_TYPE_COUNT;
    int64_t ne[GGML_MAX_DIMS] = {1, 1, 1, 1};
    size_t nb[GGML_MAX_DIMS] = {0, 0, 0, 0};
    std::vector<uint8_t> data;
};

struct LayerTrace {
    TensorCopy experts;
    TensorCopy weights;
    int weight_priority = -1;
};

struct TraceCollector {
    std::map<int, LayerTrace> layers;

    void reset() {
        layers.clear();
    }
};

int parse_layer(const std::string & name, const std::string & prefix) {
    if (name.rfind(prefix, 0) != 0) {
        return -1;
    }
    const std::string suffix = name.substr(prefix.size());
    if (suffix.empty()) {
        return -1;
    }
    try {
        size_t used = 0;
        const int layer = std::stoi(suffix, &used);
        return used == suffix.size() ? layer : -1;
    } catch (...) {
        return -1;
    }
}

int weight_name_priority(const std::string & name, int & layer) {
    const std::vector<std::pair<std::string, int>> variants = {
        {"ffn_moe_weights_scaled-", 4},
        {"ffn_moe_weights_norm-", 3},
        {"ffn_moe_weights_softmax-", 2},
        {"ffn_moe_weights-", 1},
    };
    for (const auto & [prefix, priority] : variants) {
        layer = parse_layer(name, prefix);
        if (layer >= 0) {
            return priority;
        }
    }
    return -1;
}

TensorCopy copy_tensor(const ggml_tensor * tensor) {
    TensorCopy result;
    result.type = tensor->type;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        result.ne[i] = tensor->ne[i];
        result.nb[i] = tensor->nb[i];
    }
    result.data.resize(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, result.data.data(), 0, result.data.size());
    return result;
}

bool trace_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * collector = static_cast<TraceCollector *>(user_data);
    const std::string name = tensor->name;

    const int topk_layer = parse_layer(name, "ffn_moe_topk-");
    int weight_layer = -1;
    const int weight_priority = weight_name_priority(name, weight_layer);
    const bool wanted = topk_layer >= 0 || weight_priority >= 0;

    if (ask) {
        return wanted;
    }
    if (!wanted) {
        return true;
    }

    if (topk_layer >= 0) {
        collector->layers[topk_layer].experts = copy_tensor(tensor);
    } else {
        auto & layer = collector->layers[weight_layer];
        if (weight_priority >= layer.weight_priority) {
            layer.weights = copy_tensor(tensor);
            layer.weight_priority = weight_priority;
        }
    }
    return true;
}

int32_t get_i32(const TensorCopy & tensor, int64_t i0, int64_t i1, int64_t i2 = 0) {
    const size_t offset = i0 * tensor.nb[0] + i1 * tensor.nb[1] + i2 * tensor.nb[2];
    if (offset + sizeof(int32_t) > tensor.data.size()) {
        throw std::runtime_error("expert tensor offset is out of range");
    }
    if (tensor.type != GGML_TYPE_I32) {
        throw std::runtime_error("expert tensor is not I32");
    }
    int32_t value = 0;
    std::memcpy(&value, tensor.data.data() + offset, sizeof(value));
    return value;
}

float get_float(const TensorCopy & tensor, int64_t i0, int64_t i1, int64_t i2) {
    const size_t offset = i0 * tensor.nb[0] + i1 * tensor.nb[1] + i2 * tensor.nb[2];
    if (offset >= tensor.data.size()) {
        throw std::runtime_error("weight tensor offset is out of range");
    }
    if (tensor.type == GGML_TYPE_F32) {
        float value = 0.0f;
        std::memcpy(&value, tensor.data.data() + offset, sizeof(value));
        return value;
    }
    if (tensor.type == GGML_TYPE_F16) {
        ggml_fp16_t value = 0;
        std::memcpy(&value, tensor.data.data() + offset, sizeof(value));
        return ggml_fp16_to_fp32(value);
    }
    if (tensor.type == GGML_TYPE_BF16) {
        ggml_bf16_t value {};
        std::memcpy(&value, tensor.data.data() + offset, sizeof(value));
        return ggml_bf16_to_fp32(value);
    }
    throw std::runtime_error("unsupported route-weight tensor type");
}

std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buffer(128);
    int count = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, true);
    if (count < 0) {
        buffer.resize(static_cast<size_t>(-count));
        count = llama_token_to_piece(vocab, token, buffer.data(), buffer.size(), 0, true);
    }
    return count > 0 ? std::string(buffer.data(), static_cast<size_t>(count)) : std::string();
}

std::vector<llama_token> tokenize(
    const llama_vocab * vocab,
    const std::string & text,
    int max_tokens
) {
    int count = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, true);
    if (count >= 0) {
        throw std::runtime_error("unexpected tokenizer sizing result");
    }
    std::vector<llama_token> tokens(static_cast<size_t>(-count));
    count = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), true, true);
    if (count < 0) {
        throw std::runtime_error("tokenization failed");
    }
    tokens.resize(static_cast<size_t>(count));
    if (static_cast<int>(tokens.size()) > max_tokens) {
        tokens.resize(static_cast<size_t>(max_tokens));
    }
    return tokens;
}

llama_batch make_batch(const std::vector<llama_token> & tokens) {
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[static_cast<size_t>(i)];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    return batch;
}

struct Options {
    std::string model;
    std::string input;
    std::string output;
    int threads = 6;
    int max_tokens = 128;
    int gpu_layers = 0;
};

void usage(const char * program) {
    std::cerr
        << "Usage: " << program
        << " --model MODEL.gguf --input samples.jsonl --output trace.jsonl"
        << " [--threads 6] [--max-tokens 128] [--gpu-layers 0]\n";
}

Options parse_options(int argc, char ** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for " + arg);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            options.model = value();
        } else if (arg == "--input") {
            options.input = value();
        } else if (arg == "--output") {
            options.output = value();
        } else if (arg == "--threads") {
            options.threads = std::stoi(value());
        } else if (arg == "--max-tokens") {
            options.max_tokens = std::stoi(value());
        } else if (arg == "--gpu-layers") {
            options.gpu_layers = std::stoi(value());
        } else if (arg == "--help" || arg == "-h") {
            usage(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown option: " + arg);
        }
    }
    if (options.model.empty() || options.input.empty() || options.output.empty()) {
        throw std::runtime_error("--model, --input and --output are required");
    }
    if (options.threads < 1 || options.max_tokens < 8 || options.gpu_layers < 0) {
        throw std::runtime_error("invalid threads, max-tokens or gpu-layers value");
    }
    return options;
}

void emit_trace(
    std::ofstream & output,
    const json & sample,
    const llama_vocab * vocab,
    const std::vector<llama_token> & tokens,
    const TraceCollector & collector
) {
    for (const auto & [layer_id, layer] : collector.layers) {
        if (layer.experts.data.empty() || layer.weights.data.empty()) {
            continue;
        }
        const int64_t top_k = layer.experts.ne[0];
        const int64_t token_count = std::min<int64_t>(
            static_cast<int64_t>(tokens.size()),
            layer.experts.ne[1]
        );
        for (int64_t token_pos = 0; token_pos < token_count; ++token_pos) {
            for (int64_t rank = 0; rank < top_k; ++rank) {
                const int expert_id = get_i32(layer.experts, rank, token_pos);
                float weight = 0.0f;
                if (layer.weights.ne[0] == 1) {
                    weight = get_float(layer.weights, 0, rank, token_pos);
                } else {
                    weight = get_float(layer.weights, rank, token_pos, 0);
                }
                json row = {
                    {"record_type", "route"},
                    {"sample_id", sample.value("id", "")},
                    {"domain", sample.value("domain", "unknown")},
                    {"language", sample.value("language", "unknown")},
                    {"token_position", token_pos},
                    {"token_id", tokens[static_cast<size_t>(token_pos)]},
                    {"token_text", token_piece(vocab, tokens[static_cast<size_t>(token_pos)])},
                    {"layer_id", layer_id},
                    {"expert_id", expert_id},
                    {"expert_rank", rank},
                    {"router_weight", weight},
                    {"stage", "prompt"},
                };
                output << row.dump(-1, ' ', false, json::error_handler_t::replace) << '\n';
            }
        }
    }
}

} // namespace

int main(int argc, char ** argv) {
    std::setlocale(LC_ALL, "");
    try {
        const Options options = parse_options(argc, argv);
        std::ifstream input(options.input);
        if (!input) {
            throw std::runtime_error("cannot open input: " + options.input);
        }
        std::ofstream output(options.output, std::ios::trunc);
        if (!output) {
            throw std::runtime_error("cannot open output: " + options.output);
        }

        llama_log_set(quiet_llama_log, nullptr);
        ggml_backend_load_all();
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = options.gpu_layers;
        model_params.use_mmap = true;
        // Runtime weight repacking can allocate several extra GiB for this model.
        // Prefer the original mmap-backed tensors on memory-constrained CPU hosts.
        model_params.use_extra_bufts = options.gpu_layers > 0;

        std::cerr << "Loading model from " << options.model
                  << " (gpu_layers=" << options.gpu_layers << ", mmap)...\n";
        llama_model * model = llama_model_load_from_file(options.model.c_str(), model_params);
        if (model == nullptr) {
            throw std::runtime_error("failed to load model");
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);

        TraceCollector collector;
        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = static_cast<uint32_t>(options.max_tokens);
        context_params.n_batch = static_cast<uint32_t>(options.max_tokens);
        context_params.n_ubatch = static_cast<uint32_t>(options.max_tokens);
        context_params.n_threads = options.threads;
        context_params.n_threads_batch = options.threads;
        context_params.n_outputs_max = static_cast<uint32_t>(options.max_tokens);
        context_params.offload_kqv = false;
        context_params.no_perf = false;
        context_params.cb_eval = trace_callback;
        context_params.cb_eval_user_data = &collector;

        llama_context * context = llama_init_from_model(model, context_params);
        if (context == nullptr) {
            llama_model_free(model);
            throw std::runtime_error("failed to create context");
        }

        output << json({
            {"record_type", "metadata"},
            {"model", options.model},
            {"threads", options.threads},
            {"max_tokens", options.max_tokens},
            {"gpu_layers", options.gpu_layers},
            {"backend", options.gpu_layers > 0 ? "llama.cpp-cuda" : "llama.cpp-cpu"},
            {"quantization_note", "Low-bit routing is exploratory and should be validated at higher precision."},
        }).dump() << '\n';

        std::string line;
        int sample_count = 0;
        while (std::getline(input, line)) {
            if (line.empty()) {
                continue;
            }
            const json sample = json::parse(line);
            const std::string text = sample.at("text").get<std::string>();
            const std::vector<llama_token> tokens = tokenize(vocab, text, options.max_tokens);
            if (tokens.empty()) {
                continue;
            }

            collector.reset();
            llama_memory_clear(llama_get_memory(context), true);
            llama_batch batch = make_batch(tokens);
            const int decode_result = llama_decode(context, batch);
            llama_batch_free(batch);
            if (decode_result != 0) {
                std::cerr << "Decode failed for sample " << sample.value("id", "") << "\n";
                continue;
            }
            llama_synchronize(context);
            emit_trace(output, sample, vocab, tokens, collector);
            output.flush();
            ++sample_count;
            std::cerr << "Traced " << sample.value("id", "")
                      << " (" << tokens.size() << " tokens, "
                      << collector.layers.size() << " MoE layers)\n";
        }

        std::cerr << "Completed " << sample_count << " samples.\n";
        llama_perf_context_print(context);
        llama_free(context);
        llama_model_free(model);
        return sample_count > 0 ? 0 : 2;
    } catch (const std::exception & error) {
        std::cerr << "moe-trace: " << error.what() << '\n';
        usage(argv[0]);
        return 1;
    }
}
