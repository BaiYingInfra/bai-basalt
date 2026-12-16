// Single-slot CUDA GGUF execution for Basalt's Engine.generate interface.
// The caller holds Service.fifo across prefill, all decode steps and cancellation.
#include "llama.h"
#include <cstdio>
#include <cstdint>
#include <memory>

namespace {
struct Session {
    llama_model *model = nullptr;
    llama_context *ctx = nullptr;
    llama_batch_ext *batch = nullptr;
    llama_sampler *sampler = nullptr;
    int pos = 0;
    bool greedy = false;

    ~Session() {
        if (batch) llama_batch_ext_free(batch);
        if (ctx) llama_free(ctx);
        if (sampler) llama_sampler_free(sampler);
        if (model) llama_model_free(model);
    }
};
}

extern "C" Session *gguf_open(const char *path, uint32_t context, uint32_t batch_size) noexcept {
    try {
        if (batch_size == 0 || batch_size > 2048 || batch_size > context) return nullptr;
        llama_log_set([](ggml_log_level level, const char *msg, void *) {
            if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) std::fputs(msg, stderr);
        }, nullptr);
        llama_backend_init();
        if (!llama_supports_gpu_offload()) return nullptr;
        auto s = std::make_unique<Session>();
        auto m = llama_model_default_params();
        m.n_gpu_layers = 999;
        s->model = llama_model_load_from_file(path, m);
        if (!s->model) return nullptr;
        auto c = llama_context_default_params();
        c.n_ctx = context;
        c.n_batch = batch_size;
        c.n_ubatch = batch_size;
        // Only the final prompt token (or one decode token) needs a logit row.
        c.n_outputs_max = 1;
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        s->ctx = llama_init_from_model(s->model, c);
        if (!s->ctx) return nullptr;
        s->batch = llama_batch_ext_init(s->ctx);
        return s->batch ? s.release() : nullptr;
    } catch (...) { return nullptr; }
}

extern "C" void gguf_close(Session *s) { delete s; }

extern "C" bool gguf_begin(Session *s, float temperature, int top_k, float top_p, float min_p,
                           float repeat, float frequency, float presence, uint32_t seed) noexcept {
    try {
        llama_memory_clear(llama_get_memory(s->ctx), true);
        s->pos = 0;
        // Use the backend argmax only for greedy sampling without penalties.
        // Reuse that stateless chain to avoid reserving the CUDA graph again.
        const bool greedy = temperature <= 0 && repeat == 1 && frequency == 0 && presence == 0;
        if (s->greedy && greedy) {
            llama_sampler_reset(s->sampler);
            return true;
        }
        if (s->greedy) llama_set_sampler(s->ctx, 0, nullptr);
        s->greedy = false;
        if (s->sampler) llama_sampler_free(s->sampler);
        s->sampler = nullptr;
        auto chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        s->sampler = chain;
        if (greedy) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
            // On unsupported backends the same chain still samples on the CPU.
            s->greedy = llama_set_sampler(s->ctx, 0, chain);
            return true;
        }
        int n = llama_vocab_n_tokens(llama_model_get_vocab(s->model));
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(n, 64, repeat, frequency, presence));
        if (temperature <= 0) {
            llama_sampler_chain_add(chain, llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(top_k));
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(top_p, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_min_p(min_p, 1));
            llama_sampler_chain_add(chain, llama_sampler_init_temp(temperature));
            llama_sampler_chain_add(chain, llama_sampler_init_dist(seed));
        }
        return true;
    } catch (...) { return false; }
}

extern "C" int gguf_step(Session *s, const llama_token *ids, int count, bool sample) noexcept {
    try {
        if (count < 1 || count > int(llama_n_batch(s->ctx)) || s->pos + count > int(llama_n_ctx(s->ctx))) return -1;
        const auto *vocab = llama_model_get_vocab(s->model);
        llama_batch_ext_clear(s->batch);
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0 || ids[i] >= llama_vocab_n_tokens(vocab)) return -1;
            int idx = llama_batch_ext_add_token(s->batch, 0, ids[i]);
            llama_pos pos = s->pos++;
            llama_batch_ext_set_pos(s->batch, idx, &pos);
        }
        if (sample) llama_batch_ext_set_output_logits(s->batch, count - 1, true);
        if (llama_process(s->ctx, LLAMA_PROCESS_TYPE_DECODE, s->batch)) return -1;
        if (!sample) return 0;
        // Basalt owns the stop set and finish_reason, including reasoning boundaries.
        return llama_sampler_sample(s->sampler, s->ctx, -1);
    } catch (...) { return -1; }
}
